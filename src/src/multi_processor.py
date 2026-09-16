"""
Filename: multi_processor.py
Authors: João Monteiro, André Pestana

Copyright (C) 2025 João Monteiro

This software is the property of Diogo Ramalho. Use, distribution, and modification of this code are exclusively permitted 
to individuals affiliated with the Institute of Systems and Robotics. All other use, distribution, or modification is 
prohibited without written permission from the author.

Unauthorized use, distribution, or modification of this software is a violation of applicable laws.
"""

import time
from datetime import datetime
import numpy as np
import csv as csv
from PyQt5.QtCore import QTimer
import csv
import os
import sqlite3

from app.main_window import MainWindow
from input_windows import StopControlWindow
from report_generator import ReportGenerator
from dataprep_report import DataPrep
from stability_logger import ConvergenceLogger

# Get base directory
from config import BASE_DIR, logger_process

BIOSIGNAL_REFERENCE_RANGES = {
    "blink_rate": (8, 30),
    "heart_rate": (50, 110),
    "pitch":      (70, 300),
    "jitter":     (0, 1.5),
    "shimmer":    (0, 6.0),
}

class MultiModalProcessor:
    """Manages and coordinates video and audio processing"""
    
    def __init__(self, app, subject_data={}, save_to_db=False, research_mode=False, save_plots = False, research_interval = 15, research_filepath = None, show_main_ui=False, generate_report=False):
        """Initialize the multimodal processor
        
        Args:
            app: The QApplication instance
        """
        self.app = app

        self.start_time = ""
        self.end_time = ""

        self.video_processor = None
        self.audio_processor = None
        self.audio_source    = None
        self.audio_timer     = None
        self.video_source    = None
        self.window          = None
        self.running         = False
        
        self.subject_data    = subject_data
        self.save_to_db      = save_to_db
        self.research_mode   = research_mode
        self.save_plots      = save_plots
        self.generate_report = generate_report

        self.elapsed_seconds = 0.0
        self.biofeedback_timer = None
        self.calibrated_ranges = {}   # key -> (low, high), built from past sessions
        self.has_baseline      = False

        self.window = MainWindow(self.subject_data)
        if show_main_ui:
            self.window.show()

        if self.save_to_db and self.subject_data:
            self.all_features_data = {}
        
        if self.research_mode: 
            self.temp_research_data = {}
            if research_filepath:
                self.research_filepath = research_filepath
            else:
                self.research_filepath = self._initialize_research_file()

            # Set up the timer to save research data periodically
            # self.research_timer = QTimer()
            # self.research_timer.setInterval(round(research_interval*4000/3))  
            # self.research_timer.timeout.connect(self.save_research_data)

        # === Modified for Convergence Check ===
        self.convergence_logger = ConvergenceLogger()

        self.control_window = StopControlWindow(self.close)
        self._load_historical_ranges()
        if not self.has_baseline:
            self.control_window.update_biofeedback(
                0, "Sem histórico", "Primeira sessão — ainda sem valores de referência."
            )


    def _initialize_research_file(self):
        """Initialize a temporary file to store research data"""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        subject_id = self.subject_data.get('subject_id', 'unknown')

        return f"{BASE_DIR}/data/research/research_{subject_id}_{timestamp}.csv" 
    
    def _load_historical_ranges(self, k=2.0, min_sessions=2):
        """Builds this subject's personal reference ranges from past sessions."""
        self.calibrated_ranges = {}
        subject_id = self.subject_data.get("subject_id")
        if not subject_id:
            return

        db_path = "./src/static/biomarkers.db"
        try:
            with sqlite3.connect(db_path) as conn:
                cursor = conn.cursor()
                cursor.execute("""
                    SELECT b.biomarker_name, r.mean_value
                    FROM raw_values r
                    JOIN biomarker_names b ON b.biomarker_id = r.biomarker_id
                    WHERE r.subject_id = ?
                """, (subject_id,))
                rows = cursor.fetchall()
        except Exception as e:
            logger_process.error(f"Could not load historical biosignal data: {e}")
            return

        if not rows:
            logger_process.info(f"No historical sessions for subject {subject_id}.")
            return

        grouped = {}
        for name, value in rows:
            try:
                grouped.setdefault(name, []).append(float(value))
            except (TypeError, ValueError):
                continue

        for name, values in grouped.items():
            if len(values) < min_sessions:
                continue
            key = self._biomarker_name_to_key(name)
            if key is None:
                continue

            arr = np.array(values)
            mean, std = arr.mean(), arr.std()
            low, high = mean - k * std, mean + k * std

            pop_low, pop_high = BIOSIGNAL_REFERENCE_RANGES.get(key, (low, high))
            low, high = max(low, pop_low), min(high, pop_high)
            self.calibrated_ranges[key] = (low, high)

        self.has_baseline = bool(self.calibrated_ranges)

    @staticmethod
    def _biomarker_name_to_key(db_name):
        """Maps the DB's biomarker_name to the live feature keys. Adjust to match your data."""
        mapping = {
            "Taxa de Piscar": "blink_rate",
            "Frequência Cardíaca": "heart_rate",
            "Pitch": "pitch",
            "Jitter": "jitter",
            "Shimmer": "shimmer",
        }
        return mapping.get(db_name)

    def _collect_current_signals(self):
        """Reads the latest available value for each tracked signal."""
        values = {}
        try:
            if self.video_processor:
                video_feats = self.video_processor.get_video_features()
                if "blink_rate" in video_feats:
                    values["blink_rate"] = video_feats["blink_rate"]
                hrv_obj = getattr(self.video_processor, "hrv", None)
                hr_value = getattr(hrv_obj, "hr", None) or getattr(hrv_obj, "heart_rate", None)
                if hr_value is not None:
                    values["heart_rate"] = hr_value
            if self.audio_processor:
                for key in ("pitch", "jitter", "shimmer"):
                    raw = getattr(self.audio_processor, key, None)
                    if raw:
                        values[key] = raw[0]
        except Exception as e:
            logger_process.error(f"Error collecting signals: {e}")
        return values

    @staticmethod
    def _check_range(value, low, high):
        if low <= value <= high:
            return 0
        margin = (high - low) * 0.15
        if (low - margin) <= value <= (high + margin):
            return 1
        return 2

    def _evaluate_biosignals(self):
        """Compares live values to the subject's baseline and updates the light."""
        if not self.has_baseline:
            return

        values = self._collect_current_signals()
        alerts = []
        for key, value in values.items():
            if value is None or np.isnan(value):
                continue
            low_high = self.calibrated_ranges.get(key)
            if low_high is None:
                continue
            lvl = self._check_range(value, *low_high)
            if lvl:
                alerts.append((lvl, f"{key.replace('_', ' ').capitalize()} fora do valor habitual ({value:.2f})"))

        if alerts:
            level, _ = max(alerts, key=lambda a: a[0])
            message = "Verificar sinal" if level == 1 else "Desvio significativo"
            details = "\n".join(f"- {desc}" for _, desc in alerts)
        else:
            level, message, details = 0, "Sinais normais", None

        self.control_window.update_biofeedback(level, message, details)

    def save_research_data(self):
        """Write feature data to a text file for research purposes"""
        logger_process.debug(f"(frame {self.video_source.frame_counter}): Preparing data for research file...")

        # 1. Recolha eficiente dos dicionários (guardar em variáveis locais para evitar chamadas triplas)
        flat_data = {}
        
        if self.video_processor:
            video_feats = self.video_processor.get_video_features()
            models_perf = self.video_processor.get_models_performance(self.subject_data)
            models_conf = self.video_processor.get_models_configs()
            
            # Unificar e registar logs de forma limpa
            flat_data.update(video_feats)
            flat_data.update(models_perf)
            flat_data.update(models_conf)
            
            logger_process.debug(f"Video features captured: {list(video_feats.keys())}")
            
        if self.audio_processor:
            audio_feats = self.audio_processor.get_features()
            flat_data.update(audio_feats)
            logger_process.debug(f"Audio features captured: {list(audio_feats.keys())}")        

        if not flat_data:
            return

        current_start = self.elapsed_seconds
        current_end = self.elapsed_seconds + 2.0
        self.elapsed_seconds += 2.0

        row_to_write = {
            "subject_id": self.subject_data.get("subject_id", "unknown"),
            "timestamp_start": current_start,
            "timestamp_end": current_end,
            "timestamp_log": datetime.now().isoformat()
        }
        
        def flatten_dict(d, prefix=''):
            items = {}
            for k, v in d.items():
                new_key = f"{prefix}_{k}" if prefix else k
                if isinstance(v, dict):
                    items.update(flatten_dict(v, new_key))
                else:
                    if isinstance(v, np.ndarray):
                        items[new_key] = v.tolist()
                    else:
                        items[new_key] = v
            return items

        flattened_features = flatten_dict(flat_data)
        row_to_write.update(flattened_features)

        # 3. Escrita Ultrarrápida no Ficheiro (Sem leituras pesadas e sem reescritas!)
        file_exists = os.path.exists(self.research_filepath)
        
        try:
            # Se o ficheiro não existe, cria de raiz com absolutamente tudo o que temos agora
            if not file_exists:
                headers = list(row_to_write.keys())
                with open(self.research_filepath, 'w', newline='', encoding='utf-8') as csvfile:
                    writer = csv.DictWriter(csvfile, fieldnames=headers)
                    writer.writeheader()
                    writer.writerow(row_to_write)
                self._cached_headers = headers
            else:
                # Se já existe mas não temos a cache na memória, lê o cabeçalho existente UMA única vez
                if not hasattr(self, '_cached_headers') or not self._cached_headers:
                    with open(self.research_filepath, 'r', encoding='utf-8') as rf:
                        self._cached_headers = next(csv.reader(rf))
                
                # VERIFICAÇÃO DINÂMICA: Apareceram sinais novos que não estão no cabeçalho do ficheiro?
                new_keys = [k for k in row_to_write.keys() if k not in self._cached_headers]
                
                if new_keys:
                    # Alerta controlado: detetámos o HRV ou o Áudio a entrar a meio do teste!
                    logger_process.info(f"Adding new dynamic columns to CSV headers: {new_keys}")
                    
                    # Atualizamos a nossa cache em memória imediatamente
                    self._cached_headers.extend(new_keys)
                    
                    # Lemos o ficheiro inteiro para atualizar a linha do cabeçalho (isto só acontece esporadicamente)
                    with open(self.research_filepath, 'r', encoding='utf-8', newline='') as rf:
                        csv_lines = list(csv.reader(rf))
                    
                    if csv_lines:
                        csv_lines[0] = self._cached_headers # Substitui a linha 1 do CSV pelo cabeçalho expandido
                        
                        with open(self.research_filepath, 'w', encoding='utf-8', newline='') as wf:
                            writer = csv.writer(wf)
                            writer.writerows(csv_lines)
                
                # Escrita normal e instantânea da linha em modo append
                with open(self.research_filepath, 'a', newline='', encoding='utf-8') as csvfile:
                    writer = csv.DictWriter(csvfile, fieldnames=self._cached_headers, extrasaction='ignore')
                    writer.writerow(row_to_write)
                
        except Exception as e:
            logger_process.error(f"Error saving research data to CSV: {e}")


    def setup_video_processor(self, video_source_type, file_path, camera_index, screen_region, window_title=None, **kwargs):
        """Initialize Video Source and Setup Video Processor"""
        from video_source import VideoSourceFactory
        from video_processor import VideoProcessor
        
        # Create video source
        if video_source_type == "video_file":
            self.video_source = VideoSourceFactory.create_video_source(
                "video_file",
                file_path=file_path,
            )
        elif video_source_type == "screen_capture":
            self.video_source = VideoSourceFactory.create_video_source(
                "screen_capture",
                screen_region=screen_region,
            )

        elif video_source_type == "camera":
            self.video_source = VideoSourceFactory.create_video_source(
                "camera",
                camera_index=camera_index,
            )

        elif video_source_type == "window_capture":
            self.video_source = VideoSourceFactory.create_video_source(
                "window_capture",
                window_title=window_title,
            )

        else:
            raise ValueError(f"Unknown video_source_type: {video_source_type}")

        
        # Create video processor and get window reference
        # === Modified for Convergence Check ===
        self.video_processor = VideoProcessor(
            main_window=self.window,
            video_source=self.video_source,
            convergence_logger=self.convergence_logger,
            **kwargs
        )
        
    
    def setup_audio_processor(self, audio_source_type, process_interval, prints, **kwargs):
        """Initialize Audio Source and Audio Video Processor"""
        from audio_source import AudioSourceFactory
        from audio_processor import AudioProcessor
        
        # Now that we have the window reference, create the audio components
        self.audio_source = AudioSourceFactory.create_audio_source(
            audio_source_type,
            **kwargs
        )

        # === Modified for Convergence Check ===
        self.audio_processor = AudioProcessor(convergence_logger=self.convergence_logger)
        self.prints = prints
            
        # Setup periodic processing 
        self.audio_timer = QTimer()
        self.audio_timer.setInterval(process_interval)  
        self.audio_timer.timeout.connect(self.process_audio_buffer)
        
    
    def process_audio_buffer(self):
        """Process audio buffer on timer event"""
        
        if self.running and self.audio_source and self.audio_processor:
            # Process the audio
            process_start_time = time.time()
            feature_data = self.audio_processor.process_buffer(self.audio_source, 0.6, self.prints)
            
            # Real-time factor: audio_duration / processing_time
            processing_time = time.time() - process_start_time
            if self.audio_processor.speech_activity and feature_data:
                logger_process.debug(f"Audio Features Detectadas: {feature_data.keys()}")
                feature_data['rtf'] = feature_data['duration'] / processing_time 
                self.window.ft_displayer.update_audio_labels(feature_data)
                speech_rate = feature_data.get('speech_rate', 0)

            if self.research_mode:
                self.save_research_data()

    
    def start_processing(self):
        """Start processing both audio and video"""
        self.running = True
        self.start_time = datetime.now().isoformat()

        self.control_window.show()
        
        # Start research data collection if enabled
        #if self.research_mode:
            #self.research_timer.start()
            
        # Start audio collection and processing
        if self.audio_source:
            self.audio_source.start_collecting()
            self.audio_timer.start()

        # Start live biosignal feedback (traffic light)
        if self.has_baseline:
            self.biofeedback_timer = QTimer()
            self.biofeedback_timer.setInterval(5000)  # check every 5s
            self.biofeedback_timer.timeout.connect(self._evaluate_biosignals)
            self.biofeedback_timer.start()
 
        # Start video processing 
        if self.video_processor:
            logger_process.debug("Starting video_processor")
            self.video_processor.process_video()
            logger_process.debug("Finished video_processor")
        
        # Get plots
        if self.save_plots:
            session_duration = self.video_source.get_current_duration()
            if self.video_processor:
                self.video_processor.get_features_plots(self.subject_data,session_duration)

        self.close()


    def save_to_database(self):
        """Save collected data to the database"""
        from database_updater import save_session

        if self.all_features_data:
                # Get the session duration from the last timestamp
                session_duration = self.video_source.get_current_duration()

                save_session(
                    './src/static/biomarkers.db',
                    self.subject_data,
                    session_duration,
                    self.all_features_data,
                )


    def close(self):
        """Clean up resources"""

        self.running = False
        self.end_time = datetime.now().isoformat()

        #Modification to save the entire session audio data for research purposes
        if self.audio_source and self.research_mode:
            try:
                import wave
                # Verifica se o método que criámos existe no objeto atual
                if hasattr(self.audio_source, 'get_all_recorded_data'):
                    audio_bytes = self.audio_source.get_all_recorded_data()
                    
                    if audio_bytes:
                        # Define o nome do áudio com base no nome do teu CSV de pesquisa
                        # Ex: se o CSV for research_subject1.csv, o áudio será research_subject1_PC_GroundTruth.wav
                        audio_gt_filepath = self.research_filepath.replace(".csv", "_PC_GroundTruth.wav")
                        
                        # Determinar a largura do sample em bytes
                        # Se usares 'int16' são 2 bytes, se usares 'float32' são 4 bytes
                        sample_width = 4 if getattr(self.audio_source, 'format_str', '') == 'float32' else 2
                        
                        with wave.open(audio_gt_filepath, 'wb') as wf:
                            wf.setnchannels(1)  # Captura mono padrão da tua plataforma
                            wf.setsampwidth(sample_width)
                            wf.setframerate(self.audio_source.samplerate)
                            logger_process.debug(f"Saving audio Ground-Truth to: {audio_gt_filepath} with sample width: {sample_width} bytes and samplerate: {self.audio_source.samplerate}")
                            wf.writeframes(audio_bytes)
                            
                        logger_process.info(f"Sucesso: Áudio Ground-Truth do PC guardado em: {audio_gt_filepath}")
            except Exception as audio_err:
                logger_process.error(f"Erro ao exportar o áudio Ground-Truth do PC: {audio_err}")



        # Stop the audio timer if it's running
        if self.audio_timer and self.audio_timer.isActive():
            self.audio_timer.stop()

        # Stop the research timer if it's running and make a final update
        if self.research_mode: #and self.research_timer.isActive() and self.research_timer
            self.save_research_data()
            #self.research_timer.stop()
        
        if self.biofeedback_timer and self.biofeedback_timer.isActive():
            self.biofeedback_timer.stop()

        if self.audio_source:
            self.audio_source.close_stream()

        if self.audio_processor:
            audio_feature_data = self.audio_processor.cleanUp(save_to_db=self.save_to_db)
            
        if self.video_source:
            self.video_source.close_cap()
            
        if self.video_processor:
            video_feature_data = self.video_processor.cleanUp(save_to_db=self.save_to_db)

        if self.window:
            self.window.close_window()
        
        # Save collected data to the database if required
        if self.save_to_db and self.subject_data:
            if self.audio_processor:
                self.all_features_data.update(audio_feature_data)
            if self.video_processor:
                self.all_features_data.update(video_feature_data)
            self.save_to_database()

        if self.generate_report:
            try:
                logger_process.debug("Generating report...")
                report_data = DataPrep().create_report_dict(self.subject_data.get("subject_id"))
                ReportGenerator().generate_report(
                    report_data,
                    session_start=self.start_time,
                    session_end=self.end_time,
                )

                logger_process.debug("Report generated successfully.")
            except Exception as e:
                logger_process.error(f"Error generating report: {e}")

        # === Modified for Convergence Check ===
        if getattr(self, "convergence_logger", None) is not None:
            try:
                subject_id = self.subject_data.get("subject_id", "unknown")
                timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                out_dir = f"{BASE_DIR}/data/metrics/convergence/{subject_id}_{timestamp}"
                self.convergence_logger.save_csv(out_dir)
                logger_process.info(f"Convergence logs saved to {out_dir}")
            except Exception as e:
                logger_process.error(f"Error saving convergence logs: {e}")

                
        # Close the application
        if self.app:
            self.app.quit() 

        ### NEW TO CODE TO AVOID OOM ERRORS ###
        # Force garbage collection (release numpy arrays, frames, etc.)
        import gc
        import ctypes
        gc.collect()

        # On Windows: ask system to trim memory from this process
        try:
            ctypes.windll.kernel32.SetProcessWorkingSetSize(-1, -1, -1)
        except:
            pass