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

from app.main_window import MainWindow
from input_windows import StopControlWindow
from report_generator import ReportGenerator
from dataprep_report import DataPrep

# Get base directory
from config import BASE_DIR, logger_process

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
        self.control_window = StopControlWindow(self.close)


    def _initialize_research_file(self):
        """Initialize a temporary file to store research data"""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        subject_id = self.subject_data.get('subject_id', 'unknown')

        return f"{BASE_DIR}/data/research/research_{subject_id}_{timestamp}.csv" 
    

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

        # 2. Construir a linha final mapeada por chaves (Metadados base + Features)
        # Usamos prefixos explícitos para saberes a origem de cada coluna no teu dataset final
        current_start = self.elapsed_seconds
        current_end = self.elapsed_seconds + 2.0
        self.elapsed_seconds += 2.0


        row_to_write = {
            "subject_id": self.subject_data.get("subject_id", "unknown"),
            "timestamp_start": current_start,
            "timestamp_end": current_end,
            "timestamp_log": datetime.now().isoformat()
        }
        
        # Aplanar os dicionários aninhados se as funções devolverem sub-dicionários,
        # ou mapear diretamente se já vierem como chave-valor simples.
        for feature_name, content in flat_data.items():
            if isinstance(content, dict):
                for sub_key, value in content.items():
                    row_to_write[f"{feature_name}_{sub_key}"] = value
            else:
                row_to_write[feature_name] = content

        # 3. Determinar os cabeçalhos com base nas chaves do dicionário gerado
        headers = list(row_to_write.keys())

        # 4. Escrita Segura no Ficheiro (Garante alinhamento mesmo se chaves sumirem no futuro)
        file_exists = os.path.exists(self.research_filepath)
        
        try:
            # Se não existir, criamos e escrevemos o cabeçalho estático
            if not file_exists:
                with open(self.research_filepath, 'w', newline='', encoding='utf-8') as csvfile:
                    writer = csv.DictWriter(csvfile, fieldnames=headers)
                    writer.writeheader()
                logger_process.info(f"New research CSV file created with headers: {self.research_filepath}")

            # Se houver novas colunas dinâmicas que não existiam no ficheiro original,
            # o DictWriter com 'extrasaction=ignore' protege o script de rebentar.
            with open(self.research_filepath, 'a', newline='', encoding='utf-8') as csvfile:
                # Recuperamos os cabeçalhos originais do ficheiro para não corromper o formato existente
                with open(self.research_filepath, 'r', encoding='utf-8') as rf:
                    existing_headers = next(csv.reader(rf))
                
                writer = csv.DictWriter(csvfile, fieldnames=existing_headers, extrasaction='ignore')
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
        self.video_processor = VideoProcessor(
            main_window=self.window,
            video_source=self.video_source,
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
        self.audio_processor = AudioProcessor()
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
                ReportGenerator().generate_report(report_data)
                logger_process.debug("Report generated successfully.")
            except Exception as e:
                logger_process.error(f"Error generating report: {e}")
                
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