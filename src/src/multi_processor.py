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
            self.research_timer = QTimer()
            self.research_timer.setInterval(round(research_interval*4000/3))  # Save every 15 seconds by default
            self.research_timer.timeout.connect(self.save_research_data)
        self.control_window = StopControlWindow(self.close)


    def _initialize_research_file(self):
        """Initialize a temporary file to store research data"""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        subject_id = self.subject_data.get('subject_id', 'unknown')

        return f"{BASE_DIR}/data/research/research_{subject_id}_{timestamp}.csv" 
    

    def save_research_data(self):
        """Write feature data to a text file for research purposes"""
        logger_process.debug(f"(frame {self.video_source.frame_counter}): Saving data to research file...")

        #Extract Research Data
        if self.video_processor:
            self.temp_research_data.update(self.video_processor.get_video_features())
            self.temp_research_data.update(self.video_processor.get_models_performance(self.subject_data))
            self.temp_research_data.update(self.video_processor.get_models_configs())
            logger_process.debug(f"Video features added to research data: {self.video_processor.get_video_features().keys()}")
            logger_process.debug(f"Testing values to attributed keys: {self.video_processor.get_video_features()}")
        if self.audio_processor:
            self.temp_research_data.update(self.audio_processor.get_features())
            logger_process.debug(f"Audio features added to research data: {self.audio_processor.get_features().keys()}")        
        if not self.temp_research_data:
            return

        #Create file with headers if not exists
        import os
        if not os.path.exists(self.research_filepath):           
            headers = ["video_id", "timestamp_start","timestamp_end","timestamp_log"]
            for feature, metadata in self.temp_research_data.items():
                for item in metadata:
                    headers.append(f"{feature}_{item}")

            with open(self.research_filepath, 'w', newline='') as csvfile:
                writer = csv.writer(csvfile)
                writer.writerow(headers)
            logger_process.debug(f"File created: {self.research_filepath}")
        
        # Insert new rows
        row_data = [self.subject_data.get("subject_id"), self.start_time, self.end_time, datetime.now().isoformat()]
        for _, metadata in self.temp_research_data.items():
            for metadata_value in metadata.values():
                row_data.append(metadata_value)
        with open(self.research_filepath, 'a', newline='') as csvfile:
            writer = csv.writer(csvfile)
            writer.writerow(row_data)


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


    
    def start_processing(self):
        """Start processing both audio and video"""
        self.running = True
        self.start_time = datetime.now().isoformat()

        self.control_window.show()
        
        # Start research data collection if enabled
        if self.research_mode:
            self.research_timer.start()
            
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
        
        # Stop the audio timer if it's running
        if self.audio_timer and self.audio_timer.isActive():
            self.audio_timer.stop()

        # Stop the research timer if it's running and make a final update
        if self.research_mode and self.research_timer and self.research_timer.isActive():
            self.save_research_data()
            self.research_timer.stop()
        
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