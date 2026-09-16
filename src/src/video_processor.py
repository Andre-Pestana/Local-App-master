"""
Filename: video_processor.py
Authors: Diogo Ramalho and João Monteiro

Copyright (C) 2023 Diogo Ramalho 

This software is the property of Diogo Ramalho. Use, distribution, and modification of this code are exclusively permitted 
to individuals affiliated with the Institute of Systems and Robotics. All other use, distribution, or modification is 
prohibited without written permission from the author.

Unauthorized use, distribution, or modification of this software is a violation of applicable laws.
"""

from collections import deque

import cv2
import numpy as np
from PyQt5 import QtWidgets

# Local imports
import blink as blk
import face_detector as fd
import landmark_predictor as lp
import head_movement as mv
import hrv as hr
from config import logger_process, BASE_DIR
import tracemalloc
from datetime import datetime
import os
import csv


class VideoProcessor:
    """Main class responsible for processing the video."""
    # === Modified for Convergence Check ===
    def __init__(
        self,
        main_window,
        video_source,
        analyze_blink      = True,
        analyze_movement   = True,
        analyze_hrv        = True,
        store_mov_signals  = False,
        print_results      = False,
        show_video         = False,
        show_blinks_window = False,
        show_masked_face   = False,
        draw_landmarks     = True,
        file               = None,
        resize_factor      = 0.25,
        use_gpu            = False,
        landmark_smoothing = False,
        convergence_logger   = None
    ):
        """ Initializes the video processor by setting up the necessary components."""
        self.file = file
        # Database management
        self.print_counter    = 0
        self.last_print_time  = 0
        self.print_interval   = 15

        self.video_source = video_source
        #Variables for memory profiling-------------------------------------
        tracemalloc.start()
        self.snapshot_prev = tracemalloc.take_snapshot()
        self._memory_log_path = os.path.join(BASE_DIR, "data", "metrics", "memory_trace.csv")
        os.makedirs(os.path.dirname(self._memory_log_path), exist_ok=True)
        self._memory_log_started = False
        #---------------------------------------------------------------------

        self.window = main_window
        self.ft_displayer = self.window.ft_displayer

        self.analyze_blink = analyze_blink
        self.analyze_movement = analyze_movement
        self.analyze_hrv = analyze_hrv

        self.landmarks = None
        self.last_face = None

        self.show_video        = show_video
        self.show_landmarks    = draw_landmarks
        self.show_masked_face  = show_masked_face

        self.all_features_data = {}
        self.print_results    = print_results

        # Blink Window Flag
        self.show_blinks_window = show_blinks_window

        # Video processing
        self.face_detector      = fd.FaceDetector(resize_factor=float(resize_factor), use_gpu=use_gpu)
        self.landmark_predictor = lp.LandmarkPredictor(landmark_smoothing=landmark_smoothing)

        # === Modified for Convergence Check ===

        if analyze_blink:
            self.blink_detector = blk.BlinkDetector(
                video             = self.video_source, 
                print_results     = print_results, 
                blink_window_flag = self.show_blinks_window,
                convergence_logger = convergence_logger
                )
            # === Modified for Convergence Check ===
        if analyze_movement:
            self.movement = mv.Movement(self.video_source.max_frames, store_mov_signals, convergence_logger=convergence_logger)

            # === Modified for Convergence Check ===
        if analyze_hrv:
            self.hrv = hr.HRV(self.video_source.max_frames, self.video_source.fps_resampled, convergence_logger=convergence_logger)

        # === Modified for Convergence Check ===
        self.convergence_logger = convergence_logger

        # === Modified for Convergence Check ===
        self._prev_frame_small = None
        self._frame_diff_history = deque(maxlen=30)   # needs `from collections import deque` at top of file


        # Initialize windows before processing
        self.window_manager = VideoWindowManager() if show_video else None
        if self.window_manager:
            self._initialize_windows()
        self.source = self.video_source.type  
        

    def show_values(self):
        """Periodically prints analysis features."""

        if self.print_results:
            # Get the video time in minutes and seconds
            self.print_counter += 1
            minutes = self.print_counter // 4
            seconds = (self.print_counter % 4) * 15

            logger_process.info(f"\nTime: {minutes}:{seconds}")
            logger_process.info(f"FPS: {round(self.video_source.fps,2)}")

            if self.analyze_hrv:
                for key, value in self.hrv.get_features().items():
                    logger_process.info(f"{key}: {value}")

            if self.analyze_blink:
                for key, value in self.blink_detector.features.get_features().items():
                    logger_process.info(f"{key}: {value}")

            if self.analyze_movement:
                for key, value in self.movement.get_features(self.video_source.frame_counter).items():
                    logger_process.info(f"{key}: {value}")

    def _convert_seconds(self, seconds):
        # Calculate total hours and remaining seconds
        hours, remainder_seconds = divmod(seconds, 3600)
        # Calculate minutes and final seconds from the remainder
        minutes, final_seconds = divmod(remainder_seconds, 60)

        return f"{int(hours):02d}:{int(minutes):02d}:{int(final_seconds):02d}"


    def _initialize_windows(self):
        if self.window_manager is not None:
            if self.show_masked_face:
                self.window_manager.create_window("masked_face")
            else:
                self.window_manager.create_window("frame")


    def _update_windows(self, frame):
        """Updates the OpenCV windows with the current frame and analysis results."""
        
        fps = int(self.video_source.fps)
        time_formatted = self._convert_seconds(
            self.video_source.timestamps[-1]
        )
        self.ft_displayer.update_video_labels(time_formatted, fps)

        if self.window_manager:
            if self.source == "video_file":
                actual_fps = int(self.video_source.actual_fps)
                self.window_manager.write_text(frame, f"FPS: {fps}/{actual_fps}", anchor_point="top-right")
            else:
                self.window_manager.write_text(frame, f"FPS: {fps}", anchor_point="top-right")
            
            self.window_manager.write_text(
                                    frame,
                                    f"Time: {time_formatted}",
                                    text_position=(0, 40),
                                    anchor_point="top-right",
                                )

            if self.show_masked_face:
                self.window_manager.show_window("masked_face", frame)
            else:
                self.window_manager.show_window("frame", frame)
            cv2.waitKey(1)  # tiny delay so Windows flushes events

    
    def get_video_features(self):
        """Returns the features extracted from the video source."""
        features = {}
        if self.analyze_hrv:
            features.update(self.hrv.get_features())
        if self.analyze_blink:
            features.update(self.blink_detector.features.get_features()) 
        if self.analyze_movement:
            features.update(self.movement.get_features(self.video_source.frame_counter))
        return features


    def get_models_performance(self, subject_data):
        """Returns the models' performance"""
        #TODO: add performance for other models

        performance = {}
        if self.analyze_blink:
            blink_groundtruth_path = subject_data.get('groundtruth_files',{}).get('blink',None)
            if blink_groundtruth_path:
                performance.update(self.blink_detector.get_performance(blink_groundtruth_path)) 

        return performance


    def get_features_plots(self, subject_data, signal_duration):
        """Returns the plots' for analysis"""
        #TODO: add plots for other models
        
        if self.analyze_blink:
            self.blink_detector.get_plots(signal_duration, subject_data)
           

    def get_models_configs(self):
        """Returns the models' configurations"""
        #TODO: add configs for other models
        model_configs = {}
        if self.analyze_blink:
            model_configs.update(self.blink_detector.model) 
        return model_configs


    def process_video(self):
        """Processes the video source frame by frame, performing hrv, blink and movement analysis."""

        for frame in self.video_source.get_frames():
            self.video_source.frame_counter += 1
            current_video_time = self.video_source.timestamps[-1]
            if self.video_source.frame_counter % 900 == 0:  # roughly every ~30-60s depending on fps, adjust to taste
                snapshot_curr = tracemalloc.take_snapshot()
                top_stats = snapshot_curr.compare_to(self.snapshot_prev, 'lineno')

                elapsed_min = round(self.video_source.timestamps[-1] / 60, 2) if self.video_source.timestamps else None
                timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

                file_exists = os.path.exists(self._memory_log_path)
                with open(self._memory_log_path, "a", newline="", encoding="utf-8") as f:
                    writer = csv.writer(f)
                    if not file_exists and not self._memory_log_started:
                        writer.writerow(["timestamp", "elapsed_min", "frame_counter", "rank", "file_line", "size_diff_kb", "size_total_kb", "count_diff"])
                    self._memory_log_started = True

                    for rank, stat in enumerate(top_stats[:10], start=1):
                        writer.writerow([
                            timestamp,
                            elapsed_min,
                            self.video_source.frame_counter,
                            rank,
                            str(stat.traceback),
                            round(stat.size_diff / 1024, 1),
                            round(stat.size / 1024, 1),
                            stat.count_diff,
                        ])

                self.snapshot_prev = snapshot_curr
            #logger_process.info(f"FPS: {round(self.video_source.fps,2)}")
            frame_gray = self.face_detector.make_gray(frame)

            # === Modified for Convergence Check ===
            small = cv2.resize(frame_gray, (32, 32))
            if self._prev_frame_small is not None:
                diff = float(np.mean(np.abs(small.astype(np.float32) - self._prev_frame_small.astype(np.float32))))
                self._frame_diff_history.append(diff)
                if len(self._frame_diff_history) >= 10:
                    baseline = np.median(self._frame_diff_history)
                    if diff > max(15.0, baseline * 5):
                        logger_process.debug(f"[LOOP-RESTART?] t={current_video_time:.1f}s diff={diff:.1f} (baseline={baseline:.1f})")
                        if self.convergence_logger is not None:
                            self.convergence_logger.log("video_loop_restart", self.video_source.frame_counter, 1, 0, raw_value=1)
            self._prev_frame_small = small

            # Guardar a última face detetada e o contador
            if self.video_source.frame_counter % 5 == 0 or self.last_face is None:
                faces = self.face_detector.detect_face(frame)
                if self.face_detector.exists_face(faces):
                    self.last_face = self.face_detector.get_face(faces)
                else:
                    self.last_face = None

            face = self.last_face
    
            if self.face_detector.exists_face(faces):
                face = self.face_detector.get_face(faces)
                self.landmarks = self.landmark_predictor.predict_landmarks(frame_gray, 
                                                                    face, current_video_time)

                #TODO: Review this code
                if self.show_landmarks and self.window_manager:
                    self.face_detector.draw_face(frame, face)
                    self.landmark_predictor.draw_landmarks(frame, self.landmarks)

            landmarks_fresh_this_frame = self.face_detector.exists_face(faces)
            if self.landmarks is not None:
                if self.analyze_blink:
                    self.blink_detector.do_blink_analysis(
                        frame_gray,
                        self.landmarks,
                        self.video_source,
                        self.ft_displayer
                    )

                if self.analyze_movement:
                    self.movement.do_movement_analysis(
                        frame,
                        self.landmarks,
                        self.video_source.frame_counter,
                        self.ft_displayer,
                    )
                if self.analyze_hrv and landmarks_fresh_this_frame:
                    # === Modified for Convergence Check ===
                    if self.convergence_logger is not None:
                        self.convergence_logger.log("actual_fps", self.video_source.frame_counter,
                                                    self.video_source.fps, 0, raw_value=self.video_source.fps)
                    self.hrv.do_hrv_analysis(
                        frame,
                        self.landmarks,
                        self.video_source,
                        self.ft_displayer,
                        self.show_masked_face,
                    )
                if hasattr(self.hrv, 'hr'):
                        hr_value = self.hrv.hr
                elif hasattr(self.hrv, 'heart_rate'):
                    hr_value = self.hrv.heart_rate
                elif hasattr(self.hrv, 'get_hr'):
                    hr_value = self.hrv.get_hr()
                else:
                    hr_value = None

                if hr_value is not None:
                    self.window.update_heart_rate(int(hr_value))

            if self.window.isVisible():
                self._update_windows(frame)
            if self.video_source.frame_counter % 2 == 0:
                QtWidgets.QApplication.processEvents()
                    
                
            # If the video file has ended, we can exit the loop and clear the resources
            if (self.source == "video_file" and
                self.video_source.frame_counter >= self.video_source.frames):
                logger_process.debug("Video file processing complete.")
                # Wait for module queues to close
                    
                if self.blink_detector:
                    self.blink_detector.close_queues()
                
                break
            #else:
                # No frames to process, so we can exit the loop 
                #logger_process.debug("No frames to process.")
                
                # Wait for module queues to close
                # if self.blink_detector:
                #     self.blink_detector.close_queues()
                # break
        logger_process.debug("Frame loop exited.")


    def cleanUp(self, save_to_db:bool=False):
        """Closes all resources and windows."""

        logger_process.debug("Cleaning up...")
        if self.analyze_blink:
            self.blink_detector.close()

        if self.window_manager:
            logger_process.debug("Closing all windows...")
            self.window_manager.close_all_windows()
        
        if save_to_db:
            if self.analyze_hrv:
                hrv_data = self.hrv.get_features()
                if hrv_data:
                    self.all_features_data.update(hrv_data)

            if self.analyze_blink:
                blink_data = self.blink_detector.features.get_features()
                if blink_data:
                    self.all_features_data.update(blink_data)
                    
            if self.analyze_movement:
                movement_data = self.movement.get_features(self.video_source.frame_counter)
                if movement_data:
                    self.all_features_data.update(movement_data)

        return self.all_features_data


class VideoWindowManager:
    """Handles the creation, movement, and destruction of OpenCV windows."""

    def __init__(self):
        pass

    def create_window(self, name):
        """Creates an OpenCV window with the given name."""
        cv2.namedWindow(name, cv2.WINDOW_NORMAL)

    def write_text(
        self,
        frame,
        text,
        text_position=(0, 20),
        color=(0, 255, 0),
        anchor_point="top-left",
        padding=10
    ):
        """Writes the given text at the top left corner of the frame."""
        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = 0.65
        color = (0, 255, 0)
        thickness = 1

        # Get the width and height of the text box and width of the frame
        (text_width, _), _ = cv2.getTextSize(text, font, font_scale, thickness)

        frame_width = frame.shape[1]

        if anchor_point == "top-right":
            text_position = (
                frame_width - text_width - padding,
                text_position[1],
            )  # Subtract text width and some padding from frame width

        cv2.putText(frame, text, text_position, font, font_scale, color, thickness)

    def show_window(self, name, frame):
        """Shows the given frame on the OpenCV window with the given name."""
        cv2.imshow(name, frame)

    def close_all_windows(self):
        """Closes all OpenCV windows."""
        try:
            cv2.destroyAllWindows()
            cv2.waitKey(1)  # tiny delay so Windows flushes events
        except:
            pass
