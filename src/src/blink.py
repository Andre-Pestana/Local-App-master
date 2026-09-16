"""
Filename: blink.py
Authors: Diogo Ramalho, João Pedro and Susana Medeiros
Last update: 28-09-2025

Copyright (C) 2023 Diogo Ramalho

This software is the property of Diogo Ramalho. Use, distribution, and modification of this code are exclusively permitted 
to individuals affiliated with the Institute of Systems and Robotics. All other use, distribution, or modification is 
prohibited without written permission from the author.

Unauthorized use, distribution, or modification of this software is a violation of applicable laws.
"""

# Libraries imports
import cv2
import multiprocessing as mp
import numpy as np
from scipy.stats import norm
import scipy.interpolate as si
from scipy.signal import butter, filtfilt
import matplotlib.pyplot as plt
from matplotlib.figure import Figure
from datetime import datetime
from collections import deque
from typing import Dict, List, Any, Union, Tuple, Optional
import time
import json
import os

# Local imports
from utils import predict_mean, predict_standard_deviation, round_feature, generate_n_order_curve, dict_to_manager_dict
from app.blinks_window import BlinksWindow

# Get base configurations
from config import BASE_DIR, logger_process

class BlinkSignals:
    """
    A class to store and update various blink-related signals for a sequence of video frames.

    Attributes:
        time_deque (Deque[float]): Circular buffer storing time values.
        frames_deque (Deque[int]): Circular buffer storing frame indices.

        y_ear_right (Deque[float]): Circular buffer storing right eye EAR for palpebral fissure height signal.
        y_ear_left (Deque[float]): Circular buffer storing left eye EAR for palpebral fissure height signal.
        y_ear_right_current (float): Latest EAR for y value for the right eye.
        y_ear_right_previous (float): Previous EAR for y value for the right eye.
        y_ear_left_current (float): Latest EAR for y value for the left eye.
        y_ear_left_previous (float): Previous EAR for y value for the left eye.

        blinks_prediction_frames (List[int]): Frames where blinks were predicted.
        blinks_prediction_times (List[float]): Timestamps where blinks were predicted.

        s_ear_right (Deque[float]): Circular buffer storing right eye EAR for smoothed y (s) signal.
        s_ear_left (Deque[float]): Circular buffer storing left eye EAR for smoothed y (s) signal.
        s_ear_right_previous (float): Previous EAR for s value for the right eye.
        s_ear_left_previous (float): Previous EAR for s value for the left eye.

        blink_curves (BlinkCurves): Object handling blink curve signals.

    """

    def __init__(
            self,
            buffer_size: int,
            initial_s: float,
            blink_curves_output_queue: Any,
            blink_curve_limit_size: float = 2,
            blink_curve_start_frame: int = 1,
            blink_curve_cutoff_freq: float = 2,
            blink_curve_filter_fps: float = 30,
            blink_curve_filter_order: int = 5
            ) -> None:
        """
        Initialize BlinkSignals

        Args:
            buffer_size (int):
                Maximum number of entries to store in signal buffers.
            initial_s (float):
                Initial EAR value for smoothed y value for both eyes.
            blink_curves_output_queue (Any):
                Queue-like object to output processed blink curves.
            blink_curve_limit_size (float, optional):
                Time limit to consider a valid blink curve (seconds). Defaults to 2 seconds.
            blink_curve_start_frame (int):
                Frame index to begin a new blink curve. Defaults to 1.
            blink_curve_cutoff_freq (float, optional):
                Cutoff frequency in Hz. Defaults to 2 Hz.
            blink_curve_filter_fps (float, optional):
                Sampling rate to consider for filtering (frames per second). Defaults to 30.
            blink_curve_filter_order (int, optional):
                Filter order adjusted if curve is too short. Defaults to 5.
        """

        # == Time and Frame Buffers ==
        self.time_deque:   deque[float] = deque(maxlen=buffer_size)
        self.frames_deque: deque[int]   = deque(maxlen=buffer_size)

        # == Observable EAR for y Signals (Palpebral Fissure Height) ==
        self.y_ear_right: deque[float] = deque(maxlen=buffer_size)
        self.y_ear_left:  deque[float] = deque(maxlen=buffer_size)

        # Store latest and previous y values for detecting changes
        self.y_ear_right_current:  float = 0.0
        self.y_ear_right_previous: float = 0.0
        self.y_ear_left_current:   float = 0.0
        self.y_ear_left_previous:  float = 0.0

        # == Predicted Blink-related Signals ==
        self.blinks_prediction_frames: List[int]   = []
        self.blinks_prediction_times:  List[float] = []

        # == Predicted EAR for s Signals (Smoothed y) ==
        self.s_ear_right: deque[float] = deque(maxlen=buffer_size)
        self.s_ear_left:  deque[float] = deque(maxlen=buffer_size)

        self.s_ear_right_previous: float = initial_s
        self.s_ear_left_previous:  float = initial_s

        # == Blink Curve Signals ==
        self.blink_curves = self.BlinkCurves(
            blink_curve_limit_size    = blink_curve_limit_size,
            blink_curves_output_queue = blink_curves_output_queue,
            blink_curve_start_frame   = blink_curve_start_frame,
            blink_curve_cutoff_freq   = blink_curve_cutoff_freq,
            blink_curve_filter_fps    = blink_curve_filter_fps,
            blink_curve_filter_order  = blink_curve_filter_order,
        )  


    def update_signal(
            self, 
            signal_name: str, 
            signal_value: Union[float, int]
            ) -> None:
        """
        Update a signal (e.g., yR, s, time, or frame) by appending a new value.

        Args:
            signal_name (str):
                The attribute name of the signal to update.
                Must correspond to a attribute in this class (e.g.: "yr_right", "s_ear_left", "time_deque").
            signal_value (float | int):
                The new value to append to the signal.
        """

        # Retrieve the signal 
        signal = getattr(self, signal_name, None)

        # Append the new value to the signal
        signal.append(signal_value)
 

    def _compute_ear(
            self, 
            frame: np.ndarray, 
            landmarks, 
            ear_type: str, 
            show: bool,
            draw: bool
            ) -> Tuple[float, float]:    
        """
        Compute the Eye Aspect Ratio (EAR) for Palpebral Fissure Height, using the specified computation method.

        Args:
            frame (np.ndarray):
                The input video frame.
            landmarks:
                Dlib facial landmark predictor result containing facial keypoints.
            ear_type (str):
                Method to compute EAR for y. Options:
                    - "DefaultEAR"       → Original formula based on landmark distances and its ratio.
                    - "AreaEAR"          → Ratio of eye contour area to eye-eyebrow contour area.
                    - "AreaColourEAR"    → AreaEAR modulated by pixel intensity variance.
            show (bool, optional):
                Flag to enable or disable displaying the frame. Defaults to True.
            draw (bool, optional):
                Flag to enable or disable drawing landmarks on the frame. Defaults to True.

        Returns:
            Tuple[float, float]:
                (right_eye_yR, left_eye_yR)
        """

        # === EAR AUXILIARY FUNCTIONS ===
        def _get_eyes_landmarks(
                frame: np.ndarray, 
                landmarks, 
                show,
                draw
                ) -> Tuple[np.ndarray, np.ndarray]:  
            
            """
            Extract the 2D coordinates of left and right eye landmarks.

            Args:
                frame (np.ndarray):
                    The input video frame.
                landmarks:
                    Dlib facial landmark predictor result containing facial keypoints.
                show (bool):
                    Flag to enable or disable displaying the frame. Defaults to True.
                draw (bool):
                    Flag to enable or disable drawing landmarks on the frame. Defaults to True.

            Returns:
                (np.ndarray, np.ndarray):
                    Right eye landmarks, Left eye landmarks.
            """

            right_eye_landmarks, left_eye_landmarks = [], []

            for i in range(36, 42):
                # Right eye landmarks
                x_r, y_r = landmarks.part(i).x, landmarks.part(i).y
                right_eye_landmarks.append((x_r, y_r))

                # Left eye landmarks
                x_l, y_l = landmarks.part(i + 6).x, landmarks.part(i + 6).y
                left_eye_landmarks.append((x_l, y_l))

                if draw:
                    cv2.circle(frame, (x_r, y_r), 2, (0, 0, 255), -1)
                    cv2.circle(frame, (x_l, y_l), 2, (0, 0, 255), -1)

            if show:
                cv2.imshow("frame", frame)

            return np.array(right_eye_landmarks), np.array(left_eye_landmarks)
        
        def _get_eyebrows_landmarks(
                frame: np.ndarray, 
                landmarks,
                show: bool,
                draw: bool
                ) -> Tuple[np.ndarray, np.ndarray]:  
            """
            Extract the 2D coordinates of left and right eyebrow landmarks.

            Args:
                frame (np.ndarray):
                    The input video frame.
                landmarks:
                    Dlib facial landmark predictor result containing facial keypoints.
                show (bool):
                    Flag to enable or disable displaying the frame. Defaults to True.
                draw (bool):
                    Flag to enable or disable drawing landmarks on the frame. Defaults to True.

            Returns:
                (np.ndarray, np.ndarray):
                    Right eyebrow landmarks, Left eyebrow landmarks.
            """

            right_eyebrow_landmarks, left_eyebrow_landmarks = [], []

            for i in range(17, 22):
                # Right eyebrow landmarks
                x_r, y_r = landmarks.part(i).x, landmarks.part(i).y
                right_eyebrow_landmarks.append((x_r, y_r))

                # Left eyebrow landmarks
                x_l, y_l = landmarks.part(i + 5).x, landmarks.part(i + 5).y
                left_eyebrow_landmarks.append((x_l, y_l))

                if draw:
                    cv2.circle(frame, (x_r, y_r), 2, (0, 0, 255), -1)
                    cv2.circle(frame, (x_l, y_l), 2, (0, 0, 255), -1)

            if show:
                cv2.imshow("frame", frame)

            return np.array(right_eyebrow_landmarks), np.array(left_eyebrow_landmarks)
                
        def _compute_contour(
                landmarks: np.ndarray
                ) -> np.ndarray:
            """
            Compute a smoothed contour using B-spline interpolation.

            Args:
                landmarks (np.ndarray):
                    Landmark points (x and y coordinates).

            Returns:
                np.ndarray:
                    Smoothed eye contour points.
            """

            # Extract x and y coordinates
            x, y = landmarks[:, 0], landmarks[:, 1]

            # Fit a B-spline curve through eye landmarks
            tck, _ = si.splprep([x, y], s=0.5)
            
            # Generate smooth contour
            u_fine = np.linspace(0, 1, 200)
            x_smooth, y_smooth = si.splev(u_fine, tck)
            contour = np.array([[(int(x), int(y)) for x, y in zip(x_smooth, y_smooth)]], dtype=np.int32)
            
            return contour

        def _compute_area_contour(
                contour: np.ndarray
                ) -> float:
            """
            Compute the area enclosed by a contour.

            Args:
                contour (np.ndarray):
                    Closed contour points.

            Returns:
                float:
                    Contour area.
            """
            return cv2.contourArea(contour)

        def _compute_default_ear(
                eye_landmarks: np.ndarray
                ) -> float:
            """
            Compute EAR using the original formula based on vertical/horizontal eye distances and their ratio.

            Args:
                eye_landmarks (np.ndarray):
                    Eye landmarks (x and y coordinates).

            Returns:
                float:
                    Default EAR value.
            """
            default_ear = (np.linalg.norm(eye_landmarks[1] - eye_landmarks[5]) + np.linalg.norm(eye_landmarks[2] - eye_landmarks[4]))\
                        /\
                        (2 * np.linalg.norm(eye_landmarks[0] - eye_landmarks[3]))
            return default_ear
        
        def _compute_area_ear(
                eye_landmarks: np.ndarray, 
                eyebrow_landmarks: np.ndarray
                ) -> float:
            """
            Compute EAR as ratio of eye area to eye-eyebrow area.

            Args:
                eye_landmarks (np.ndarray):
                    Eye landmarks (x and y coordinates).
                eyebrow_landmarks (np.ndarray):
                    Eyebrow landmarks (x and y coordinates).

            Returns:
                float:
                    Area-based EAR value.
            """
            # Compute contour of the eye
            eye_contour = _compute_contour(
                landmarks = eye_landmarks
                )

            # Compute area according to contour
            eye_area = _compute_area_contour(
                contour = eye_contour
                )

            # Compute combined contour: eyebrow + upper eyelid
            eye_upper = eye_landmarks[:4]
            eye_eyebrow_landmarks = np.vstack((eyebrow_landmarks, eye_upper[::-1], eyebrow_landmarks[0]))
            eye_eyebrow_contour = _compute_contour(
                landmarks = eye_eyebrow_landmarks
                )

            # Compute area according to contour
            eye_eyebrow_area = _compute_area_contour(
                contour = eye_eyebrow_contour
                )

            # Compute ratio
            area_ear = eye_area/eye_eyebrow_area if eye_eyebrow_area > 0 else 1

            return area_ear

        def _compute_area_colour_ear(
                frame: np.ndarray, 
                eye_landmarks: np.ndarray, 
                eyebrow_landmarks: np.ndarray
                ) -> float:
            """
            Compute EAR as AreaEAR modulated by color variance inside the eye region.

            Args:
                frame (np.ndarray):
                    The input video frame.
                eye_landmarks (np.ndarray):
                    Eye landmarks (x and y coordinates).
                eyebrow_landmarks (np.ndarray):
                    Eyebrow landmarks (x and y coordinates).

            Returns:
                float:
                    Area-Color EAR value.
            """
            # Compute contour of the eye
            eye_contour = _compute_contour(
                landmarks = eye_landmarks
                )

            # Compute AreaEAR
            area_ear = _compute_area_ear(
                eye_landmarks     = eye_landmarks,
                eyebrow_landmarks = eyebrow_landmarks
                )

            # Create binary mask for the eye region
            mask = np.zeros(frame.shape[:2], np.uint8)
            cv2.fillPoly(mask, pts=[eye_contour], color=255)

            # Extract pixel values inside the eye region
            eye_region_pixels = frame[mask > 0]

            # Normalize standard deviation of pixel intensities
            std_dev = np.sqrt(np.var(eye_region_pixels)) / 255.0
            
            # Compute AreaEAR modulated by color variance
            area_colour_ear = area_ear*std_dev

            return area_colour_ear
        
        # === END EAR AUXILIARY FUNCTIONS ===

        # === Main EAR Computation ===
        if ear_type == 'AreaEAR':
            right_eye_landmarks, left_eye_landmarks = _get_eyes_landmarks(
                frame     = frame, 
                landmarks = landmarks,
                show      = show,
                draw      = draw
                )
            right_eyebrow_landmarks, left_eyebrow_landmarks = _get_eyebrows_landmarks(
                frame     = frame, 
                landmarks = landmarks,
                show      = show,
                draw      = draw
                )
            y_ear_right = _compute_area_ear(
                eye_landmarks     = right_eye_landmarks,
                eyebrow_landmarks = right_eyebrow_landmarks)
            
            y_ear_left  = _compute_area_ear(
                eye_landmarks     = left_eye_landmarks,
                eyebrow_landmarks = left_eyebrow_landmarks
                )

        elif ear_type == 'AreaColourEAR':
            right_eye_landmarks, left_eye_landmarks = _get_eyes_landmarks(
                frame     = frame, 
                landmarks = landmarks,
                show      = show,
                draw      = draw
                )
            right_eyebrow_landmarks, left_eyebrow_landmarks = _get_eyebrows_landmarks(
                frame     = frame, 
                landmarks = landmarks,
                show      = show,
                draw      = draw
                )
            y_ear_right = _compute_area_colour_ear(
                frame             = frame, 
                eye_landmarks     = right_eye_landmarks, 
                eyebrow_landmarks = right_eyebrow_landmarks
                )
            y_ear_left  = _compute_area_colour_ear(
                frame             = frame, 
                eye_landmarks     = left_eye_landmarks, 
                eyebrow_landmarks = left_eyebrow_landmarks
                )

        elif ear_type == 'DefaultEAR':
            right_eye_landmarks, left_eye_landmarks = _get_eyes_landmarks(
                frame     = frame, 
                landmarks = landmarks,
                show      = show,
                draw      = draw
                )
            y_ear_right = _compute_default_ear(
                eye_landmarks = right_eye_landmarks
                )
            y_ear_left  = _compute_default_ear(
                eye_landmarks = left_eye_landmarks
                )

        else:
            raise AttributeError(f"Selected EAR type '{ear_type}' is not defined.")

        return y_ear_right, y_ear_left


    def set_y_ear_signal(
            self, 
            frame: np.ndarray, 
            landmarks: Any, 
            ear_type: str, 
            show: bool,
            draw: bool
            ) -> None:  
        """
        Compute and update the EAR for Palpebral Fissure Height signal, using the specified EAR computation method.
          - Appends new yR values to the corresponding deques (`y_ear_right`, `y_ear_left`).
          - Updates the `*_current` and `*_previous` attributes for both eyes.

        Args:
            frame (np.ndarray):
                The input video frame.
            landmarks:
                Dlib facial landmark predictor result containing facial keypoints.
            ear_type (str):
                Method to compute EAR for y. Options:
                    - "DefaultEAR"       → Original formula based on landmark distances and its ratio.
                    - "AreaEAR"          → Ratio of eye contour area to eye-eyebrow contour area.
                    - "AreaColourEAR"    → AreaEAR modulated by pixel intensity variance.
            show (bool):
                Flag to enable or disable displaying the frame. Defaults to True.
            draw (bool):
                Flag to enable or disable drawing landmarks on the frame. Defaults to True.
        """
        
        # === Step 1: Compute new EAR for y values ===
        y_ear_right_value, y_ear_left_value = self._compute_ear(
            frame     = frame,
            landmarks = landmarks,
            ear_type  = ear_type,
            show      = show,
            draw      = draw
            )
        
        # === Step 2: Append values to signals ===
        self.update_signal(
            signal_name  = "y_ear_right",
            signal_value = y_ear_right_value
            )
        self.update_signal(
            signal_name  = "y_ear_left", 
            signal_value = y_ear_left_value
            )

        # === Step 3: Update previous/current tracking values ===
        self.y_ear_right_previous = self.y_ear_right_current
        self.y_ear_right_current  = y_ear_right_value
        self.y_ear_left_previous  = self.y_ear_left_current
        self.y_ear_left_current   = y_ear_left_value


    def set_s_ear_signal(
            self, 
            s_ear_right: float, 
            s_ear_left: float
            ) -> None:
        """
        Update the EAR for the smoothed Palpebral Fissure Height signals for both eyes with the newly computed values.
            - Appends the new sR values to the corresponding deques (`s_ear_right`, `s_ear_left`).
            - Updates the `*_previous` attributes with the latest values for continuity tracking.

        Args:
            s_ear_right (float):
                EAR for the smoothed y value for the right eye.
            s_ear_left (float):
                EAR for the smoothed y value for the left eye.
        """
        # === Step 1: Append new smoothed y values ===
        self.update_signal(
            signal_name  = "s_ear_right", 
            signal_value = s_ear_right
            )
        self.update_signal(
            signal_name  = "s_ear_left", 
            signal_value = s_ear_left
            )

        # === Step 2: Update historical tracking values ===
        self.s_ear_right_previous = s_ear_right
        self.s_ear_left_previous  = s_ear_left


    def get_y_ear_plot(
            self, 
            ear_type:str, 
            signal_duration:float, 
            subject_id:int,
            save_plots:bool
            )-> None:
        """
        Plot the raw EAR for Palpebral Fissure Height (y) signals for both eyes over the recorded time vector.

        Args:
            ear_type (str):
                The EAR computation method used (e.g., "DefaultEAR", "AreaEAR").
            signal_duration (float):
                Duration of the processed signal (in seconds).
            subject_id (int):
                Identifier for the subject or video being analysed.
        """
        
        # === Extract signals and time ===        
        right_y_ear_signal = self.y_ear_right
        left_y_ear_signal  = self.y_ear_left
        time_vector          = self.time_deque

        # === Create figure and axis ===
        _, ax = plt.subplots(dpi=100, figsize=(10, 6), tight_layout=True)

        # Plot right and left eye signals
        ax.plot(
            time_vector, 
            right_y_ear_signal, 
            label="Observed Signal - Right y", 
            color="#66425B"
            )
        ax.plot(
            time_vector, 
            left_y_ear_signal, 
            label="Observed Signal - Left y",  
            color="#1F5E9D"
            )

        # === Title and labels ===
        ax.set_title(f'Observed Raw Signal for y - {ear_type} | Signal Duration {round_feature(signal_duration,2)} s \n Video {subject_id}',
                     fontsize=14, 
                     fontweight="light")
        ax.set_xlabel("Time (s)", fontsize=12)
        ax.set_ylabel("y", fontsize=12)

        # === Grid and legend ===
        ax.grid(which='both', linestyle='--', color = "gray", linewidth=0.5)
        legend = ax.legend(loc="upper right", fontsize=10, frameon=True, shadow=True, facecolor='white')
        legend.set_draggable(True)

        
        # === Render plot ===
        plt.draw()

        # Save figure
        if save_plots:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            sink_path = f"{BASE_DIR}/data/processed/images/yEARPlot_{subject_id}_{timestamp}.png"
            plt.savefig(sink_path, dpi=100)

            logger_process.debug(f"Saved plot 'yEARPlot' in {sink_path}")

    
    class BlinkCurves():
        """
        Handles blink curve processing, including buffering, state tracking and multiprocessing for asynchronous computation of blink curves.

        Attributes:
            blink_curve_limit_size (float): Time limit to consider a valid blink curve (seconds). Defaults to 2 seconds.
            blink_curves_output_queue (mp.JoinableQueue): Output queue for processed blink curves.
            blink_curve_start_frame (int): Frame index to begin a new blink curve.

            blink_state (bool): Current state of blink detection (active/inactive).
            blink_frames_length (int): Number of frames in the current blink curve.
            raw_blink_plotter (Optional[Any]): Placeholder for raw blink plotting logic.
            blink_curve_cutoff_freq (float): Cutoff frequency in Hz.
            blink_curve_filter_fps (float): Sampling rate to consider for filtering (frames per second).
            blink_curve_filter_order (int): Filter order adjusted if curve is too short.
            filtered_blink_plotter (Optional[Any]): Placeholder for filtered blink plotting logic.
            norm_blink_plotter (Optional[Any]): Placeholder for normalized blink plotting logic.
            blink_curves_processing_queue (mp.JoinableQueue): Queue for processing extracted blink curves.
            stop_event (mp.Event): Event flag to signal process termination.
            process (mp.Process): Background process handling curve computation.
        """

        def __init__(
                self,
                blink_curve_limit_size: float, 
                blink_curves_output_queue: mp.JoinableQueue, 
                blink_curve_start_frame:  int,
                blink_curve_cutoff_freq: float,
                blink_curve_filter_fps: float,
                blink_curve_filter_order: int
                ) -> None:
            
            """
            Initialize BlinkCurves

            Args:
                blink_curve_limit_size (float):
                    Time limit to consider a valid blink curve (seconds). Defaults to 2 seconds.
                blink_curves_output_queue (mp.JoinableQueue):
                    Output queue for processed blink curves.
                blink_curve_start_frame (int):
                    Frame index to begin a new blink curve.
                blink_curve_cutoff_freq (float):
                    Cutoff frequency in Hz.
                blink_curve_filter_fps (float):
                    Sampling rate to consider for filtering (frames per second).
                blink_curve_filter_order (int):
                    Filter order adjusted if curve is too short.
            """
            # === Blink curve parameters ===
            self.blink_curve_limit_size:    float            = blink_curve_limit_size
            self.blink_curves_output_queue: mp.JoinableQueue = blink_curves_output_queue
            self.blink_curve_start_frame:   int              = blink_curve_start_frame
            self.blink_curve_cutoff_freq:   float            = blink_curve_cutoff_freq
            self.blink_curve_filter_fps:    float            = blink_curve_filter_fps
            self.blink_curve_filter_order:  int              = blink_curve_filter_order
            
            # === Blink state tracking ===
            self.blink_state:         bool = False
            self.blink_frames_length: int  = 0
            
            # === Plotter placeholders (extend later with visualization logic) ===
            self.raw_blink_plotter:      Optional[Any] = None
            self.filtered_blink_plotter: Optional[Any] = None
            self.norm_blink_plotter:     Optional[Any] = None
           
            # === Multiprocessing for blink curve processing ===
            self.blink_curves_processing_queue  = mp.JoinableQueue()
            self.stop_event                     = mp.Event()

            # Background process handles blink curve computation asynchronously
            self.process = mp.Process(
                target = self._process_blink_curve, 
                args = (self.blink_curves_processing_queue, self.stop_event), 
                daemon=True
                )
            self.process.start()


        def close_queues(
                self
                ) -> None:
            """
            Signal the background process to stop.
            """
            self.stop_event.set()
                   

        def check_blink_curve_update(
                self,
                raw_s_ear_right: np.array,
                raw_s_ear_left: np.array,
                time_deque: np.array,
                current_duration: float
                ) -> None:
            """
            Check and update the state of an ongoing blink curve.
            This method stores a raw blink curve if its duration has exceeded the default time limit.

            Args:
                raw_s_ear_right (np.array):
                    Sequence of raw EAR for s values for the right eye.
                raw_s_ear_left (np.array):
                    Sequence of raw EAR for s values for the left eye.
                time_deque (np.array):
                    Corresponding time vector (aligned with EAR for s signals).
                current_duration (float):
                    Duration of the current blink curve in seconds.
            """
            # === Update frame length tracker ===
            self.blink_frames_length += 1
            blink_start = self.blink_frames_length + self.blink_curve_start_frame

            # === Early exit if not enough samples collected ===
            if len(raw_s_ear_right) < blink_start:
                self.restart_blink_curve()
                logger_process.debug("Curve won't be stored - not enough samples.")
                return
            
            # === Check if blink curve must be stored ===
            if current_duration > self.blink_curve_limit_size and self.blink_frames_length > 1:
                # Store the completed blink curve
                self.store_blink_curve(
                    raw_s_ear_right = raw_s_ear_right, 
                    raw_s_ear_left  = raw_s_ear_left, 
                    time_deque         = time_deque
                    )


        def store_blink_curve(
                self,
                raw_s_ear_right: np.array,
                raw_s_ear_left: np.array,
                time_deque: np.array
                ) -> None:
            """
            Store a completed blink curve and optionally plot it:
              1. Slices the raw EAR for s signals corresponding to the current blink;
              2. Sends the curves to the processing queue;
              3. Optionally plots the curves;
              4. Restarts the blink frame counter.

            Args:
                raw_s_ear_right (np.array):
                    Raw EAR for s signal for the right eye.
                raw_s_ear_left (np.array):
                    Raw EAR for s signal for the left eye.
                time_deque (np.array):
                    Time deque corresponding to the signals.
            """

            # === Determine the start index of the current blink curve ===
            blink_start = self.blink_frames_length + self.blink_curve_start_frame

            # === Slice the signals for this blink ===
            blink_curve_right = raw_s_ear_right[-blink_start:-1]
            blink_curve_left = raw_s_ear_left[-blink_start:-1]
            time_deque = time_deque[-blink_start:-1]

            # === Send blink curves to the processing queue ===
            self.blink_curves_processing_queue.put((blink_curve_right, time_deque, "right"))
            self.blink_curves_processing_queue.put((blink_curve_left, time_deque, "left"))

            # === Reset frame length for the next blink curve ===
            self.restart_blink_curve()
        

        def restart_blink_curve(self)-> None:
            """
            Reset the current blink curve tracking.
            """
            self.blink_state         = False
            self.blink_frames_length = 0


        def _apply_low_pass_filter(
                self,
                raw_blink_curve: np.ndarray,
                cutoff_freq: float,
                fps: float,
                order: int
                ) -> Optional[np.array]:
            """
            Apply a low-pass Butterworth filter to smooth a raw blink curve.

            Args:
                raw_blink_curve (np.array):
                    The raw blink curve signal.
                cutoff_freq (float, optional):
                    Cutoff frequency in Hz.
                fps (float, optional):
                    Sampling rate (frames per second).
                order (int, optional):
                    Filter order. Adjusted if curve is too short.

            Returns:
                Optional[np.array]:
                    Filtered blink curve, or None if the curve is too short.
            """
            
            n_samples = len(raw_blink_curve)

            # === Safety check: ensure sufficient points for filtering ===
            order = min(order, (len(raw_blink_curve)//3)-1)
            if n_samples <= 3 * (order + 1):
                order -=1
            if order <2:
                return None  # curve too short for reliable filtering

            # === Compute normalized cutoff frequency for Butterworth filter ===
            # Set Nyquist Frequency
            nyq = 0.5 * fps
            # Set cutoff frequency
            normal_cutoff = cutoff_freq / nyq

            # === Apply low-pass Butterworth filter ===
            try:
                num_coeffs, den_coeffs = butter(
                    N      = order, 
                    Wn     = normal_cutoff, 
                    btype  = 'low', 
                    analog = False
                    )
                filtered_blink_curve = filtfilt(
                    b = num_coeffs, 
                    a = den_coeffs, 
                    x = raw_blink_curve
                    )
            except Exception as e:
                logger_process.error(f"Skipped filter due to error: {e}")
                filtered_blink_curve = raw_blink_curve

            return filtered_blink_curve


        def _truncate_curve(
                self, 
                blink_curve: np.array
                ) -> np.array:
            """
            Truncate a blink curve based on two conditions:
            1. The first point where the curve exceeds its initial value.
            2. The first descending point after the ascending phase starts.
            The truncation ensures the curve captures a full blink cycle (closing + opening) while avoiding overshooting values.
            
            Args:
                blink_curve (np.ndarray):
                    Array of blink curve values (e.g., EAR for s).

            Returns:
                np.array or None:
                    Truncated blink curve from the start up to the first value exceeding the initial value, if conditions to truncate.
            """

            # == Check if size is valid to truncate ==
            if len(blink_curve) < 4:
                return None

            # == Check Condition 1: First point greater than the initial value ==
            greater_than_start = blink_curve > blink_curve[0]
            if np.any(greater_than_start):
                limit_exceed_start = np.argmax(greater_than_start)
            else:
                limit_exceed_start = len(blink_curve)  # no exceed → keep entire curve

            # == Check Condition 2: Check end of ascending phase ==
            # Compute frame-to-frame deltas
            deltas = np.diff(blink_curve)

            # Find first ascending frame (where slope becomes positive)
            ascending_frames = np.where(deltas > 0)[0]
            if len(ascending_frames) < 2:
                return None  # no valid ascending phase
            first_ascending_frame = ascending_frames[1]  # skip the very first increase (noise-safe)

            # Find descending frames after ascending starts
            descending_frames = np.where(deltas < 0)[0]
            valid_descending = descending_frames[descending_frames > first_ascending_frame]
            if len(valid_descending) == 0:
                return None  # no descent → return as is
            limit_after_descent = valid_descending[0]

            # Final truncation index = earliest limiting condition
            limit_frame = min(limit_exceed_start, limit_after_descent)

            return blink_curve[:limit_frame]


        def _validate_blink_curve(
                self,
                blink_curve: np.array
                ) -> bool:
            """
            Validate if a blink curve is valid by checking if it has a descending phase followed by an ascending phase.

            Args:
                blink_curve (np.array):
                    Sequence of blink curve values (EAR for s).

            Returns:
                bool:
                    Flag that is True if the curve has a valid descending-then-ascending pattern, False otherwise.
            """
            
            if len(blink_curve)< 3:
                return False
            
            # == Determine the index of the minimum value (transition from descending to ascending) ==
            min_value  = np.argmin(blink_curve)

            # == Compute differences before and after the minimum ==
            delta_desc = np.diff(blink_curve[:min_value])
            delta_asc  = np.diff(blink_curve[min_value:])

            # == Check descending phase: no positive difference allowed ==
            descending = not np.any(delta_desc> 0)

            # == Check ascending phase: cumulative change must be positive ==
            ascending = np.sum(delta_asc) > 0

            return descending and ascending


        def _process_blink_curve(
                self,
                blink_curves_processing_queue: mp.JoinableQueue,
                stop_event: Any
                ) -> None:
            """
            Background process to filter, validate, truncate, and output blink curves:
              1. Reads raw blink curves from a processing queue;
              2. Applies low-pass filtering;
              3. Truncates the curve to the relevant portion;
              4. Checks if the curve is valid;
              5. Sends it to the output queue for feature extraction.

            Args:
                blink_curves_processing_queue (mp.JoinableQueue):
                    Queue containing raw blink curves as tuples (curve, time_vector, eye).
                stop_event (mp.Event):
                    Event flag to signal the process to stop.
            """

            while not stop_event.is_set() or not blink_curves_processing_queue.empty():
                try:
                    # == Step 0 - Get blink curve from queue ==
                    raw_blink_curve, time_deque, eye = blink_curves_processing_queue.get(timeout=0.1)

                    if len(time_deque) > 1:
                        actual_fps = 1.0 / np.mean(np.diff(time_deque))
                    else:
                        actual_fps = self.blink_curve_filter_fps
                    # == Step 1 - Apply low pass filter ==
                    filtered_curve = self._apply_low_pass_filter(
                        raw_blink_curve = raw_blink_curve,
                        cutoff_freq     = self.blink_curve_cutoff_freq,
                        fps             = actual_fps,
                        order           = self.blink_curve_filter_order
                        )
                    if filtered_curve is None:
                        logger_process.debug("This curve won't be stored: not posssible to filter.")
                        continue #skip

                    # == Step 2 - Truncate the curve to the initial descending portion ==
                    truncated_curve = self._truncate_curve(
                        blink_curve = filtered_curve
                        )
                    if truncated_curve is None:
                        logger_process.debug("This curve won't be stored: not posssible to truncate.")
                        continue #skip
                    
                    # == Step 3 - Validate that the curve has a descending-then-ascending pattern ==
                    if not self._validate_blink_curve(truncated_curve):
                        logger_process.debug("This curve won't be stored: not valid pattern.")
                        continue
                    
                    # == Step 4 - Send valid truncated curve to output queue for feature extraction ==
                    self.blink_curves_output_queue.put((truncated_curve, time_deque[:len(truncated_curve)], eye))

                except mp.queues.Empty:
                    continue

            # == Log when the processing loop finishes ==           
            logger_process.debug("Finished processing queue in BlinkCurves.")


class BlinkFeatures():
    """
    The BlinkFeatures class is responsible for computing and storing blink-related features:
      - duration_between_blinks: time interval between consecutive blinks;
      - blink_rate_per_minute: number of observed blinks per minute;
      - blink_nr: total number of blinks
      - blink_curve_coefficients: parameters describing the mathematical blink curve shape
      - blink_curve_SNR: signal-to-noise ratio of the blink curve
      - max_closing_velocity: peak speed of eyelid movement while closing
      - max_closing_velocity_time: time point (within the blink) when maximum closing velocity occurs
      - max_opening_velocity: peak speed of eyelid movement while opening
      - max_opening_velocity_time: time point (within the blink) when maximum opening velocity occurs
      - blink_curve_amplitude: maximum eyelid displacement (blink depth)
      - blink_curve_duration: total duration of a blink (closing + opening phases)
      - blink_curve_closing_duration: time taken for the eyelid to close during a blink
      - blink_curve_opening_duration: time taken for the eyelid to open during a blink

    Attributes:
        fps (float):
            Frames per second of the recorded video.
        sliding_window (int):
            Window length (in frames) for feature aggregation.
        rounding (int):
            Number of decimals to round feature values.
        curve_order (int):
            Order of polynomial for curve fitting.
        default_value (str):
            Default value used when no data is available.
        features_dict (dict):
            Dictionary storing feature descriptions and statistics. This dictionary is created from `configs/blink_features.json` file located in the project base directory.
        plot_queue (Optional[mp.Queue]):
            Queue used to send features for plotting.
        blink_curves_queue (mp.Queue):
            Queue containing processed blink curves for analysis.
        stop_event (mp.Event):
            Event flag to stop the background process.
        process_features_offline (mp.Process):
            Background process computing features asynchronously.
        snr_minimum_value(float):
            Minimum value of SNR for a curve to be accepted for feature extraction.
    """

    def __init__(
            self,
            blink_curves_queue: mp.Queue,
            stop_event: Any,
            fps: float,
            plot_queue: Optional[mp.Queue] = None,
            sliding_window: int = 10,
            rounding: int = 3,
            curve_order: int = 5,
            default_value: str = "No data",
            snr_minimum_value: float = 25,
            convergence_logger = None,
            ) -> None:
            
        """
        Initialize BlinkFeatures

        Args:
            blink_curves_queue (mp.Queue):
                Queue providing blink curves to analyse.
            stop_event (mp.Event):
                Event flag to terminate the background process.
            fps (float):
                Frame rate of the video.
            plot_queue (Optional[mp.Queue], optional):
                Queue for sending features for plotting. Defaults to None.
            sliding_window (int, optional):
                Window size (in frames) for feature computation. Defaults to 10.
            rounding (int, optional):
                Decimal precision for feature values. Defaults to 3.
            curve_order (int, optional):
                Polynomial order for curve fitting. Defaults to 5.
            default_value (str, optional):
                Default string when it is not possible to extract features.
            snr_minimum_value(float, optional):
                Minimum value of SNR for a curve to be accepted for feature extraction.
        """

        # === Feature computation parameters ===
        self.fps = fps
        self.sliding_window = sliding_window
        self.rounding = rounding
        self.curve_order = curve_order
        self.default_value = default_value
        self.snr_minimum_value = snr_minimum_value

        # === Logger for convergence issues in curve fitting ===
        self.convergence_logger = convergence_logger

        # === Define feature dictionary with metadata for each feature ===
        manager = mp.Manager()

        with open(os.path.join(BASE_DIR, "configs/blink_features.json"), "r", encoding="utf-8") as f:
            features_dict = json.load(f)

        # Features for plots
        self.plot_queue = plot_queue

        # Convert feature dictionary to a managed dictionary for multiprocessing
        self.features_dict = dict_to_manager_dict(
            dictionary = features_dict,
            manager    = manager
            )

        # === Set blink curve queue and start background feature computation process ===
        self.blink_curves_queue       = blink_curves_queue
        self.stop_event               = stop_event
        self.process_features_offline = mp.Process(
            target = self._update_features_offline, 
            args   = (self.blink_curves_queue, self.stop_event, self.plot_queue), 
            daemon = True
            )
        self.process_features_offline.start()

    # == Feature Extraction Methods ==
    def get_blink_duration(
            self, 
            blink_prediction_times: list[float], 
            curr_timestamp: float
            )-> float:
        """
        Compute the duration since the previous blink.

        Args:
            blink_prediction_times (list[float]):
                List of timestamps (in seconds) where blinks were detected.
            curr_timestamp (float):
                Current timestamp (in seconds).

        Returns:
            float:
                Time difference (in seconds) between the current timestamp and the last detected blink.
                If no blinks are recorded, the full `curr_timestamp` is returned.
        """
        previous_blink_time = blink_prediction_times[-1] if blink_prediction_times else 0
        return curr_timestamp - previous_blink_time


    def _get_blink_curve_coefficients(
            self, 
            blink_curve: np.array, 
            curve_order: int
            ) -> Tuple[Optional[np.ndarray], Optional[float]]:
        """
        Estimate blink curve coefficients using an autoregressive (AR-like) model and compute the signal-to-noise ratio (SNR).

        Args:
            blink_curve (np.ndarray):
                1D array representing the blink curve signal.
            curve_order (int):
                Order of the AR model.

        Returns:
            Tuple[Optional[np.ndarray], Optional[float]]:
                - Estimated coefficients for the blink curve (or None if the curve is too short).
                - Signal-to-noise ratio (SNR) of the model in decibels (dB) (or None if the curve is too short).
        """
        blink_curve_size = len(blink_curve)

        # Ensure the signal is long enough to fit the chosen model order
        if blink_curve_size < curve_order:
            return None, None
        
        try:
            # == Step 0 - Convert curve to column vector ==        
            blink_curve_matrix = np.matrix(blink_curve).T

            # == Step 1 - Initialize Phi matrix for regression (size: curve_size x 2*curve_order) ==
            phi_matrix = np.zeros((blink_curve_size, 2*curve_order))
            phi_matrix[:curve_order,curve_order:] = np.identity(curve_order)

            # == Step 2 - Fill Phi matrix with lagged signal values ==
            for i in range(1,curve_order+1):
                phi_matrix[curve_order:,i-1] = blink_curve[curve_order-i:(blink_curve_size-i)]

            # == Step 3 - Compute coefficients via pseudoinverse ==
            blink_curve_coefficients = np.linalg.pinv(phi_matrix)*blink_curve_matrix
            blink_curve_coefficients = np.array(blink_curve_coefficients)[:,0]

            # == Step 4 - Compute SNR (dB): ratio of signal power to noise power ==
            predicted_blinks_curve = generate_n_order_curve(
                coefficients = blink_curve_coefficients,
                size         = blink_curve_size,
                order        = curve_order
                )
            signal_power           = blink_curve*blink_curve
            noise                  = blink_curve - predicted_blinks_curve
            noise_power            = noise*noise

            if sum(noise_power) == 0:
                return blink_curve_coefficients, float("inf")
            
            SNR = 10*np.log10(sum(signal_power)/sum(noise_power))

            return blink_curve_coefficients, SNR
        
        except Exception as e:
            logger_process.error("An error occured while trying to get coefficients:", e)
            return None, None


    def _get_max_opening_velocity_time(
            self, 
            blink_curve: np.array, 
            time_vector: np.array
            ) -> Tuple[Optional[float], Optional[float]]:
        """
        Compute the maximum opening velocity and the corresponding time.

        Args:
            blink_curve (np.array):
                Blink curve corresponding to EAR of s.
            time_vector (np.array):
                Time values corresponding to the blink curve.

        Returns:
            Tuple[Optional[float], Optional[float]]:
                - Maximum opening velocity (positive derivative peak, as opening increases EAR).
                - Time (relative to blink start) when max opening velocity occurs.
                Returns (None, None) if no valid opening velocities are found.
        """
        # Approximate first derivative using discrete difference
        delta_time_vector = np.convolve(time_vector, np.array([1,-1]),'same')
        delta_blink_curve = np.convolve(blink_curve, np.array([1,-1]),'same')
        first_derivative= delta_blink_curve/delta_time_vector

        # Select positive velocities (opening phase)
        opening_velocities = first_derivative[1:][np.where(first_derivative[1:] > 0)[0]]

        if opening_velocities.size == 0:
            return None, None
        
        # Max absolute opening velocity
        max_opening_velocity = np.max(np.abs(opening_velocities))

        # Find time of occurrence
        max_opening_time = time_vector[np.where(first_derivative[1:] == max_opening_velocity)[0][0]+1] - time_vector[0]

        return max_opening_velocity, max_opening_time


    def _get_max_closing_velocity_time(
            self, 
            blink_curve: np.array, 
            time_vector: np.array
            ) -> Tuple[Optional[float], Optional[float]]:
        """
        Compute the maximum closing velocity and the corresponding time.

        Args:
            blink_curve (np.array):
                Blink curve corresponding to EAR of s.
            time_vector (np.array):
                Time values corresponding to the blink curve.

        Returns:
            Tuple[Optional[float], Optional[float]]:
                - Maximum closing velocity (positive derivative peak, as closing increases EAR).
                - Time (relative to blink start) when max closing velocity occurs.
                Returns (None, None) if no valid closing velocities are found.
        """
        # Approximate first derivative using discrete difference
        delta_time_vector = np.convolve(time_vector, np.array([1,-1]),'same')
        delta_blink_curve = np.convolve(blink_curve, np.array([1,-1]),'same')
        first_derivative = delta_blink_curve/delta_time_vector

        # Select negative velocities (closing phase)
        closing_velocities = first_derivative[np.where(first_derivative < 0)[0]]
        max_closing_velocity = np.max(np.abs(closing_velocities))

        # Find time of occurrence
        max_closing_time = time_vector[np.where(first_derivative == (-1)*max_closing_velocity)[0][0]] - time_vector[0]

        return max_closing_velocity, max_closing_time


    def _get_amplitude(
            self, 
            blink_curve: np.array
            ) -> float:
        """
        Compute the amplitude of a blink curve.
        Since the curve is normalized, the amplitude corresponds to how far
        the minimum value falls below the maximum. A value of 0.3 means the
        minimum is 30% below the maximum.

        Args:
            blink_curve (np.array):
                Blink curve corresponding to EAR of s.
        Returns:
            float: 
                Amplitude of the blink curve (maximum value).
        """
        return np.max(abs(blink_curve - blink_curve[0]))


    def _get_blink_curve_duration(
            self, 
            blink_curve: np.array, 
            time_vector: np.array
            ) -> Tuple[Optional[float], Optional[float], Optional[float]]:
        """
        Compute the total blink duration, closing duration, and opening duration.

        Args:
            blink_curve (np.array):
                Blink curve corresponding to EAR of s.
            time_vector (np.array):
                Time values corresponding to the blink curve.

        Returns:
            Tuple[Optional[float], Optional[float], Optional[float]]:
                - Total duration of the blink (closing + opening).
                - Closing duration (time until minimum curve value).
                - Opening duration (time after minimum curve value).
                Returns (None, None, None) if the inputs are invalid.
        """
        duration = time_vector[-1]-time_vector[0]
        min_value = np.min(blink_curve)
        # Find first index where the curve reaches its minimum value
        idx = np.where(round_feature(blink_curve, 6) == round_feature(min_value, 6))[0][0]
        
        closing_duration = time_vector[idx] - time_vector[0]
        opening_duration = duration - closing_duration

        return duration, closing_duration, opening_duration


    # == Feature Update Methods ==
    def _update_feature_stats(
            self, 
            feature_name: str, 
            feature_value: float,
            ) -> None:
        """
        Update the statistics for a given feature based on the configured stats.
        This function checks which statistics are enabled for the feature (mean, sd, max, min, total) and calls the corresponding update methods.

        Args:
            feature_name (str): 
                Name of the feature to update.
            feature_value (float):
                New value to include in the feature statistics.
        """
        # Retrieve list of statistics to compute for this feature
        feature_stats = self.features_dict[feature_name]["stats"]

        # Dynamically update each requested statistic
        if "sd" in feature_stats:
            self._update_feature_sd(
                feature_name  = feature_name, 
                feature_value = feature_value
                )
        if "mean" in feature_stats:
            self._update_feature_mean(
                feature_name  = feature_name,
                feature_value = feature_value
                )
        if "max" in feature_stats:
            self._update_feature_max(
                feature_name  = feature_name,
                feature_value = feature_value
                )
        if "min" in feature_stats:
            self._update_feature_min(
                feature_name  = feature_name,
                feature_value = feature_value
                )
        if "total" in feature_stats:
            self._update_feature_total(
                feature_name  = feature_name,
                feature_value = feature_value
                )


    def _update_feature_mean(
            self, 
            feature_name: str, 
            feature_value: float
            ) -> None:
        """
        Update the running mean for a given feature using a sliding window approach.
        If no previous mean exists, initialize it using the first value.

        Args:
            feature_name (str):
                Name of the feature to update.
            feature_value (float):
                New value to include in the running mean.
        """
        # Retrieve the current mean; None if not set yet
        current_mean = self.features_dict[feature_name].get("mean", None)

        if current_mean is None:
            new_mean = predict_mean(previous_mean_value=feature_value, new_value=feature_value,
                                 sliding_window=self.sliding_window)
        else:
            new_mean = predict_mean(previous_mean_value=current_mean, new_value=feature_value,
                                 sliding_window=self.sliding_window)

        self.features_dict[feature_name]["mean"] = new_mean

        # === Modified for Convergence Check ===
        if self.convergence_logger is not None:
            current_sd = self.features_dict[feature_name].get("sd", 0.0)
            count = self.features_dict[feature_name].get("_conv_count", 0) + 1
            self.features_dict[feature_name]["_conv_count"] = count
            self.convergence_logger.log(feature_name, count, float(new_mean), float(current_sd) ** 2 * count,
                                        raw_value=feature_value)


    def _update_feature_sd(
            self,
            feature_name: str, 
            feature_value: float
            ) -> None:
        """
        Update the running standard deviation (SD) for a given feature using a sliding window.
        Args:
            feature_name (str):
                Name of the feature to update.
            feature_value (float):
                New value to include in the running SD calculation.
        """
        # Retrieve current SD and mean values; None if not yet computed
        current_sd = self.features_dict[feature_name].get("sd", None)
        current_mean = self.features_dict[feature_name].get("mean", None)

        if current_sd is None:
            # Initialize SD for the first observation
            self.features_dict[feature_name]["sd"] = predict_standard_deviation(
                previous_standard_deviation = 0,
                previous_mean_value         = feature_value,
                new_value                   = feature_value,
                sliding_window              = self.sliding_window
                )
        else:
            # Update SD using the previous SD, current mean, and new observation
            self.features_dict[feature_name]["sd"] = predict_standard_deviation(
                previous_standard_deviation = current_sd, 
                previous_mean_value         = current_mean, 
                new_value                   = feature_value, 
                sliding_window              = self.sliding_window
                )


    def _update_feature_max(
            self,
            feature_name: str, 
            feature_value: float
            ) -> None:
        """
        Update the running maximum value for a given feature.

        Args:
            feature_name (str):
                Name of the feature to update.
            feature_value (float):
                New value to compare against the current maximum.
        """
        current_max = self.features_dict[feature_name].get("max", None)
        if current_max is None:
            # Initialize maximum with the first observation
            self.features_dict[feature_name]["max"] = feature_value
        else:
            # Update maximum if the new value is greater
            self.features_dict[feature_name]["max"] = np.maximum(current_max, feature_value)


    def _update_feature_min(
            self,
            feature_name: str, 
            feature_value: float
            ) -> None:
        """
        Update the running minimum value for a given feature.

        Args:
            feature_name (str):
                Name of the feature to update.
            feature_value (float):
                New value to compare against the current minimum.
        """
        current_min = self.features_dict[feature_name].get("min", None)
        if current_min is None:
            # Initialize minimum with the first observation
            self.features_dict[feature_name]["min"] = feature_value
        else:
            # Update minimum if the new value is smaller
            self.features_dict[feature_name]["min"] = np.minimum(current_min, feature_value)


    def _update_feature_total(
            self,
            feature_name: str, 
            feature_value: float
            ) -> None:
        """
        Update the running total for a given feature.

        Args:
            feature_name (str):
                Name of the feature to update.
            feature_value (float):
                Value to add to the current total.
        """
        current_total = self.features_dict[feature_name].get("total", None)
        if current_total is None:
            # Initialize total with the first observation
            self.features_dict[feature_name]["total"] = feature_value
        else:
            # Increment total with the new value
            self.features_dict[feature_name]["total"] += feature_value


    def update_features_online(
            self, 
            blinks_duration: float
            ) -> None:
        """
        Update online blink-related features for each detected blink:
            1. Total number of blinks (`blink_nr`).
            2. Duration between consecutive blinks (`duration_between_blinks`).
            3. Blink rate in blinks per minute (`blink_rate_per_minute`).

        Args:
            blinks_duration (float):
                Time interval (in seconds) since the previous blink.
        """
        self._update_feature_stats("blink_nr", 1)

        # Update features that require at least 2 blinks
        total_blinks = self.features_dict["blink_nr"].get("total", 0)
        if total_blinks > 1:
            self._update_feature_stats(
                feature_name  = "duration_between_blinks",
                feature_value = blinks_duration
                )
            self._update_feature_stats(
                feature_name  = "blink_rate_per_minute",
                feature_value = 60/blinks_duration
                )


    def _update_features_offline(
            self, 
            blink_curves_queue: mp.Queue, 
            stop_event: Any, 
            plot_queue: mp.Queue
            ) -> None:
        """
        Process blink curves from a queue and update offline blink features:
         1. Retrieves blink curves from `blink_curves_queue`;
         2. Extracts features;
         3. Updates feature statistics;
         4. Optionally sends data for plotting. 

        Args:
            blink_curves_queue (mp.Queue):
                Queue containing blink curves to process.
            stop_event (mp.Event):
                Event to signal stopping of processing.
            plot_queue (Optional[mp.Queue]):
                Queue to send curves and features for plotting.
        """

        mean_predicted_curve  = []
        accepted_curves       = 0
        mean_delta_time       = 0
        mean_curve_length     = 0

        while not stop_event.is_set() or not blink_curves_queue.empty():
            try:
                # === Step 0: Retrieve blink curve from queue ===
                blink_curve_pre_norm, time_vector, eye = blink_curves_queue.get(timeout=0.1)
                #logger_process.debug("blink_curve:", blink_curve)

                # === Step 1: Normalize curve to max value ===
                max_value = np.max(blink_curve_pre_norm)
                blink_curve = blink_curve_pre_norm/max_value

                try:
                    # === Step 2: Extract features ===
                    # 2.1 Coefficients & SNR
                    coefficients, snr = self._get_blink_curve_coefficients(
                        blink_curve = blink_curve, 
                        curve_order = self.curve_order
                        )
                        
                    # Validate SNR
                    if snr < self.snr_minimum_value:
                        continue
                    
                    # 2.2 Closing features
                    closing_velocity, closing_time = self._get_max_closing_velocity_time(
                        blink_curve = blink_curve,
                        time_vector = time_vector
                        )

                    # 2.3 Opening features
                    opening_velocity, opening_time = self._get_max_opening_velocity_time(
                        blink_curve = blink_curve,
                        time_vector = time_vector
                        )

                    # 2.4 Amplitude features
                    amplitude = self._get_amplitude(
                        blink_curve = blink_curve
                        )

                    # 2.5 Duration features
                    duration, closing_duration, opening_duration = self._get_blink_curve_duration(
                        blink_curve = blink_curve,
                        time_vector = time_vector)
                    

                except Exception as e:
                    logger_process.error(f"Not possible to process this blink curve due to {e}")
                    continue
                
                # === Step 3: Update features dictionary ===
                self._update_feature_stats(
                    feature_name  = "blink_curve_coefficients",
                    feature_value = coefficients,
                )

                self._update_feature_stats(
                    feature_name="blink_curve_SNR",
                    feature_value=snr,
                )

                self._update_feature_stats(
                    feature_name="max_closing_velocity",
                    feature_value=closing_velocity,
                )

                self._update_feature_stats(
                    feature_name="max_closing_velocity_time",
                    feature_value=closing_time,
                )

                self._update_feature_stats(
                    feature_name="max_opening_velocity",
                    feature_value=opening_velocity,
                )

                self._update_feature_stats(
                    feature_name="max_opening_velocity_time",
                    feature_value=opening_time,
                )

                self._update_feature_stats(
                    feature_name="blink_curve_amplitude",
                    feature_value=amplitude,
                )

                self._update_feature_stats(
                    feature_name="blink_curve_duration",
                    feature_value=duration,
                )

                self._update_feature_stats(
                    feature_name="blink_curve_closing_duration",
                    feature_value=closing_duration,
                )

                self._update_feature_stats(
                    feature_name="blink_curve_opening_duration",
                    feature_value=opening_duration,
                )


                # === Step 4: Update mean predicted curve & plotting ===

                accepted_curves       += 1
                mean_delta_time       = (mean_delta_time*(accepted_curves-1)+np.mean(np.diff(time_vector)))/accepted_curves
                mean_curve_length     = (mean_curve_length*(accepted_curves-1) + len(blink_curve))/accepted_curves
                if plot_queue is not None:
                    logger_process.debug(f"New blink curve extracted (total of processed curves: {accepted_curves})")
                    plot_queue.put((blink_curve, time_vector, self.get_features(),eye))

                    # Update mean predicted curve
                    if len(mean_predicted_curve) == 0:
                        mean_predicted_curve = blink_curve
                    else:
                        # Stretch current curve to mean length
                        stretched_curve = np.interp(
                            np.linspace(0, 1, int(mean_curve_length)), 
                            np.linspace(0, 1, len(blink_curve)), 
                            blink_curve
                            )
                        # Stretch previous mean curve
                        new_predicted_curve = np.interp(
                            np.linspace(0, 1, int(mean_curve_length)), 
                            np.linspace(0, 1, len(mean_predicted_curve)), 
                            mean_predicted_curve
                            )
                        
                        # Update running mean of predicted curve
                        mean_predicted_curve = (new_predicted_curve*(accepted_curves-1) + stretched_curve)/accepted_curves
                    
                    # Send mean predicted curve for plotting
                    plot_queue.put((mean_predicted_curve, np.arange(int(mean_curve_length))*mean_delta_time, None, None))

            except mp.queues.Empty:
                continue

            blink_curves_queue.task_done()


        logger_process.debug(f"Finished processing queue in BlinkFeatures.\nA total of {accepted_curves} curves were processed.")


    def get_features(
            self, 
            feature: Optional[str] = None, 
            feature_stat: Optional[str] = None
            ) -> Union[dict, float, int, str]:
        """
        Retrieve blink features with optional filtering by feature name and statistic.
        This method constructs a structured dictionary of all features with their descriptions and current statistics.
        Each statistic value is rounded according to the configured rounding parameter.
        You can optionally retrieve:
            - A specific feature (returns all its stats)
            - A specific statistic of a specific feature (returns single value)

        Args:
            feature (Optional[str]):
                Name of the feature to retrieve. If None, returns all features.
            feature_stat (Optional[str]):
                Name of the statistic to retrieve for the given feature. Ignored if `feature` is None.

        Returns:
            Union[dict, float, int, str]:
                - If no feature is specified: returns a dict of all features with stats.
                - If feature is specified but no statistic: returns a dict of that feature’s stats.
                - If both feature and statistic are specified: returns the rounded value of that statistic.
                - If a feature/statistic does not exist, returns `self.default_value`.
        """
        
        if feature:
            feature_content_in_dict = self.features_dict.get(feature, {})
            rounding = feature_content_in_dict.get("rounding", self.rounding)

            if feature_stat:
                feature_value = feature_content_in_dict.get(feature_stat, self.default_value)
                return round_feature(feature_value, rounding)
            
            else:
                return {
                    "description": feature_content_in_dict.get("description", ""),
                    **{stat: round_feature(feature_content_in_dict.get(stat, self.default_value), rounding) 
                       for stat in feature_content_in_dict.get("stats", [])}
                }
        else:
            return {
                feat_name: {
                    "description": feature_content_in_dict.get("description", ""),
                    **{stat: round_feature(feature_content_in_dict.get(stat, self.default_value), 
                                           feature_content_in_dict.get("rounding", self.rounding)) 
                                           for stat in feature_content_in_dict.get("stats", [])}
                }
                for feat_name, feature_content_in_dict in self.features_dict.items()
            }


class BlinkDetector():
    """
    BlinkDetector class is responsible for detecting blinks in video frames:
        - Extracts facial landmarks
        - Compute Eye Aspect Ratio (EAR)
        - Detects blinks based on processed EAR
        - Manages blink feature extraction and optional visualization

     Attributes:
        buffer_size (int):
            Maximum number of frames to buffer, taken from the video input.
        print_results (bool):
            Flag to enable or disable printing detection results to the console/log.
        model (Any):
            Model configurations. Currently a dictionary.
        blink_curves_queue (mp.JoinableQueue):
            Queue for storing blink curve data for processing.
        stop_event (mp.Event):
            Event flag used to stop multiprocessing workers safely.
        signals (BlinkSignals):
            Object that handles EAR signal buffering, filtering, and blink detection logic.
        features (BlinkFeatures):
            Object responsible for computing blink-related features.
        blink_window (BlinksWindow | None):
            Optional visualization window for real-time blink statistics.
        plot_queue (mp.Queue | None):
            Queue for passing data to the visualization window, if enabled.
    """

    # === Modified for Convergence Check ===
    def __init__(
            self,
            video: Any,
            print_results: bool,
            blink_window_flag: bool = True,
            model: str = "probability_model",
            convergence_logger= None,
            ) -> None:
        """
        Initialize BlinkDetector

        Args:
            video (Any):
                An object representing the video input (from VideoSourceFactory), expected to have a `max_frames` attribute and `fps`.
            print_results (bool):
                Flag to enable or disable printing of blink detection results.
            blink_window_flag (bool, optional):
                Flag to enable or disable displaying blinks UI window. Defaults to True.
            model (str, optional): 
                The name of the model to initialize. Defaults to `"probability_model"`.
                At present, only `"probability_model"` is implemented.

        """
        # == Set Buffer Size ==
        self.buffer_size = video.max_frames

        # === Modified for Convergence Check ===
        self.convergence_logger = convergence_logger

        # == Initialize Blink Model ==
        self.model = self._init_model(
            model = model
            )
        initial_s = self._get_model_detection_parameters(
            parameters_type = "static_parameters",
            parameter       = 'initial_s'
            )

        # == Initialize Queues ==
        self.blink_curves_queue = mp.JoinableQueue()
        self.stop_event = mp.Event()

        # == Initialize Blink Signals ==
        self.signals = BlinkSignals(
            buffer_size               = self.buffer_size, 
            initial_s              = initial_s, 
            blink_curves_output_queue = self.blink_curves_queue
            )

        # == Initialize Blink Features and Blinks Window ==
        sliding_window = self._get_model_detection_parameters(
            parameters_type = "static_parameters",
            parameter       = 'sliding_window'
            )
        

        self.plot_queue = mp.Queue()

        # === Modified for Convergence Check ===
        self.features = BlinkFeatures(
            blink_curves_queue = self.blink_curves_queue,
            stop_event         = self.stop_event,
            fps                = video.fps,
            plot_queue         = self.plot_queue,
            sliding_window     = sliding_window,
            convergence_logger = convergence_logger
            )

        self.blink_window = BlinksWindow(
            blink_features = self.features.get_features(),
            features_queue = self.plot_queue,
            plot_flag      = blink_window_flag
            )

        # Set print results config
        self.print_results = print_results


    # === Model Methods ===
    def _init_model(
            self, 
            model: str = "probability_model"
            ) -> dict:
        """
        Initialize the blink detection model with default parameters.
        This method loads the specified blink detection model configuration from a JSON file.
        Currently, only the `probability_model` is supported, which is loaded from the `configs/blink_prob_model.json` file located in the project base directory.

        Args:
            model (str, optional): 
                The name of the model to initialize. Defaults to `"probability_model"`.
                At present, only `"probability_model"` is implemented.

        Returns:
            dict:
                The parsed JSON configuration of the specified model.
        """
        if model == "probability_model":
            with open(os.path.join(BASE_DIR, "configs/blink_prob_model.json"), "r", encoding="utf-8") as f:
                return json.load(f)


    def _get_model_ear_parameters(
            self, 
            parameter: Optional[str] = None
            ) -> Union[Any, dict]:
        """
        Retrieve EAR (Eye Aspect Ratio) parameters from the model configuration.
        This method provides access to the EAR-related parameters stored in the model configuration. 
        A single parameter or the entire dictionary of EAR parameters can be retrieved.

        Args:
            parameter (Optional[str], optional):
                The name of the specific EAR parameter to retrieve. 
                If `None` (default), all EAR parameters are returned.

        Returns:
            Union[Any, dict]:
                - If `parameter` is specified: returns the value of that EAR parameter.
                - If `parameter` is `None`: returns the dictionary of all EAR parameters.
        """
        if parameter:
            return self.model['model_parameters']['ear_parameters'][parameter]
        else:
            return self.model['model_parameters']['ear_parameters']


    def _get_model_detection_parameters(
            self,
            parameters_type: str,
            parameter: Optional[str] = None
            ) -> Union[Any, dict]:
        """
        Retrieve detection parameters from the model configuration.
        This method provides access to detection-related parameters defined in the model configuration.
        It is possible to retrieve the entire dictionary of parameters for a given parameter type, or a single parameter within that type by name.

        Args:
            parameters_type (str):
                The category of detection parameters to retrieve (e.g., `"static_parameters"`).
            parameter (Optional[str], optional):
                The name of a specific parameter within the given type (e.g., `"sliding_window"`).
                If `None` (default), all parameters of that type are returned.

        Returns:
            Union[Any, dict]:
                - If `parameter` is specified: returns the value of that parameter.
                - If `parameter` is `None`: returns the dictionary of all parameters for the given `parameters_type`.
        """
        if parameter:
            return self.model['model_parameters']['detection_parameters'][parameters_type][parameter]
        else:
            return self.model['model_parameters']['detection_parameters'][parameters_type]


    def _get_blink_state(
            self
            ) -> bool:
        """
        Retrieve the current blink state from the model.
        This method returns whether the model currently considers the subject to be in a blink state or not.

        Returns:
            bool:
                The current blink state (`True` if in blink state, `False` otherwise).
        """
        return self.model['model_parameters']['in_blink_state']


    def _set_blink_state(
            self, 
            blink_state: bool
            ) -> None:
        """
        Update the blink state in the model.
        This method sets the internal blink state flag in the model configuration.

        Args:
            blink_state (bool): The new blink state to set.
        """
        self.model['model_parameters']['in_blink_state'] = blink_state


    def _set_model_detection_parameters(
            self,
            updated_value: Any,
            parameters_type: str,
            parameter: Optional[str] = None
            ) -> None:
        """
        Update detection parameters in the model configuration.
        This method allows updating either a single parameter within a detection parameter type or all parameters of a given type.

        Args:
            updated_value (Any):
                The new value to assign. Can be a single parameter value or a dictionary if updating an entire parameter type.
            parameters_type (str):
                The category of detection parameters to update (e.g., `"static_parameters"`).
            parameter (Optional[str], optional):
                The name of a specific parameter to update (e.g., `"sliding_window"`). 
                If `None` (default), the entire set of parameters for the given type is replaced.
        """
        if parameter:
            self.model['model_parameters']['detection_parameters'][parameters_type][parameter] = updated_value
        else:
            self.model['model_parameters']['detection_parameters'][parameters_type] = updated_value


    def _update_detection_parameters(
            self, 
            blinks_duration: float
            ) -> None:
        """
        Update the model's blink detection based on the current blink duration.
        This method performs two main tasks:
            1. Estimates the mean and standard deviation of blink durations using a sliding window approach.
            2. Updates the corresponding hyperparameters (`blinks_mean` and `blinks_sd`) in the model configuration.

        Args:
            blinks_duration (float): 
                The duration of the most recently detected blink.
        """ 
        # == 1. Get current parameters ==
        blinks_mean = self._get_model_detection_parameters(
            parameters_type = "hyper_parameters",
            parameter       = "blinks_mean"
            )
        blinks_sd = self._get_model_detection_parameters(
            parameters_type = "hyper_parameters",
            parameter       = "blinks_sd"
            )
        sliding_window = self._get_model_detection_parameters(
            parameters_type = "static_parameters",
            parameter       = "sliding_window"
            )

        # == 2. Compute updated mean and standard deviation ==
        updated_blinks_mean = predict_mean(
            previous_mean_value = blinks_mean, 
            new_value           = blinks_duration, 
            sliding_window      = sliding_window
            )
        updated_blinks_sd = predict_standard_deviation(
            previous_standard_deviation = blinks_sd, 
            previous_mean_value         = blinks_mean, 
            new_value                   = blinks_duration, 
            sliding_window              = sliding_window
            )

        # == 3. Update detection parameters with new values ==
        self._set_model_detection_parameters(
            updated_value   = updated_blinks_mean,
            parameters_type = "hyper_parameters",
            parameter       = "blinks_mean"
            )
        self._set_model_detection_parameters(
            updated_value   = updated_blinks_sd,
            parameters_type = "hyper_parameters",
            parameter       = "blinks_sd"
            )


    def _predict_s(
            self,
            blink_state: bool,
            s_ear_previous: float,
            y_ear_current: float,
        ) -> float:
        """
        Predict the EAR for smoothed Palpebral Fissure Height (s), given:
            - current blink state (blink event detected);
            - previous EAR for s;
            - current EAR for y.

        Args:
            blink_state (bool):
                Indicates whether the a blink event was detected (True) or not (False).
            s_ear_previous (float):
                The previous EAR for s value.
            y_ear_current (float):
                The current EAR for y.

        Returns:
            float:
                The predicted EAR for s value for the current frame.
        """
        alpha = self._get_model_detection_parameters(
            parameters_type = "static_parameters",
            parameter       = "alpha"
            )

        predicted_s = (alpha*s_ear_previous + y_ear_current*(1-int(blink_state)))\
                         /((1-int(blink_state))+alpha)
        
        return predicted_s


    def _get_predicted_s(
            self, 
            blink_state: bool,
        ) -> tuple[float, float]:
        """
        Compute the predicted s values for both eyes.
        This method uses `_predict_s` to calculate the s for the left and right eyes based on the current blink state.

        Args:
            blink_state (bool):
                Indicates whether the eyes are currently in a blink state.

        Returns:
            tuple[float, float]:
                - The predicted EAR for s value for the right eye.
                - The predicted EAR for s value for the left eye.
        """
        # == 1. Get input values to compute s ==
        s_ear_right_previous = self.signals.s_ear_right_previous
        s_ear_left_previous = self.signals.s_ear_left_previous
        y_ear_right_current = self.signals.y_ear_right_current
        y_ear_left_current = self.signals.y_ear_left_current

        # == 2. Compute s ==
        s_ear_right_value = self._predict_s(
            blink_state       = blink_state, 
            s_ear_previous = s_ear_right_previous, 
            y_ear_current   = y_ear_right_current
            )
        s_ear_left_values = self._predict_s(
            blink_state       = blink_state, 
            s_ear_previous = s_ear_left_previous, 
            y_ear_current   = y_ear_left_current
            )

        return s_ear_right_value, s_ear_left_values


    # === Blink Analysis Methods ===
    def _perform_blink_analysis(
            self,
            curr_timestamp: float,
            frame_counter: int
            ) -> None:
        """
        Detect and process blink events given a video frame:
            1. Computes the current blink duration.
            2. Determines whether a blink has occurred.
            3. Predicts s values for both eyes based on the blink state.
            4. Updates blink-related features and hyperparameters.
            5. Updates blink signals and stores blink curves when appropriate.

        Args:
            curr_timestamp (float):
                The current timestamp of the video frame (in seconds).
            frame_counter (int):
                The index of the current video frame.
        """

        # == 1. Get current duration (elapsed time since last blink event) ==
        current_duration = self.features.get_blink_duration(
            blink_prediction_times = self.signals.blinks_prediction_times, 
            curr_timestamp         = curr_timestamp
            )

        # == 2. Perform blink analysis: Check if it has occured a blink ==
        blink_event_flag = self._analyse_blink_event(
            current_duration = current_duration
            )

        # == 3. Predict s according to blink_state ==
        s_ear_right, s_ear_left = self._get_predicted_s(
            blink_state = blink_event_flag
            )
        self.signals.set_s_ear_signal(
            s_ear_right = s_ear_right,
            s_ear_left  = s_ear_left
            )

        # == 4. Update blink features and hyperparameters ==
        if blink_event_flag: #new blink detected
            # Update blink features
            self.features.update_features_online(
                blinks_duration = current_duration
                )
            
            # Update hyperparameters
            if self.features.get_features("blink_nr", "total") > 1: #skip first blink, not the right duration
                self._update_detection_parameters(
                    blinks_duration = current_duration
                    )

            logger_process.info(f"Blink #{self.features.get_features('blink_nr', 'total')} detected at {curr_timestamp:.2f} seconds - Frame: {frame_counter}")

            # Update blink signals
            self.signals.update_signal(
                signal_name  = "blinks_prediction_frames",
                signal_value = frame_counter
                )
            self.signals.update_signal(
                signal_name  = "blinks_prediction_times",
                signal_value = curr_timestamp
                )
            
            if self.signals.blink_curves.blink_state: #end blink active blink curve
                self.signals.blink_curves.store_blink_curve(
                    raw_s_ear_right = np.array(self.signals.s_ear_right),
                    raw_s_ear_left  = np.array(self.signals.s_ear_left),
                    time_deque         = np.array(self.signals.time_deque)
                    )

            self.signals.blink_curves.blink_state = True
        
        # == 5. Check if new blink curve to store ==
        if self.signals.blink_curves.blink_state:
            self.signals.blink_curves.check_blink_curve_update(
                raw_s_ear_right = np.array(self.signals.s_ear_right),
                raw_s_ear_left  = np.array(self.signals.s_ear_left),
                time_deque         = np.array(self.signals.time_deque),
                current_duration   = current_duration
                )


    def _analyse_blink_event(
            self,
            current_duration: float
            ) -> bool:
        """
        Compute whether a blink event has occurred using probability differences.
        This method determines if the eye(s) are currently in a blink state based on:
            - Observable variables:
                - current duration,
                - s previous values,
                - y current values.
            - Model hyperparameters:
                - mean of blink durations,
                - standard deviation of blink durations.
            - Model static parameters:
                - alpha (global model parameter),
                - beta  (global model parameter),
                - binocular decision type,
                - time buffer.
        The decision is made by:
            - Computing a log-probability difference for each eye.
            - Combining right and left eye results according to the binocular decision type.

        Args:
            current_duration (float):
                Time passed since the last blink (seconds).

        Returns:
            bool:
                True if a new blink is detected. False otherwise.
        """

        # Observale Variables
        # Get previous s
        s_ear_right_previous = self.signals.s_ear_right_previous
        s_ear_left_previous  = self.signals.s_ear_left_previous

        # Get current y
        y_ear_right_current   = self.signals.y_ear_right_current
        y_ear_left_current    = self.signals.y_ear_left_current

        # Model hyperparameters
        blinks_mean = self._get_model_detection_parameters(
            parameters_type = "hyper_parameters",
            parameter       = "blinks_mean"
            )
        blinks_sd   = self._get_model_detection_parameters(
            parameters_type = "hyper_parameters",
            parameter       = "blinks_sd"
            )

        # Model static parameters
        alpha = self._get_model_detection_parameters(
            parameters_type = "static_parameters",
            parameter       = "alpha"
            )
        beta = self._get_model_detection_parameters(
            parameters_type = "static_parameters",
            parameter       = "beta"
            )
        binocular_type = self._get_model_detection_parameters(
            parameters_type = "static_parameters",
            parameter       = "binocular_type"
            )
        time_buffer = self._get_model_detection_parameters(
            parameters_type = "static_parameters",
            parameter       = "time_buffer"
            )

        # === BLINK COMPUTATIONS AUXILIARY FUNCTIONS ===
        def _get_probability_diff(
                current_duration: float,
                s_ear_previous: float,
                y_ear_current: float
                ) -> float:
            """
            Compute the log-probability difference of an eye being in a blink state versus not.
            This function calculates the log-probability difference based on:
                - The current blink duration (`current_duration`)
                - Previous s value (`s_ear_previous`)
                - Current y measurement (`y_ear_current`)

            Args:
                current_duration (float):
                    Time passed since the last blink (seconds).
                s_ear_previous (float):
                    The previous s value for the eye.
                y_ear_current (float):
                    The current y value for the eye.

            Returns:
                float:
                    The log-probability difference. A positive value indicates a higher likelihood of being in a blink state.
            """ 

            f_log = (beta*(s_ear_previous**2 - 2*s_ear_previous*y_ear_current - y_ear_current**2/alpha))/((1+alpha))

            cdf = norm.cdf(blinks_mean, loc=current_duration, scale=blinks_sd)

            if (1-cdf)/cdf != 0:
                g_log = np.log(cdf/(1-cdf))
            else:
                g_log = -10**7

            delta_log = f_log - g_log

            return delta_log
        
        def _get_binocular_decision(
                binocular_type: str,
                right_prob_diff: float,
                left_prob_diff: float
                ) -> bool:
            """
            Determine the overall blink state based on both eyes and the binocular decision type.
            This function combines the probability differences of the right and left eyes
            according to the specified binocular decision strategy:
                - 'inner': consider a blink only if both eyes detect a blink.
                - 'full': consider a blink if at least one eye detects a blink.
                - 'decisor': consider a blink if the sum of probability differences is positive.

            Args:
                binocular_type (str):
                    The type of binocular decision strategy ('inner', 'full', 'decisor').
                right_prob_diff (float):
                    The log-probability difference for the right eye.
                left_prob_diff (float):
                    The log-probability difference for the left eye.

            Returns:
                bool:
                    True if a blink is detected according to the specified binocular strategy. False otherwise.
            """
            if binocular_type == 'inner':
                #just consider blink if both eyes detect
                right_eye_blink_state = right_prob_diff > 0
                left_eye_blink_state = left_prob_diff > 0

                return right_eye_blink_state and left_eye_blink_state

            elif binocular_type == 'full':
                #consider blink if one of the eyes detects
                right_eye_blink_state = right_prob_diff > 0
                left_eye_blink_state = left_prob_diff > 0

                return right_eye_blink_state or left_eye_blink_state

            elif binocular_type == 'decisor':
                #consider blink according to both probabilities
                sum_prob_diff = right_prob_diff + left_prob_diff
                return sum_prob_diff > 0
                     
        # === END OF BLINK COMPUTATIONS AUXILIARY FUNCTIONS ===
        
        # == Step 1: Compute Probability Difference ==
        right_prob_diff = _get_probability_diff(
            current_duration  = current_duration,
            s_ear_previous = s_ear_right_previous,
            y_ear_current   = y_ear_right_current
            )
        left_prob_diff  = _get_probability_diff(
            current_duration  = current_duration,
            s_ear_previous = s_ear_left_previous,
            y_ear_current   = y_ear_left_current
            )
        
        # == Step 2: Get Current Blink State ==
        eye_blink_state = _get_binocular_decision(
            binocular_type  = binocular_type,
            right_prob_diff = right_prob_diff, 
            left_prob_diff  = left_prob_diff
            )

        # == Step 3: Evaluate Detection ==
        previous_blink_state = self._get_blink_state()
        
        if not previous_blink_state and eye_blink_state and current_duration > time_buffer:
            self._set_blink_state(
                blink_state = eye_blink_state
                )
            return True
        else:
            self._set_blink_state(
                blink_state = eye_blink_state
                )
            return False


    # === Performance Analysis Methods ===
    def get_performance(
            self,
            blink_groundtruth_path: str,
            frame_tolerance: int = 5
        ) -> dict:
        """
        Calculates blink detection performance metrics.
        This method compares predicted blink frames against ground truth data and computes true positives, recall, and precision.
        A detection isconsidered correct if it falls within `frame_tolerance` frames of the ground truth.

        Args:
            blink_groundtruth_path (str):
                Path to a text file containing ground truth blink frame indices.
            frame_tolerance (int, optional):
                Acceptable frame difference to consider a detection correct. Defaults to 5.

        Returns:
            dict:
                A dictionary with the following structure:
                {
                    "performance": {
                        "true_positives": int or "No data",
                        "detected_blinks": int or "No data",
                        "real_blinks": int or "No data",
                        "recall": float or "No data",
                        "precision": float or "No data"
                    }
                }
                If an exception occurs (e.g., file not found), all metrics will return "No data".
        """
        
        try:
            # == Step 1: Extract groundtruth ==
            blinks_groundtruth = np.loadtxt(blink_groundtruth_path, dtype=float)
            predictions = np.copy(self.signals.blinks_prediction_frames)
            if self.print_results:
                logger_process.info(f"Blink Predictions: {predictions}")
            groundtruth = np.atleast_1d(blinks_groundtruth)

            # == Step 2: Get total values for predicted and real blinks ==
            detected_count = len(predictions)
            real_count = len(groundtruth)
            true_positives = 0

            for true_frame in groundtruth:
                # == Step 3: Evaluate if a detected blink corresponds to a true positive ==
                within_tolerance = np.abs(predictions - true_frame) <= frame_tolerance
                matches = np.where(within_tolerance)[0]
                
                if matches.size > 0:
                    predictions[matches[0]] = -100  # Mark as used
                    true_positives += 1
            
            # == Step 4: Compute recall and precision ==
            recall    = true_positives / real_count if real_count else 0.0
            precision = true_positives / detected_count if detected_count else 0.0

            return {
                "performance": {
                    "true_positives": true_positives,
                    "detected_blinks": detected_count,
                    "real_blinks": real_count,
                    "recall": round_feature(recall,2),
                    "precision": round_feature(precision,2)
                }
            }
        except Exception as e:
            logger_process.error(f"Error in getting performance: {e}")
            return {
                "performance": {
                    "true_positives": "No data",
                    "detected_blinks": "No data",
                    "real_blinks": "No data",
                    "recall": "No data",
                    "precision": "No data"
                }
            } 
  

    # === Get Plots ===
    def get_predictions_variables_for_plots(
            self,
            subject_data: Dict[str, Any],
            frame_tolerance: int
            ) -> Dict[str, Union[int, float, np.ndarray, list]]:
        
        """
        Prepare blink-related prediction variables for plotting.
        This method extracts and computes relevant signals and performance metrics for visualization.

        Args:
            subject_data (Dict[str, Any]):
                Dictionary containing subject-specific data. Expected to include a key `'groundtruth_files'` with optional blink ground truth file path.
            frame_tolerance (int):
                Maximum allowed frame difference to consider a blink detection correct.

        Returns:
            Dict[str, Union[int, float, np.ndarray, list]]:
                A dictionary containing the following keys:
                - 'signal_size': int, number of samples in the signal.
                - 'blinks_groundtruth': np.ndarray, blink frames from ground truth (if available).
                - 'true_positives', 'detected_blinks', 'real_blinks', 'recall', 'precision': metrics.
                - 'right_y_ear_signal', 'left_y_ear_signal': observed EAR signals.
                - 'time_vector': np.ndarray of time points corresponding to frames.
                - 'blinks_predictor_times', 'blinks_predictor_frames': predicted blink times/frames.
                - 'blinks_predictor_signal': binary signal vector for predicted blinks.
                - 'blinks_marks_vector_right', 'blinks_marks_vector_left': EAR values at predicted blinks.
                - 's_ear_right_signal', 's_ear_left_signal': smoothed y (s) signals.
                - 'predicted_y_ear_right_signal', 'predicted_y_ear_left_signal': predicted y signals.
        """

        # Validate if there is content for the plots
        if len(self.signals.frames_deque) == 0:
            return {}
        
        prediction_variables_for_plots = {}
        signal_size = len(self.signals.y_ear_left)
        prediction_variables_for_plots['signal_size'] = signal_size 
        
        # Blinks GroundTruth
        blink_groundtruth_path = subject_data.get('groundtruth_files',{}).get('blink',None)
                
        if blink_groundtruth_path != None:
            blinks_groundtruth = np.loadtxt(blink_groundtruth_path, dtype=float)
            # Correct frames to mark for current signal window
            blinks_groundtruth_frames = blinks_groundtruth[
                (blinks_groundtruth >= self.signals.frames_deque[0]) & 
                (blinks_groundtruth <= self.signals.frames_deque[-1])
                ]
            prediction_variables_for_plots['blinks_groundtruth'] = blinks_groundtruth_frames
            performance_output = self.get_performance(
                blink_groundtruth_path = blink_groundtruth_path, 
                frame_tolerance        = frame_tolerance
                )['performance']

            prediction_variables_for_plots.update({
                'true_positives': performance_output['true_positives'],
                'detected_blinks': performance_output['detected_blinks'],
                'real_blinks': performance_output['real_blinks'],
                'recall': performance_output['recall'],
                'precision': performance_output['precision']
            })
       
        # Observed EAR
        prediction_variables_for_plots.update({
        'right_y_ear_signal': self.signals.y_ear_right,
        'left_y_ear_signal': self.signals.y_ear_left,
        'time_vector': self.signals.time_deque
        })      
        
        # Predicted Signals
        # Blinks
        blinks_prediction_times = np.array(self.signals.blinks_prediction_times)
        # Correct times to mark for current signal window
        prediction_variables_for_plots['blinks_predictor_times'] = blinks_prediction_times[
            (blinks_prediction_times >= self.signals.time_deque[0]) & 
            (blinks_prediction_times <= self.signals.time_deque[-1])
        ]

        blinks_prediction_frames = np.array(self.signals.blinks_prediction_frames)
        # Correct frames to mark for current signal window
        blinks_prediction_frames_converted = blinks_prediction_frames[
            (blinks_prediction_frames >= self.signals.frames_deque[0]) & 
            (blinks_prediction_frames <= self.signals.frames_deque[-1])
        ]
        prediction_variables_for_plots['blinks_predictor_frames'] = blinks_prediction_frames_converted
        prediction_variables_for_plots['blinks_predictor_signal'] = [
            1 if i in blinks_prediction_frames_converted else 0 
            for i in self.signals.frames_deque
        ]

        prediction_variables_for_plots['blinks_marks_vector_right'] = [
            val for m, val in zip(prediction_variables_for_plots['blinks_predictor_signal'], prediction_variables_for_plots['right_y_ear_signal']) if m == 1
        ]
        prediction_variables_for_plots['blinks_marks_vector_left']  = [
            val for m, val in zip(prediction_variables_for_plots['blinks_predictor_signal'], prediction_variables_for_plots['left_y_ear_signal']) if m == 1
        ]
       
        # s
        prediction_variables_for_plots.update({
            's_ear_right_signal': self.signals.s_ear_right,
            's_ear_left_signal': self.signals.s_ear_left,
            'predicted_y_ear_right_signal': np.array(self.signals.s_ear_right) * (1 - np.array(prediction_variables_for_plots['blinks_predictor_signal'])),
            'predicted_y_ear_left_signal': np.array(self.signals.s_ear_left) * (1 - np.array(prediction_variables_for_plots['blinks_predictor_signal']))
        })

        return prediction_variables_for_plots


    def get_blinks_prediction_plot(
            self, 
            subject_data: Dict[str, Any],
            prediction_variables: Dict[str, Any],  
            show,
            save_plots: bool = True
        ) -> None:
        """
        Generate a plot visualizing blink predictions against observed signals and optional ground truth data.
        The plot includes:
            - Observed y signals for left and right eyes
            - Predicted blinks markers
            - Ground truth blinks (if available)
            - Performance metrics (precision, recall)
            - Hyperparameters used in the blink prediction model

        Args:
            subject_data (Dict[str, Any]):
                Dictionary containing subject metadata. Expected to include 'subject_id'.
            prediction_variables (Dict[str, Any]):
                Dictionary returned by `get_predictions_variables_for_plots` containing signals, predicted blinks, ground truth, and performance metrics.
            save_plots (bool, optional):
                Flag to enable or disable saving plots to disk. Defaults to True.
            show (bool, optional):
                Flag to enable or disable displaying the plots interactively. Defaults to False.
        """

        with plt.style.context('ggplot'):
            if show:
                plt.ion()
                fig1, ax = plt.subplots(dpi=100, figsize=(10, 6), tight_layout=True)
                fig1.canvas.manager.set_window_title('Prediction of Blinks')
            else:
                # no pyplot -> no GUI window
                fig1 = Figure(dpi=100, figsize=(10, 6), tight_layout=True)
                ax  = fig1.add_subplot(111)

            # Right Eye
            ax.plot(
                prediction_variables['time_vector'],
                prediction_variables['right_y_ear_signal'],
                label="Observed AreaColourEAR - Right y",
                color="#66425B",
                linewidth=1
                )
            ax.plot(
                prediction_variables['blinks_predictor_times'],
                prediction_variables['blinks_marks_vector_right'],
                label="Blinks Predictor - Right",
                mfc="#66425B",
                mec = "#B67547",
                linestyle="",
                marker="o",
                zorder = 10
                )
                 
            # Left Eye
            ax.plot(
                prediction_variables['time_vector'],
                prediction_variables['left_y_ear_signal'],
                label="Observed AreaColourEAR - Left y",
                color="#1F5E9D",
                linewidth=1
                )           
            ax.plot(
                prediction_variables['blinks_predictor_times'],
                prediction_variables['blinks_marks_vector_left'],
                label="Blinks Predictor - Left",
                mfc="#1F5E9D",
                mec = "#B67547",
                linestyle="",
                marker="o",
                zorder = 10
                )

            # Groundtruth
            blinks_groundtruth_frames = prediction_variables.get("blinks_groundtruth",None)

            if blinks_groundtruth_frames is not None:
               groundtruth_signal = [
                   1 if i in blinks_groundtruth_frames else 0
                   for i in self.signals.frames_deque
                ]
               ax.plot(
                   prediction_variables['time_vector'],
                   groundtruth_signal,
                   label="Blinks GroundTruth",
                   color="black",
                   linewidth=0.5,
                   linestyle="-")
               
               plot_subtitle = (
                f"Precision = {prediction_variables['precision']} "
                f"({prediction_variables['true_positives']}/{prediction_variables['detected_blinks']}) | "
                f"Recall = {prediction_variables['recall']} "
                f"({prediction_variables['true_positives']}/{prediction_variables['real_blinks']})"
                )
               
               ax.text(
                   1,1,plot_subtitle,
                   fontsize=10, color='gray',
                   ha='right', va='bottom', transform=ax.transAxes
                   )


            # Set Title
            binocular_type = self._get_model_detection_parameters(
                parameters_type = "static_parameters",
                parameter       = "binocular_type"
                )
            ax.set_title(
                f"Prediction of Blinks ({binocular_type}) \n Subject {subject_data.get('subject_id')}",
                fontsize=16, fontweight="light", ha='center', pad = 32
                )

            # Hyperparameters annotation
            ax.text(
                0, 1,
                f"μ = {self._get_model_detection_parameters('static_parameters', 'initial_blinks_mean')} s, "
                f"σ = {self._get_model_detection_parameters('static_parameters', 'initial_blinks_sd')}, "
                f"prediction window = {self._get_model_detection_parameters('static_parameters', 'sliding_window')} blinks\n"
                f"α = {self._get_model_detection_parameters('static_parameters', 'alpha')}, "
                f"β = {self._get_model_detection_parameters('static_parameters', 'beta')}, "
                f"s initiation = {self._get_model_detection_parameters('static_parameters', 'initial_s')}",
                fontsize=10, color='gray', ha='left', va='bottom', transform=ax.transAxes
            )
            
            # Labels
            ax.set_xlabel("Time (s)", fontsize=12)
            ax.set_ylabel("y", fontsize=12)

            # Axis limits
            ax.set_ylim(
                0,
                float(max(
                    np.max(prediction_variables['right_y_ear_signal']),
                    np.max(prediction_variables['left_y_ear_signal'])
                    ))*1.2
                    )
            ax.set_xlim(
                prediction_variables['time_vector'][0],
                prediction_variables['time_vector'][-1]
                )

            # Add a legend
            legend = ax.legend(loc="upper right", fontsize=10, frameon=True, shadow=True, facecolor='white')
            legend.set_draggable(True)
            # Remove grid lines
            # ax.grid(False)
            ax.grid(which='both', linestyle='--', color = "gray", linewidth=0.5)

            # Set background to white
            ax.set_facecolor("white")

            # Annotate blink times
            for (xi, yi) in zip(
                prediction_variables['blinks_predictor_times'],
                prediction_variables['blinks_marks_vector_right']
                ):
                 ax.annotate(
                     f'{round(xi,2)}s', (xi, yi),
                     textcoords="offset points",
                     xytext=(-15, -15),
                     ha='center',
                     fontsize=8
                     )
            
            if show:
                plt.draw()

            # Save figure
            if save_plots:
                timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                subject_id = subject_data.get('subject_id', 'unknown')
                sink_path = f"{BASE_DIR}/data/processed/images/BlinksPrediction_{subject_id}_{timestamp}.png"
                fig1.savefig(sink_path, dpi=100)

                logger_process.debug(f"Saved plot 'BlinksPrediction' in {sink_path}")


    def get_all_predictions_plot(
            self,
            subject_data: Dict[str, Any],
            prediction_variables: Dict[str, Any],
            show: bool,
            save_plots: bool = True
            ) -> None:
        
        """
        Generate a comprehensive figure with three subplots:
            1. Observed and predicted y signals for both eyes.
            2. Smoothed y (s) predicted signals for both eyes.
            3. Predicted blink events compared to ground truth (if available).

        Args:
            subject_data (Dict[str, Any]):
                Dictionary containing subject metadata. Expected to include 'subject_id'.
            prediction_variables (Dict[str, Any]):
                Dictionary returned by `get_predictions_variables_for_plots`, containing
                observed signals, predicted signals, blink predictions, and optionally
                ground truth blink frames.
            save_plots (bool, optional):
                If True, the figure will be saved to disk. Defaults to True.
            show (bool, optional):
                If True, the figure will be displayed interactively. Defaults to False.
        """
        with plt.style.context('ggplot'):
            # Create figure and axes
            if show:
                fig1, ax1 = plt.subplots(3,1, dpi=100, figsize=(10, 6), tight_layout=True)
                fig1.canvas.manager.set_window_title('Prediction of Blinks - All Plots')
            else:
                # no pyplot -> no GUI window
                fig1  = Figure(dpi=100, figsize=(10, 6), tight_layout=True)
                ax1_1 = fig1.add_subplot(3,1,1)
                ax1_2 = fig1.add_subplot(3, 1, 2)  # 2nd row
                ax1_3 = fig1.add_subplot(3, 1, 3)  # 3rd row
                ax1   = [ax1_1, ax1_2, ax1_3]
            

            # --- y subplot ---
            ax1[0].plot(
                prediction_variables['time_vector'],
                prediction_variables['right_y_ear_signal'],
                label="Observed AreaColourEAR - Right y",
                color="#66425B",
                linewidth=1,
                linestyle="dotted"
            )
            ax1[0].plot(
                prediction_variables['time_vector'],
                prediction_variables['predicted_y_ear_right_signal'],
                label="Predicted Signal - Right y",
                color="#66425B",
                linewidth=1
            )
            ax1[0].plot(
                prediction_variables['time_vector'],
                prediction_variables['left_y_ear_signal'],
                label="Observed AreaColourEAR - Left y",
                color="#1F5E9D",
                linewidth=1,
                linestyle="dotted"
            )
            ax1[0].plot(
                prediction_variables['time_vector'],
                prediction_variables['predicted_y_ear_left_signal'],
                label="Predicted Signal - Left y",
                color="#1F5E9D",
                linewidth=1
            )

            # Set Title
            binocular_type = self._get_model_detection_parameters(
                parameters_type = "static_parameters",
                parameter       = "binocular_type")
            ax1[0].set_title(
                f"Prediction of Blinks ({binocular_type}) \n Subject {subject_data.get('subject_id')}",
                fontsize=14, fontweight="light", pad=15
            )
            ax1[0].set_xlabel("Time (s)", fontsize=10)
            ax1[0].set_ylabel("y", fontsize=10)
            legend0 = ax1[0].legend(loc="lower left", fontsize=8, frameon=True, shadow=True, facecolor='white')
            legend0.set_draggable(True)

            # Performance metrics for ground truth
            blinks_groundtruth_frames = prediction_variables.get("blinks_groundtruth",None)
            if blinks_groundtruth_frames is not None:
                plot_subtitle = (
                    f"Precision = {prediction_variables['precision']} "
                    f"({prediction_variables['true_positives']}/{prediction_variables['detected_blinks']}) | "
                    f"Recall = {prediction_variables['recall']} "
                    f"({prediction_variables['true_positives']}/{prediction_variables['real_blinks']})"
                )
                ax1[0].text(
                    1, 1, plot_subtitle,
                    fontsize=10, color='gray', ha='right', va='bottom', transform=ax1[0].transAxes
                )

            # --- s subplot ---
            ax1[1].plot(
                prediction_variables['time_vector'],
                prediction_variables['s_ear_right_signal'],
                label="Predicted Signal - Right s",
                color="#66425B", linewidth=1
            )
            ax1[1].plot(
                prediction_variables['time_vector'],
                prediction_variables['s_ear_left_signal'],
                label="Predicted Signal - Left s",
                color="#1F5E9D", linewidth=1
            )
            ax1[1].set_title("Prediction of s", fontsize=14, fontweight="light", pad=15)
            ax1[1].set_xlabel("Time (s)", fontsize=10)
            ax1[1].set_ylabel("s", fontsize=10)
            legend1 = ax1[1].legend(loc="lower left", fontsize=8, frameon=True, shadow=False, facecolor='white')
            legend1.set_draggable(True)

            # --- Blink predictions subplot ---
            ax1[2].plot(
                prediction_variables['time_vector'],
                prediction_variables['blinks_predictor_signal'],
                label="Predicted Signal - Blinks",
                color="#B67547", linewidth=1
            )
            ax1[2].set_title("Prediction of Blinks", fontsize=14, fontweight="light", pad=15)

            # Groundtruth
            blinks_groundtruth_frames = prediction_variables.get("blinks_groundtruth",None)

            if blinks_groundtruth_frames is not None:
                groundtruth_signal = [
                    True if i in blinks_groundtruth_frames else False
                    for i in self.signals.frames_deque
                ]
                ax1[2].plot(
                    np.array(prediction_variables['time_vector'])[groundtruth_signal],
                    np.ones(len(blinks_groundtruth_frames)),
                    color="black",
                    linestyle="",
                    marker="x",
                    zorder=10,
                    label="GroundTruth - Blinks"
                )

            ax1[2].set_xlabel("Time (s)", fontsize=10)
            ax1[2].set_ylabel("Blinks", fontsize=10)
            legend2 = ax1[2].legend(loc="lower left", fontsize=8, frameon=True, shadow=True, facecolor='white')
            legend2.set_draggable(True)

            # Remove grid lines
            ax1[0].grid(which='both', linestyle='--', color = "gray", linewidth=0.5)
            ax1[1].grid(which='both', linestyle='--', color = "gray", linewidth=0.5)
            ax1[2].grid(which='both', linestyle='--', color = "gray", linewidth=0.5)

            # Set background to white
            ax1[0].set_facecolor("white")
            ax1[1].set_facecolor("white")
            ax1[2].set_facecolor("white")




            if show:
                plt.draw()

            # Save figure
            if save_plots:
                timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                subject_id = subject_data.get('subject_id', 'unknown')
                sink_path = f"{BASE_DIR}/data/processed/images/AllPlotsBlinksPrediction_{subject_id}_{timestamp}.png"
                fig1.savefig(sink_path, dpi=100)

                logger_process.debug(f"Saved plot 'AllPlotsBlinksPrediction' in {sink_path}")
    

    def get_plots(
            self,
            signal_duration: float,
            subject_data: Dict[str, Any],
            y_ear_plot: bool = True,
            predictions_plot: bool = True,
            all_predictions_plot: bool = True,
            blink_curves_plot: bool = True,
            frame_tolerance: int = 5
            ) -> None:
        """
        Generate various plots related to blink detection for a given subject.
        The method can generate:
            - y plots
            - Predicted blinks vs observed signals
            - Comprehensive plots including s, y, and blink predictions
            - Blink curves plots

        Args:
            signal_duration (float):
                Duration of the signal (seconds).
            subject_data (Dict[str, Any]):
                Dictionary containing subject metadata and ground truth information.
                Expected keys include 'subject_id' and optionally 'groundtruth_files'.
            y_ear_plot (bool, optional):
                Flag to enable or disable generating y signal plot for the specified ear. Defaults to False.
            predictions_plot (bool, optional):
                Flag to enable or disable generating blink predictions plot. Defaults to True.
            all_predictions_plot (bool, optional):
                Flag to enable or disable generating comprehensive plots including y, s, and predicted blinks. Defaults to True.
            blink_curves_plot (bool, optional):
                Flag to enable or disable generating plots of blink curves. Defaults to True.
            frame_tolerance (int, optional):
                Frame tolerance for evaluating prediction performance. Defaults to 5.
        """
        
        subject_id = subject_data.get('subject_id')

        # Extract variables needed for plotting predicted signals
        prediction_variables = self.get_predictions_variables_for_plots(
            subject_data    = subject_data,
            frame_tolerance = frame_tolerance)

        # Observed EAR for y plot
        if y_ear_plot:
            ear_type = self._get_model_ear_parameters(
                parameter = "ear_type"
                )
            self.signals.get_y_ear_plot(
                ear_type = ear_type,
                signal_duration = signal_duration,
                subject_id = subject_id,
                save_plots = True
                )
        
        # Predicted blinks plot
        if predictions_plot and prediction_variables != {}:
            self.get_blinks_prediction_plot(
                subject_data         = subject_data, 
                prediction_variables = prediction_variables,
                show                 = True,
                save_plots           = True
                )
        
        # Comprehensive all-predictions plot
        if all_predictions_plot and prediction_variables != {}:
            self.get_all_predictions_plot(
                subject_data         = subject_data,
                prediction_variables = prediction_variables,
                show                 = True,
                save_plots           = True
                )
        
        # Blink curves plot from blink window
        if blink_curves_plot:
            self.blink_window.save_plot(
                subject_data = subject_data
                )


    def close_queues(
            self
            ) -> None:
        """
        Gracefully close all processing queues related to blink curves.
        This method ensures that all parallel threads processing blink curves complete their work before shutting down. It handles both:
            - Blink curve processing queue in `self.signals.blink_curves`
            - Main `self.blink_curves_queue` used for feature extraction.
        """
        # Close Signals
        logger_process.debug(f"There are still {self.signals.blink_curves.blink_curves_processing_queue.qsize()} blink curves to process.")
        self.signals.blink_curves.close_queues()
        while self.signals.blink_curves.blink_curves_processing_queue.qsize() > 0:
            logger_process.debug(f"Waiting for parallel threads to close. There are still {self.signals.blink_curves.blink_curves_processing_queue.qsize()} blink curves to process.")
            time.sleep(5)
    
        # Wait until all arrays are processed
        logger_process.debug(f"There are still {self.blink_curves_queue.qsize()} blink curves to extract features.")
        self.stop_event.set()
        while self.blink_curves_queue.qsize() > 0:
            logger_process.debug(f"Waiting for parallel threads to close. Still {self.blink_curves_queue.qsize()} in queue.")
            time.sleep(5)


    def close(
            self
            ) -> None:
        """
        Gracefully close the blink window and process any remaining updates.
        This method ensures that any pending updates in the blink window's features queue are fetched before closing the window.
        It prevents data loss or incomplete processing.

        """
        if self.blink_window:
            # Process remaining updates in the queue
            if self.blink_window.features_queue.qsize() > 0:
                self.blink_window.fetch_updates()
            
            # Close the blink window
            self.blink_window.close_window()
        

    # === Main Detection Method ===
    def do_blink_analysis(
            self,
            frame: np.ndarray,
            landmarks: Any,
            video: Any,
            ft_displayer: Any,
            show: bool = False,
            draw: bool = False

        ) -> None:
        """
        Perform blinking analysis on the given video frame using the provided facial landmarks.
        This method performs the following actions:
            1. Updates time and frame vectors in the signal handler;
            2. Extracts eye landmarks and calculates the Eye Aspect Ratio (EAR) for both eyes;
            3. Detects blinks based on the extracted signal;
            4. Updates blink features;
            5. Updates the feature display/UI with the latest blink statistics.

        Args:
            frame (np.ndarray):
                The input video frame.
            landmarks (Any):
                Dlib facial landmark predictor result containing facial keypoints.
            video (Any):
                Video handler object containing frame counter, timestamps, and fps.
            ft_displayer (Any):
                Feature display object to update UI elements with blink statistics.
            show (bool, optional):
                Flag to enable or disable displaying the frame. Defaults to True.
            draw (bool, optional):
                Flag to enable or disable drawing landmarks on the frame. Defaults to True.
        """

        frame_counter  = video.frame_counter
        curr_timestamp = video.timestamps[-1]
        self.curr_fps  = video.fps

        # Update Time Vector
        self.signals.update_signal(
            signal_name  = "time_deque",
            signal_value = curr_timestamp
            )
        self.signals.update_signal(
            signal_name  = "frames_deque",
            signal_value = frame_counter
            )

        # Get EAR - y
        ear_type = self._get_model_ear_parameters(
            parameter = "ear_type"
            )
        self.signals.set_y_ear_signal(
            frame     = frame,
            landmarks = landmarks,
            ear_type  = ear_type,
            show      = show, 
            draw      = draw
            )

        # Perform Blink Analysis
        self._perform_blink_analysis(
            curr_timestamp = curr_timestamp,
            frame_counter  = frame_counter
            )
            
        # Update Features
        ft_displayer.update_blink_labels(
            self.features.get_features(
                feature      = "blink_rate_per_minute",
                feature_stat = "mean")
            )


