"""
Filename: hrv.py
Authors: Diogo Ramalho, Pedro Constantino, João Prazeres, João Monteiro and André Pestana

Copyright (C) 2023 Diogo Ramalho

This software is the property of Diogo Ramalho. Use, distribution, and modification of this code are exclusively permitted 
to individuals affiliated with the Institute of Systems and Robotics. All other use, distribution, or modification is 
prohibited without written permission from the author.

Unauthorized use, distribution, or modification of this software is a violation of applicable laws.
"""

import cv2
import numpy as np
from collections import deque
from scipy import signal as sig
import math, bisect
from spectrum import arma2psd, arcovar
from hrvanalysis import get_time_domain_features, get_frequency_domain_features,remove_outliers, remove_ectopic_beats, interpolate_nan_values
import warnings
from astropy.utils.exceptions import AstropyDeprecationWarning
import os # [DIAG] — needed for waveform snapshot path
from config import BASE_DIR, logger_process   # [DIAG] — BASE_DIR only needed for snapshot output path

from acoustics import Welford_algorithm
from config import logger_process
warnings.simplefilter("ignore", category=AstropyDeprecationWarning)


class HRVSignals:
    """
    Class responsible for storing the signals used in the Heart Rate Variability (HRV) analysis.

    Attributes:
        avg_rgb (numpy.ndarray)                : Matrix containing the average RGB values.
        resampled_color_signal (numpy.ndarray) : Matrix containing the resampled color signal.
        H (numpy.ndarray)                      : Array containing the H values.
        iir_filtered_signal (numpy.ndarray)    : Array containing the Infinite Impulse Response (IIR) filtered signal.
        peaks_signal (numpy.ndarray)           : Array containing the peaks signal.
        peaks_times (numpy.ndarray)            : Array containing the times of the peaks.
    """
    def __init__(self, buffer_size:int):
        """
        Initialize the HRVSignals object.	
        
        Parameters:
            buffer_size (int) : The maximum number of frames in the buffer.
        """
    
        self.avg_rgb                = np.zeros((buffer_size, 3), dtype=np.float32)
        self.resampled_color_signal = np.zeros((buffer_size, 3), dtype=np.float32)
        self.H                      = np.zeros(buffer_size, dtype=np.float32)
        self.iir_filtered_signal    = np.zeros(buffer_size, dtype=np.float32)
        self.peaks_signal           = np.zeros((buffer_size,), dtype=np.float32)
        self.peaks_times            = np.zeros((buffer_size,), dtype=np.float32)

class HRVFeatures:
    """
    Class responsible for storing the Heart Rate Variability (HRV) features.
    """
# === Logger for convergence check in features ===
    def __init__(self, hrv,convergence_logger=None):
        """ Initialize the HRVFeatures object. 
        
        Parameters:
            hrv (HRV)        : The HRV object.
        """

        self.hrv = hrv

        # === Logger for convergence check in features ===
        self.convergence_logger = convergence_logger

        self.pr_long_term        = (0,0)
        self._pr_long_minmax     = (float('inf'), float('-inf'))
        self._last_len_long_term = 0
        self._long_term_count    = 0
        self.pr_instant          = (0,0)
        self._pr_minmax          = (float('inf'), float('-inf'))
        self._intervals_count    = 0

        self.hr             = (0,0)
        self._hr_minmax     = (float('inf'), float('-inf'))
        self.sdnn           = (0,0)
        self._sdnn_minmax   = (float('inf'), float('-inf'))
        self.rmssd          = (0,0)
        self._rmssd_minmax  = (float('inf'), float('-inf'))
        self.lf             = (0,0)
        self._lf_minmax     = (float('inf'), float('-inf'))
        self.hf             = (0,0)
        self._hf_minmax     = (float('inf'), float('-inf'))
        self._time_counter  = 0

        self.features_values = {"hr": 0, "sdnn": 0, "rmssd": 0, "lf": 0, "hf": 0, "pr_instant": 0, "pr_long_term": 0}

        # IIR filter for instant Pulse Rate
        self.alpha1              = 0.1
        self.alpha2              = 0.01
        self.last_frame_filtered = 2

        # Time window length for HRV features
        self.time_window_length    = 15
        self._last_rr_intervals_window = None

    def compute_hrv_features(self):
        """ Call the 15s HRV features computation method. """

        self.hrv.compute_15s_features()

# === Logger for convergence check in features (feature_name: str = None) ===
    def _update_feature_stats(self, current_values:tuple, current_minmax:tuple, new_value:float, buffer_count:int,feature_name: str = None) -> tuple:
        """
        Helper to update a feature's statistics (mean, M2) and min/max values.
        If raw_value is NaN, current statistics are returned unchanged.
            Parameters:
                current_values (tuple) : Current mean and M2 values.
                current_minmax (tuple) : Current min and max values.
                new_value (float)      : New value to update the statistics.
                buffer_count (int)     : Number of samples in the buffer.

            Returns:
                tuple(tuple,tuple): Updated mean and M2 values, and updated min and max values.
        """
        if isinstance(new_value, (np.ndarray, list, tuple)):
            try:
                # Tenta converter para float (se for array/lista de 1 elemento)
                new_value = float(np.asarray(new_value).flat[0])
            except:
                return current_values, current_minmax # Se falhar, ignora este frame

        # Check if the raw value is NaN
        if np.any(np.isnan(new_value)):
            # If NaN, return the current statistics
            return current_values, current_minmax
        
        # Welford's algorithm for mean and M2
        updated_values = Welford_algorithm(buffer_count, current_values[0],
                                           current_values[1], new_value)

        # Update min/max
        updated_minmax = (min(current_minmax[0], new_value), 
                          max(current_minmax[1], new_value))

        # === Converge check ====
        if self.convergence_logger is not None and feature_name is not None:
            self.convergence_logger.log(feature_name, buffer_count, updated_values[0], updated_values[1], raw_value=new_value)
        
        return updated_values, updated_minmax

    def update_pr_long_term(self, pp_intervals:deque, peak_num:int) -> list:
        """
        Method to update the running average of the long-term Pulse Rate (PR) 
        using Welford's algorithm. The long-term PR is calculated based on the
        mean of all current PP intervals.
        Note: The interval count is defined as the number of peaks minus the first one.

        Parameters:
            pp_intervals (deque) : Deque containing the PP intervals.
            buffer_size (int)    : Buffer size.
            peak_num (int)       : Current number of peaks detected.

        Returns:
            list: The current running mean of the long-term PR values.
        """

        def _calculate_pr_value(pp_intervals):   
            return round((1 / np.mean(pp_intervals)) * 60, 8)
    
        # Check if pp_intervals is empty or a new interval has not yet been added
        current_num_intervals = peak_num - 1
        if current_num_intervals <= 0 or current_num_intervals == self._last_len_long_term:
            return 

        # Convert deque to list for numpy mean calculation
        pp_list = list(pp_intervals)
        long_term_pr_value = _calculate_pr_value(pp_list)

        self._long_term_count += 1

        # Update the long-term and minmax values
        # === Modified for Convergence Check ===
        self.pr_long_term, self._pr_long_minmax = self._update_feature_stats(
            self.pr_long_term, self._pr_long_minmax, long_term_pr_value, self._long_term_count, feature_name="pr_long_term"
        )

        # Store the updated state
        self._last_len_long_term = current_num_intervals 
        
        # Update the feature value
        # self.features_values["pr_long_term"] = self.pr_long_term[0]


    def update_pr_instant(self, pp_intervals:list, peak_num:int) -> float:
        """
        Method to update the instant Pulse Rate (PR) values.


        Parameters:
            pp_intervals (list) : List containing the PP intervals.
            peak_num (int)      : The current number of peaks detected.

        Returns:
            float: The instant PR value.
        """

        def _calculate_pr_value(pp_interval):
            return round((1 / pp_interval) * 60, 2)
        
        # Check if there are new intervals to process
        num_total_intervals = peak_num - 1
        if num_total_intervals <= self._intervals_count:
            return 
        
        # Process only the new intervals
        num_new_to_process = num_total_intervals - self._intervals_count
        items_to_process = list(pp_intervals)[-num_new_to_process:]
        
        for idx, pp_value in enumerate(items_to_process):

            if isinstance(pp_value, (np.ndarray, list)):
                pp_value = float(pp_value[0])

            pr_value = _calculate_pr_value(pp_value)

            current_mean = self.pr_instant[0]
            if current_mean == 0:
                count = self._intervals_count + idx + 1
                # === Modified for Convergence Check ===
                self.pr_instant, self._pr_minmax = self._update_feature_stats(
                    self.pr_instant, self._pr_minmax, pr_value, count, feature_name="pr_instant"
                )
            elif abs(pr_value - current_mean) / current_mean > 0.2:
                logger_process.debug(f"Rejected outlier instant PR: {pr_value} vs mean {current_mean}")
                continue  # do not count as a sample
            else:
                count = self._intervals_count + idx + 1
                # === Modified for Convergence Check ===
                self.pr_instant, self._pr_minmax = self._update_feature_stats(
                    self.pr_instant, self._pr_minmax, pr_value, count, feature_name="pr_instant"
                )
        # Update instant PR value 
        self._intervals_count = num_total_intervals # Update count of processed intervals

        # Update the feature value
        # self.features_values["pr_instant"] = self.pr_instant[0]
    

    def update_pr_time_window(self, last_frame_POS, cap_fps, peaks_time, pp_intervals):
        """
        Method to update the Pulse Rate values within the time window.

        Parameters:
            last_frame_POS (int) : The last frame position.
            cap_fps (int)        : The capture FPS.
            peaks_time (list)    : List containing the peak times.
            pp_intervals (list)  : List containing the PP intervals.
        """

        # Compute the current time
        current_time = last_frame_POS / cap_fps 
        
        # Check if enough data has been collected for the window
        if current_time >= self.time_window_length:
            
            # Define the start of the time window
            time_window_start = current_time - self.time_window_length

            # Find the first peak that falls within the time window
            first_peak_window = bisect.bisect_left(peaks_time, time_window_start)

            # Select the RR intervals within the window and convert to milliseconds
            pp_list = list(pp_intervals)
            rr_intervals_window = [x * 1000 for x in pp_list[first_peak_window + 1 :]]

            # Check for unchanged window 
            if rr_intervals_window == self._last_rr_intervals_window:
                return
            
            # Update the last RR intervals window
            self._last_rr_intervals_window = rr_intervals_window

            #Additions to attempt to stabilize the results:
            cleaned = remove_outliers(rr_intervals=rr_intervals_window, low_rri=300, high_rri=2000, verbose=False)
            cleaned = interpolate_nan_values(rr_intervals=cleaned)
            cleaned = remove_ectopic_beats(rr_intervals=cleaned, method="malik", verbose=False)
            cleaned = interpolate_nan_values(rr_intervals=cleaned)

            if cleaned is None or len(cleaned) < 3 or all(v is None for v in cleaned):
                logger_process.debug("RR window unusable after artifact correction; skipping this update.")
                return


            # Compute and update time-domain features
            td_feat = get_time_domain_features(cleaned)
            fd_feat = get_frequency_domain_features(cleaned, method="lomb")

            self.features_values["hr"]    = td_feat["mean_hr"]
            self.features_values["sdnn"]  = td_feat["sdnn"]
            self.features_values["rmssd"] = td_feat["rmssd"]

            if np.isfinite(fd_feat["lfnu"]) and np.isfinite(fd_feat["hfnu"]):
                self.features_values["lf"]    = fd_feat["lfnu"]
                self.features_values["hf"]    = fd_feat["hfnu"]

            # Update the minmax and mean values
            self._time_counter += 1

            # === Modified for Convergence Check ===
            self.hr, self._hr_minmax = self._update_feature_stats(
                self.hr, self._hr_minmax, td_feat["mean_hr"], self._time_counter, feature_name="hr"
            )
            # === Modified for Convergence Check ===
            self.sdnn, self._sdnn_minmax = self._update_feature_stats(
                self.sdnn, self._sdnn_minmax, td_feat["sdnn"], self._time_counter, feature_name="sdnn"
            )
            # === Modified for Convergence Check ===
            self.rmssd, self._rmssd_minmax = self._update_feature_stats(
                self.rmssd, self._rmssd_minmax, td_feat["rmssd"], self._time_counter, feature_name="rmssd"
            )
            # === Modified for Convergence Check ===
            self.lf, self._lf_minmax = self._update_feature_stats(
                self.lf, self._lf_minmax, fd_feat["lfnu"], self._time_counter, feature_name="lf"
            )
            # === Modified for Convergence Check ===
            self.hf, self._hf_minmax = self._update_feature_stats(
                self.hf, self._hf_minmax, fd_feat["hfnu"], self._time_counter, feature_name="hf"
            )


class HRV:
    """
    Class responsible for the Heart Rate Variability (HRV) analysis.

    Attributes:
        ROI regions (list)               : Lists of regions of interest (ROIs) for the analysis.
        Ocular contours (list)           : Lists of ocular contours to be removed.
    """

    # Define adding ROI regions
    CENTRAL_FOREHEAD_CUT = [27, 68, 69]
    RIGHT_FOREHEAD_CUT   = [27, 68, 1]
    LEFT_FOREHEAD_CUT    = [27, 69, 15]
    RIGHT_CHEEK_CUT      = [1, 3, 31, 27]
    LEFT_CHEEK_CUT       = [13, 15, 27, 35]
    NOSE_CUT             = [27, 31, 35]
    RIGHT_BEARD_CUT      = list(range(3, 9)) + [33, 31]
    LEFT_BEARD_CUT       = list(range(8, 14)) + [35, 33]

    # Define contours to be removed
    RIGHT_OCULAR_CUT_CONTOUR = list(range(17, 22)) + [39, 40, 41, 36]
    LEFT_OCULAR_CUT_CONTOUR  = list(range(22, 27)) + [45, 46, 47, 42]

    def __init__(self, buffer_size:int, cap_fps:int, convergence_logger=None):
        """
        Initialize the HRV object.
        
        Parameters:
            buffer_size (int)                   : The maximum number of frames in the buffer.
            cap_fps (int)                       : The capture frames per second (FPS) of the video.
        """

        # Correction parameters
        self.cheek_correction_ratio  = 0.2
        self.ocular_correction_ratio = 1.4
        self.lower_forhead_ratio     = 0.3
        self.upper_forehead_ratio    = 1.2

        self.regions_of_interest = [
            self.CENTRAL_FOREHEAD_CUT,
            self.RIGHT_FOREHEAD_CUT,
            self.LEFT_FOREHEAD_CUT,
            self.RIGHT_CHEEK_CUT,
            self.LEFT_CHEEK_CUT,
            self.NOSE_CUT,
        ]

        self.ocular_contours = [
            self.RIGHT_OCULAR_CUT_CONTOUR,
            self.LEFT_OCULAR_CUT_CONTOUR,
        ]

        # Resampling parameters
        self.buffer_size             = buffer_size
        self.cap_fps                 = cap_fps
        self.frame_counter_resampled = 0
        self.t0                      = 0
        self.t0_flag                 = False

        # POS method parameters
        self.window_time       = 1.6  # 1.6 s 
        self.l                 = int(self.cap_fps * self.window_time)
        self.last_frame_POS    = 0
        self.projection_matrix = np.array([[0, 1, -1], [-2, 1, 1]])

        # IIR filtering parameters
        start_freq_bandpass = 0.8  # Hz
        stop_bandpass_freq  = 2.3  # Hz
        nyquist_freq        = self.cap_fps / 2
        
        Bparam, Aparam = sig.iirfilter(
            2,
            [start_freq_bandpass / nyquist_freq, stop_bandpass_freq / nyquist_freq],
            btype="band",
            analog=False,
            ftype="butter",)
        
        Z, P, K  = sig.tf2zpk(Bparam, Aparam)
        self.sos = sig.zpk2sos(Z, P, K)
        self.z   = np.zeros((self.sos.shape[0], 2))

        # AR model (periodic)
        self.ar_window_duration = 6  # s
        self.ar_window_length   = self.ar_window_duration * self.cap_fps
        self.ar_frame           = 0

        # MMPD (Mountaineer's Method for Peak Detection)
        self.mmpd_frame            = 1
        self.mmpd_num_upsteps      = 0
        self.mmpd_threshold        = 6
        self.mmpd_possible_peak    = False
        self.mmpd_possible_valley  = False
        self.upstep_possible_peak  = 6
        self.value_possible_valley = 0
        self.value_possible_peak   = 0
        self.time_possible_peak    = 0
        self.time_possible_valley  = 0

        # Referee intervals
        self.curr_pp_avg               = self.curr_pp_avg = 60 / 75  # [Diagnosis] Changed from 0 originally
        self._ar_reject_streak         = 0  # [DIAG] consecutive rejected/deferred AR windows
        self.referee_initial_width     = 0.3  # seconds
        self.referee_half_width_frames = int((self.referee_initial_width * self.cap_fps) / 2)
        self.max_pred_loca             = float("inf")
        self.min_pred_loca             = 0
        self.referee_pp_peaks          = deque(maxlen=self.buffer_size)  # Peak times
        self.referee_pp                = deque(maxlen=self.buffer_size)  # PP intervals 
        self.referee_num_peaks         = 0


        # Initialize signals
        self.signals = HRVSignals(self.buffer_size)

        # Feature time window
        self.time_window_length = 15

        # Initialize features
        # === Modified for Convergence Check ===
        self.convergence_logger = convergence_logger
        self.features = HRVFeatures(self, convergence_logger=convergence_logger)
        self.internal_frame_counter = 0


    def _get_circular_selection(self, t1:int, t2:int, buffer_size:int) -> np.ndarray:
        """
        Get a circular selection of the given array.
        
        Parameters:
            Array (numpy.ndarray) : The input array.
            t1 (int)              : The current frame position.
            t2 (int)              : The final position of the selection.
            buffer_size (int)     : The size of the buffer.

        Returns:
            numpy.ndarray: The circular selection of the array.
        """

        indices = np.arange(t1, t2) % buffer_size
        return indices

    def _create_mask(self, frame, landmarks):
        """
        Create a mask for the given frame using the provided facial landmarks.

        This method converts a dlib shape object (facial landmarks) into a numpy array of (x, y) coordinates.
        It also computes additional points for the forehead region and corrects the positions of cheek and
        ocular region points based on the cheek_correction_ratio and ocular_correction_ratio attributes.

        Parameters:
            frame (numpy.ndarray)  : The input frame for which the mask should be created.
            landmarks (dlib.shape) : A dlib shape object containing facial landmarks.

        Returns:
            numpy.ndarray: A mask for the given frame with the same dimensions as the frame.
        """

        coordinates = np.zeros((landmarks.num_parts + 4, 2), dtype="int")
        coordinates = self._get_landmark_points(coordinates, landmarks)
        coordinates = self._add_forehead_points(coordinates)
        coordinates = self._correct_cheek_points(coordinates)
        coordinates = self._correct_ocular_points(coordinates)
        mask        = np.zeros_like(frame)
        mask        = self._highlight_roi_and_remove_ocular(mask, coordinates)
        return mask

    def _get_landmark_points(self, coordinates, landmarks):
        """
        Extracts facial landmark coordinates from dlib shape object as a numpy array.

        Parameters:
            landmarks (dlib.shape): A dlib shape object containing facial landmarks.

        Returns:
            numpy.ndarray: Array containing facial landmark coordinates.
        """

        for i in range(0, landmarks.num_parts):
            coordinates[i] = (landmarks.part(i).x, landmarks.part(i).y)
        return coordinates

    def _add_forehead_points(self, coordinates):
        """
        Adds four forehead points to the given facial landmark coordinates.
        This method estimates the location of four forehead points (FH1, FH2, FH3, and FH4)
        based on the existing facial landmarks (specifically points 19, 26, 29, and 31)
        and the class attributes upper_forehead_ratio and lower_forhead_ratio.
        
        Parameters:
            coordinates (numpy.ndarray) : Array containing facial landmark coordinates.
        
        Returns:
            coordinates (numpy.ndarray) : Array containing facial landmark coordinates with the
            four forehead points added.
        """

        x_19 = coordinates[18][0]
        y_19 = coordinates[18][1]
        x_26 = coordinates[25][0]
        y_26 = coordinates[25][1]
        x_29 = coordinates[28][0]
        y_29 = coordinates[28][1]
        x_31 = coordinates[30][0]
        y_31 = coordinates[30][1]

        x_nose_vector = x_29 - x_31
        y_nose_vector = y_29 - y_31

        # Mark predicted forehead points
        # FH1
        x_FH1 = int(x_19 + self.upper_forehead_ratio * x_nose_vector)
        y_FH1 = int(y_19 + self.upper_forehead_ratio * y_nose_vector)

        # FH2
        x_FH2 = int(x_26 + self.upper_forehead_ratio * x_nose_vector)
        y_FH2 = int(y_26 + self.upper_forehead_ratio * y_nose_vector)

        # FH3
        x_FH3 = int(x_19 + self.lower_forhead_ratio * x_nose_vector)
        y_FH3 = int(y_19 + self.lower_forhead_ratio * y_nose_vector)

        # FH4
        x_FH4 = int(x_26 + self.lower_forhead_ratio * x_nose_vector)
        y_FH4 = int(y_26 + self.lower_forhead_ratio * y_nose_vector)

        FH_points = np.array(
            [(x_FH1, y_FH1), (x_FH2, y_FH2), (x_FH4, y_FH4), (x_FH3, y_FH3)],
            dtype=np.int32,
        )
        # update coordinates with new FH points
        coordinates[-4:] = FH_points

        return coordinates

    def _correct_cheek_points(self, coordinates):
        """
        Adjusts the position of the cheek points in the facial landmark coordinates.

        This method corrects the position of the cheek points (1, 3, 13, 15) by moving them
        towards or away from their respective reference points (27, 31, 35, 27) based on the
        cheek_correction_ratio attribute. This adjustment can help improve the accuracy of the
        region of interest selection and the HRV analysis.

        Parameters:
            coordinates (numpy.ndarray) : A numpy array containing facial landmark coordinates.

        Returns:
            coordinates (numpy.ndarray) : A numpy array containing facial landmark coordinates with the
            cheek points corrected.
        """

        correction_points = [(1, 27), (3, 31), (13, 35), (15, 27)]
        for point, ref_point in correction_points:
            coordinates[point] = coordinates[point] + self.cheek_correction_ratio * (
                coordinates[ref_point] - coordinates[point]
            )
        return coordinates

    def _correct_ocular_points(self, coordinates):
        """
        Adjusts the position of the ocular region points in the facial landmark coordinates.

        This method corrects the position of both right and left ocular region points by moving
        them towards or away from their respective ocular centers based on the
        ocular_correction_ratio attribute. This adjustment can help improve the accuracy of the
        region of interest selection and the HRV analysis.
        """
        right_ocular_region_points = list(range(17, 22)) + [39, 40, 41, 36]
        left_ocular_region_points  = list(range(22, 27)) + [45, 46, 47, 42]

        coordinates = self._correct_ocular_region(
            coordinates, right_ocular_region_points
        )
        coordinates = self._correct_ocular_region(
            coordinates, left_ocular_region_points
        )

        return coordinates

    def _correct_ocular_region(self, coordinates, ocular_region_points):
        """
        Adjusts the position of the ocular region points for a specific ocular region in the
        facial landmark coordinates.

        This method calculates the ocular center for the given ocular region points and moves
        them towards or away from it based on the ocular_correction_ratio attribute. This
        adjustment can help improve the accuracy of the region of interest selection and the
        HRV analysis.

        Parameters:
            coordinates (numpy.ndarray) : Array containing facial landmark coordinates.
            ocular_region_points (list) : List of indices corresponding to the ocular region points.

        Returns:
            coordinates (numpy.ndarray) : Array containing facial landmark coordinates with the
            ocular region points corrected.
        """
        ocular_center = np.sum(coordinates[ocular_region_points], axis=0) / len(
            ocular_region_points
        )
        for point in ocular_region_points:
            coordinates[point] = ocular_center + self.ocular_correction_ratio * (
                coordinates[point] - ocular_center
            )
        return coordinates

    def _highlight_roi_and_remove_ocular(self, mask, coord):
        for region in self.regions_of_interest:  # Add ROI regions
            cv2.fillConvexPoly(mask, coord[region], (255, 255, 255))

        for region in self.ocular_contours:  # Remove ocular regions
            cv2.fillConvexPoly(mask, coord[region], (0, 0, 0))
        return mask

    def _apply_mask(self, frame, mask, draw_mask=False):
        masked_face = cv2.bitwise_and(frame, mask)
        
        if draw_mask:
            cv2.imshow("masked_face", masked_face)
        return masked_face

    def _calculate_mean_rgb(self, masked_face, mask):
        number_of_skin_pixels = np.sum(mask > 0)
        r = np.sum(masked_face[:, :, 2]) / number_of_skin_pixels
        g = np.sum(masked_face[:, :, 1]) / number_of_skin_pixels
        b = np.sum(masked_face[:, :, 0]) / number_of_skin_pixels
        return np.array([r, g, b])

    def _update_color_signals(self, avg_rgb, frame_pointer):
        self.signals.avg_rgb[frame_pointer] = avg_rgb

    def _resample_two_points_linearly(self, ts0, resampling_rate, xi, tsi, xj, tsj):
        """
        Resample two data points (xi and xj) with their respective timestamps (tsi and tsj) using linear interpolation
        at a given resampling rate, relative to a reference timestamp (ts0). This function is particularly useful for
        resampling irregularly spaced data points to a regular time grid,

        The linear interpolation is performed between the two input data points, and the output consists of resampled
        data points and their corresponding frame indices. The resampling is done in such a way that the relationship
        between the input data points is preserved, ensuring that the output data points maintain the original trend.

        Parameters:
            ts0 (float)             : The reference timestamp.
            resampling_rate (float) : The resampling rate to be used for linear interpolation.
            xi (float)              : The first data point.
            tsi (float)             : The timestamp of the first data point (xi).
            xj (float)              : The second data point.
            tsj (float)             : The timestamp of the second data point (xj).

        Returns:
            tuple: A tuple containing two numpy arrays:
                frame_range (numpy.ndarray) : A numpy array containing the frame indices of the resampled data points.
                values (numpy.ndarray)      : A numpy array containing the resampled data point values.
        """
        ti    = tsi - ts0
        tj    = tsj - ts0
        # B — guard the resampling division
        if tj == ti:
            return np.array([], dtype=int), np.array([], dtype=np.float32)  # skip this degenerate pair
        slope = (xj - xi) / (tj - ti)

        starting_frame = math.ceil(ti * resampling_rate)
        end_frame      = math.floor(tj * resampling_rate)
        frame_range    = np.arange(starting_frame, end_frame + 1)

        values = np.array(
            [xi + slope * (x / resampling_rate - ti) for x in frame_range],
            dtype=np.float32,
        )
        return frame_range, values

    def _resample_color_signal(self, video, frame_counter):
        """
        Resamples the color signal for a given video by interpolating between two consecutive frames.
        This method uses linear interpolation to resample the color signal. Also, updates the resampled_color_signal
        array and the number of resampled frames.

        Parameters:
            video (Video): An object containing video-related data, such as timestamps and frame counter.
        """

        if self.t0_flag is False:
            self.t0 = video.timestamps[0]
            if len(video.timestamps) > 1 :
                self.t0_flag = True
        
        if self.t0_flag is True:
            frame_range, interp_values = self._resample_two_points_linearly(
                self.t0,
                self.cap_fps,
                self.signals.avg_rgb[(frame_counter - 1) % self.buffer_size],
                video.timestamps[-2],
                self.signals.avg_rgb[frame_counter % self.buffer_size],
                video.timestamps[-1],
            )

            frame_shape = frame_range.shape[0]
            pointer_range = [(frame_counter_resampled % self.buffer_size) for frame_counter_resampled in frame_range]
            if frame_shape > 0:
                self.signals.resampled_color_signal[pointer_range, :] = interp_values
            
            self.frame_counter_resampled += frame_shape


    def _extract_bvp_signal_using_pos_method(self):
        """
        Extracts the blood volume pulse (BVP) signal from the resampled color signal.
        The POS (Projection Onto Skin) method is used here. After the extraction, it
        applies an Infinite Impulse Response (IIR) filter to the signal.
        """
        
        if self.frame_counter_resampled > self.l:
            start = self.last_frame_POS
            stop  = self.frame_counter_resampled - self.l

            for t in range(start, stop):
                # Step 1: Spatial averaging
                pointer_range = self._get_circular_selection(t,(t + self.l) - 1, self.buffer_size)
                C = self.signals.resampled_color_signal[pointer_range].T

                # Step 2 : Temporal normalization
                mean_color      = np.mean(C, axis=1)
                diag_mean_color = np.diag(mean_color)

                # Sometimes matrix will be non-invertible and the error will make the app crash
                try:
                    diag_mean_color_inv = np.linalg.inv(diag_mean_color)
                except np.linalg.LinAlgError as e:
                    logger_process.debug(f"{e} Happened")
                    diag_mean_color_inv = np.linalg.inv(diag_mean_color +  1e-6 * np.identity(diag_mean_color.shape[0]))
                
                Cn = np.matmul(diag_mean_color_inv, C)

                # Step 3: Projection to plane orthogonal to skin
                S = np.matmul(self.projection_matrix, Cn)

                # Step 4: 2D signal to 1D signal (tuning)
                std = np.array([1, np.std(S[0, :]) / np.std(S[1, :])])
                P   = np.matmul(std, S)

                # Step 5: Overlap-Adding
                # [!] Corrected the pointer range to include the last index of the window
                new_idx = pointer_range[-1]          # the index newly entering the window this step
                self.signals.H[new_idx] = 0          # clear any leftover value from a previous buffer wrap
                self.signals.H[pointer_range] = self.signals.H[pointer_range] + (P - np.mean(P)) / np.std(P)

            self.last_frame_POS = stop

            # IIR filtration
            if stop > start:
                filter_range = self._get_circular_selection(start, stop, self.buffer_size)
                self.signals.iir_filtered_signal[filter_range], self.z = sig.sosfilt(
                    self.sos, -self.signals.H[filter_range], zi=self.z
                )

    # === Diagnostic: Save waveform snapshot for offline inspection ===
    def _save_waveform_snapshot(self, ar_range, elapsed_s, tag="harmonic"):  # [DIAG] entire method
        """Dump raw window signals to disk for offline inspection. Delete when done."""
        out_dir = os.path.join(BASE_DIR, "data", "metrics", "waveform_snapshots")
        os.makedirs(out_dir, exist_ok=True)
        fname = os.path.join(out_dir, f"{tag}_t{elapsed_s:.1f}s.npz")
        np.savez(
            fname,
            elapsed_s=elapsed_s,
            rgb=self.signals.resampled_color_signal[ar_range],
            bvp_raw=self.signals.H[ar_range],
            bvp_filtered=self.signals.iir_filtered_signal[ar_range],
            cap_fps=self.cap_fps,
        )
        logger_process.debug(f"Saved waveform snapshot to {fname}")

    def _compute_ar_model(self):
        """
        This method estimates the pulse rate using univariate autoregressive spectral analysis through a autoregressive (AR) model, which is used to find the next estimated peak. It uses non-overlapping windows of 6 seconds (180 frames) of the BVP signal to compute PR. It is only calculated every 6 seconds.
        """

        if self.last_frame_POS > self.ar_frame + self.ar_window_length:
            ar_stop = self.ar_frame + self.ar_window_length
            ar_range = self._get_circular_selection(self.ar_frame, ar_stop, self.buffer_size)
            # Estimate AR model parameters using covariance method
            ar_values, _ = arcovar(self.signals.iir_filtered_signal[ar_range], 12)

            # Estimate PSD using AR model parameters
            psd = arma2psd(ar_values, sides="centerdc", T=self.cap_fps) 
            psd = psd[int(len(psd) / 2) :]

            # Identify the frequency with the maximum spectral density.
            freq_vector  = np.linspace(0, self.cap_fps / 2, len(psd))
            max_freq_idx = np.argmax(psd)
            max_freq     = freq_vector[max_freq_idx]
            max_freq_hz  = round(max_freq, 2)

            noise_floor = np.median(psd)
            snr_db = 10 * np.log10(psd[max_freq_idx] / noise_floor) if noise_floor > 0 else 0

            sub_freq = max_freq / 2                                                          # [FIX]
            sub_idx  = int(np.argmin(np.abs(freq_vector - sub_freq)))                        # [FIX]
            sub_power_db = 10 * np.log10(psd[sub_idx] / noise_floor) if noise_floor > 0 else 0  # [FIX]
            margin_db = snr_db - sub_power_db                                                # [FIX]

            if self.convergence_logger is not None:
                self.convergence_logger.log("bvp_snr_db", self.ar_frame, snr_db, 0, raw_value=snr_db)
                self.convergence_logger.log("ar_detected_freq_hz", self.ar_frame, max_freq_hz, 0, raw_value=max_freq_hz)
                self.convergence_logger.log("ar_subharmonic_power_db", self.ar_frame, sub_power_db, 0, raw_value=sub_power_db)  # [DIAG]
                self.convergence_logger.log("ar_margin_db", self.ar_frame, margin_db, 0, raw_value=margin_db)                  # [DIAG]

            plausible = 0.67 <= max_freq <= 3.0  # ~40-180 bpm

            if snr_db >= 6 and plausible:
                new_pp_avg = 1 / round(max_freq, 2)                                          # [FIX]

                if self.curr_pp_avg > 0:                                                     # [FIX] harmonic resolution block
                    ratio = new_pp_avg / self.curr_pp_avg
                    is_harmonic_jump = (0.4 <= ratio <= 0.67) or (1.5 <= ratio <= 2.5)
                    if is_harmonic_jump and margin_db > 9.0:
                        elapsed_s = self.ar_frame / self.cap_fps
                        self._save_waveform_snapshot(ar_range, elapsed_s, tag="harmonic")     # [DIAG] — delete this one line to stop snapshotting, keep the rest
                        candidate_freq = max_freq * 2 if ratio >= 1.5 else max_freq / 2
                        if 0.67 <= candidate_freq <= 3.0:
                            logger_process.debug(
                                f"[HARMONIC-RESOLVED] freq {max_freq_hz}Hz -> {round(candidate_freq,2)}Hz "
                                f"(ratio={ratio:.2f}, margin={margin_db:.1f}dB)"
                            )
                            if self.convergence_logger is not None:
                                self.convergence_logger.log("ar_harmonic_resolved", self.ar_frame, 1, 0, raw_value=1)  # [DIAG]
                            max_freq = candidate_freq
                            new_pp_avg = 1 / round(max_freq, 2)
                        else:
                            logger_process.debug(  # [DIAG] confirms the old bug was swallowing these
                                f"[HARMONIC-CANDIDATE-REJECTED] ratio={ratio:.2f} candidate={round(candidate_freq,2)}Hz out of range"
                            )

                self.curr_pp_avg = new_pp_avg                                                # [FIX]
                self._ar_reject_streak = 0                                                   # [DIAG]
            else:
                self._ar_reject_streak += 1                                                  # [DIAG]
                logger_process.debug(
                    f"AR peak rejected (SNR={snr_db:.1f}dB, freq={max_freq:.2f}Hz, "
                    f"streak={self._ar_reject_streak}) - keeping previous estimate"
                )
                if self.convergence_logger is not None:
                    self.convergence_logger.log("ar_reject_streak", self.ar_frame, self._ar_reject_streak, 0,  # [DIAG]
                                                raw_value=self._ar_reject_streak)

            self.ar_frame = ar_stop

            # # === Diagnostic: Previous Implementation (Replaced to check issues with harmonic lock-on) ===
            # noise_floor = np.median(psd)
            # snr_db = 10 * np.log10(psd[max_freq_idx] / noise_floor) if noise_floor > 0 else 0

            # # === Diagnostic: check power at the subharmonic (half the detected freq) ===
            # sub_freq = max_freq / 2
            # sub_idx  = int(np.argmin(np.abs(freq_vector - sub_freq)))
            # sub_power_db = 10 * np.log10(psd[sub_idx] / noise_floor) if noise_floor > 0 else 0

            # if 0.67 <= sub_freq <= 3.0 and sub_power_db >= snr_db - 3:  # within 3dB
            #     max_freq = sub_freq
            #     max_freq_hz = round(sub_freq, 2)

            # # === Modified for Convergence Check ===
            # if self.convergence_logger is not None:
            #     self.convergence_logger.log("bvp_snr_db", self.ar_frame, snr_db, 0, raw_value=snr_db)
            #     self.convergence_logger.log("ar_detected_freq_hz", self.ar_frame, max_freq_hz, 0, raw_value=max_freq_hz)
            #     self.convergence_logger.log("ar_subharmonic_power_db", self.ar_frame, sub_power_db, 0, raw_value=sub_power_db)
            # plausible = 0.67 <= max_freq <= 3.0  # ~40-180 bpm

            # if snr_db >= 6 and plausible:
            #     new_pp_avg = 1 / round(max_freq, 2)

            #     # === Diagnostic: flag ratio jumps consistent with harmonic lock-on ===
            #     if self.curr_pp_avg > 0:
            #         ratio = new_pp_avg / self.curr_pp_avg
            #         if ratio < 0.67 or ratio > 1.5:
            #             elapsed_s = self.ar_frame / self.cap_fps
            #             logger_process.debug(
            #                 f"[PP-JUMP] t={elapsed_s:.1f}s freq={max_freq_hz}Hz "
            #                 f"sub_power={sub_power_db:.1f}dB vs main={snr_db:.1f}dB "
            #                 f"pp_avg {self.curr_pp_avg:.3f}->{new_pp_avg:.3f}s (ratio={ratio:.2f})"
            #             )
            #             if self.convergence_logger is not None:
            #                 self.convergence_logger.log("ar_pp_jump_ratio", self.ar_frame, ratio, 0, raw_value=ratio)
            #                 self.convergence_logger.log("curr_pp_avg", self.ar_frame, self.curr_pp_avg, 0, raw_value=self.curr_pp_avg)

            #     self.curr_pp_avg = new_pp_avg

            # else:
            #     logger_process.debug(f"AR peak rejected (SNR={snr_db:.1f}dB, freq={max_freq:.2f}Hz) - keeping previous estimate")

            # self.ar_frame = ar_stop

    def _update_possible_peak(self, i, i_pointer):
        # Potential peak has been found
        self.mmpd_possible_peak   = True
        self.value_possible_peak  = self.signals.iir_filtered_signal[i_pointer]
        self.time_possible_peak   = i / self.cap_fps
        self.upstep_possible_peak = self.mmpd_num_upsteps

    def _update_possible_valley(self, i, i_pointer):
        # Potential valley has been found
        self.value_possible_valley = self.signals.iir_filtered_signal[i_pointer]
        self.time_possible_valley  = i / self.cap_fps

    def _detect_peak(self):
        """
        Performs peak detection on the BVP signal using the MMPPD method. It identifies
        potential peaks and valleys in the signal based on certain thresholds and
        updates the respective variables as the signal progresses.
        """

        if self.ar_frame > 0:
            for i in range(self.mmpd_frame, self.last_frame_POS):
                i_pointer = i % self.buffer_size
                i_pointer_prev = (i - 1) % self.buffer_size

                # Clear any leftover peak marker from a previous buffer wrap
                # before this slot is evaluated/written again this lap.
                # [!] Correction to clear the peak marker for the current frame, not the previous one.
                self.signals.peaks_signal[i_pointer] = 0
                self.signals.peaks_times[i_pointer]  = 0

                previous_val = self.signals.iir_filtered_signal[i_pointer_prev]
                current_val  = self.signals.iir_filtered_signal[i_pointer]

                if current_val > previous_val:
                    self.mmpd_num_upsteps = self.mmpd_num_upsteps + 1
                    # Looking for the valley
                    if not self.mmpd_possible_valley:
                        self.mmpd_possible_valley = True
                        self._update_possible_valley(i - 1, i_pointer_prev)
                else:
                    # Looking for the peak
                    if self.mmpd_num_upsteps > self.mmpd_threshold:
                        self._update_possible_peak(i - 1, i_pointer_prev)
                    else:
                        if (
                            self.mmpd_possible_valley
                            and current_val <= self.value_possible_valley
                        ):
                            # Updating the potential valley
                            self._update_possible_valley(i, i_pointer)

                        # A peak has been found
                        if self.mmpd_possible_peak:
                            if previous_val > self.value_possible_peak:
                                value_peak = previous_val
                                time_peak  = (i-1) / self.cap_fps
                            else:
                                value_peak = self.value_possible_peak
                                time_peak  = self.time_possible_peak

                            # Update peak detection variables
                            time_peak_frame = int((time_peak * self.cap_fps) % self.buffer_size)
                            self.signals.peaks_signal[time_peak_frame] = value_peak
                            self.signals.peaks_times[time_peak_frame]  = time_peak

                            # === Diagnostic: log the detected peak ===
                            if self.convergence_logger is not None:
                                self.convergence_logger.log("mmpd_real_peak_detected", self.mmpd_frame, time_peak, 0, raw_value=time_peak)
                            
                            # A valley has been found
                            if self.mmpd_possible_valley:
                                self.mmpd_possible_valley = False

                            # Updating threshold
                            self.mmpd_threshold     = 0.37 * self.upstep_possible_peak
                            self.mmpd_possible_peak = False

                    # Resetting number of upsteps
                    self.mmpd_num_upsteps = 0

            self.mmpd_frame = self.last_frame_POS
            #logger_process.debug(""Peak detection frame:", self.mmpd_frame)

    def _check_referee(self):
        """
        Validates the detected peaks by comparing them with a prediction and updates
        the prediction for the next peak. It also constructs a raw RR signal, which
        represents the interval between successive heartbeats.
        """
        if self.mmpd_frame > 1:
            
            if self.referee_num_peaks == 0:
                # Initialize the referee variables including first peak detection and prediction of next peak.
                nonzero_idx = np.nonzero(self.signals.peaks_signal[: self.last_frame_POS])[0]
                if nonzero_idx.size == 0:
                    return
                first_peaks_idx = nonzero_idx[0]
                peak_time       = first_peaks_idx / self.cap_fps
                self.referee_pp_peaks.append(peak_time)
                self.referee_num_peaks += 1
                
                # Initialize the next peak prediction and referee window limits 
                next_peak_pred = int((peak_time + self.curr_pp_avg) * self.cap_fps)
                self.referee_half_width_frames = int((self.curr_pp_avg * self.cap_fps) / 2)
                self.max_pred_loca             = next_peak_pred + self.referee_half_width_frames + 1
                self.min_pred_loca             = next_peak_pred - self.referee_half_width_frames

            while self.max_pred_loca < self.mmpd_frame + 4:
                # Find peaks in the prediction window
                peaks_idx = self._find_peaks_in_window(self.min_pred_loca, self.max_pred_loca)

                # === Diagnostic: log the number of peaks found in the prediction window ===
                if peaks_idx.size == 0:
                    self._consecutive_fabrications = getattr(self, '_consecutive_fabrications', 0) + 1
                else:
                    self._consecutive_fabrications = 0

                if self.convergence_logger is not None:
                    self.convergence_logger.log("referee_consecutive_fabrications", self.mmpd_frame,
                                                self._consecutive_fabrications, 0, raw_value=self._consecutive_fabrications)

                if peaks_idx.size > 1:
                    logger_process.debug(f"Referee ambiguous match at frame~{self.mmpd_frame}: "
                                        f"{peaks_idx.size} candidates in window "
                                        f"[{self.min_pred_loca},{self.max_pred_loca}]")
                
                referee_new_peak_index = self._determine_peak_index(peaks_idx)

                # Convert to time 
                referee_new_peak_time = referee_new_peak_index / self.cap_fps

                # Update peak detection variables
                self.referee_pp_peaks.append(referee_new_peak_time)
                self.referee_num_peaks += 1

                # Update PP interval
                self.referee_pp.append(self.referee_pp_peaks[-1] - self.referee_pp_peaks[-2])

                # Make prediction for the next peak 
                next_peak_pred                 = referee_new_peak_index + int(self.curr_pp_avg * self.cap_fps)
                self.referee_half_width_frames = int((self.curr_pp_avg * self.cap_fps) / 2)
                self.max_pred_loca             = next_peak_pred + self.referee_half_width_frames + 1
                self.min_pred_loca             = next_peak_pred - self.referee_half_width_frames

    def _find_peaks_in_window(self, min_linear, max_linear):
        """
        Find peaks within the prediction window accounting for buffer circularity.
        
        Parameters:
            min_linear (int): Minimum linear index of prediction window
            max_linear (int): Maximum linear index of prediction window
            
        Returns:
            numpy.ndarray: Linear indices of peaks found in the window
        """
        linear_range = np.arange(min_linear, max_linear)
        circular_indices = linear_range % self.buffer_size
        is_peak = self.signals.peaks_signal[circular_indices] != 0
        peaks_idx = linear_range[is_peak]
        
        return peaks_idx

    def _find_nearest_real_peak(self, anchor_linear_index: int, min_valid_linear_index: float = None):
        """
        Search the ENTIRE peaks_signal buffer (not just the current narrow
        prediction window) for the real detected peak whose unwrapped global
        frame index is closest to anchor_linear_index.

        Used to resynchronize the referee to reality after it has been
        fabricating for too many consecutive checks, instead of continuing
        to extrapolate a prediction chain from earlier guesses.

        Parameters:
            anchor_linear_index (int)        : The (global, unwrapped) frame index
                                                to search around - typically the
                                                center of the current, missed window.
            min_valid_linear_index (float)   : If given, only consider candidates
                                                whose reconstructed global index is
                                                strictly greater than this value, so
                                                the resulting PP interval stays
                                                positive (e.g. pass the last accepted
                                                referee peak's frame index here).

        Returns:
            int or None: The global frame index of the nearest valid real peak,
                         or None if no suitable real peak exists in the buffer.
        """
        nonzero_circ = np.nonzero(self.signals.peaks_signal)[0]
        if nonzero_circ.size == 0:
            return None

        circ_anchor = anchor_linear_index % self.buffer_size

        # True circular distance - handles wrap-around correctly (e.g. positions
        # 899 and 2 in a 900-length buffer are 3 apart, not 897 apart).
        raw_dist  = np.abs(nonzero_circ - circ_anchor)
        circ_dist = np.minimum(raw_dist, self.buffer_size - raw_dist)

        # Reconstruct each candidate's unwrapped global index closest to the anchor.
        laps = np.round((anchor_linear_index - nonzero_circ) / self.buffer_size)
        global_candidates = nonzero_circ + laps * self.buffer_size

        if min_valid_linear_index is not None:
            valid = global_candidates > min_valid_linear_index
            if not np.any(valid):
                return None
            circ_dist         = circ_dist[valid]
            global_candidates = global_candidates[valid]

        best = np.argmin(circ_dist)
        return int(global_candidates[best])

    def _determine_peak_index(self, peaks_idx: np.ndarray) -> int:
        """
        Determines the peak index based on the peaks found within the window.
        
        Parameters:
            peaks_idx (numpy.ndarray): Linear indices of peaks found in the window

        Returns:
            int: Linear index of chosen peak
        """
        if peaks_idx.size == 0:
            window_center = int((self.max_pred_loca + self.min_pred_loca) / 2)

            # [FIX] After too many consecutive fabrications, stop extrapolating from
            # a chain of guesses (which never self-corrects) and re-anchor directly
            # to the nearest REAL detected peak still present in the buffer instead.
            RESYNC_THRESHOLD = 3
            if getattr(self, '_consecutive_fabrications', 0) >= RESYNC_THRESHOLD:
                last_accepted_frame = (
                    self.referee_pp_peaks[-1] * self.cap_fps if len(self.referee_pp_peaks) > 0 else None
                )
                resynced_index = self._find_nearest_real_peak(
                    window_center, min_valid_linear_index=last_accepted_frame
                )
                if resynced_index is not None:
                    elapsed_s = resynced_index / self.cap_fps
                    logger_process.debug(
                        f"[REFEREE-RESYNC] t={elapsed_s:.1f}s re-anchored to real peak "
                        f"after {self._consecutive_fabrications} consecutive fabrications"
                    )
                    if self.convergence_logger is not None:
                        self.convergence_logger.log("referee_resynced", self.mmpd_frame, 1, 0, raw_value=1)
                    self._consecutive_fabrications = 0
                    return resynced_index
                # else: no valid real peak available yet to resync to - fall through
                # to the ordinary fabrication path below, unchanged.

            # Estimate peak at center of prediction window
            referee_new_peak_index = window_center
            # === Diagnostic: this peak has no basis in the actual signal ===
            nonzero_idx = np.nonzero(self.signals.peaks_signal)[0]
            if nonzero_idx.size > 0:
                # nearest real peak in circular buffer space, converted back to linear-ish via mmpd_frame proximity
                circ_pos = referee_new_peak_index % self.buffer_size
                nearest_real = nonzero_idx[np.argmin(np.abs(nonzero_idx - circ_pos))]
                miss_frames = circ_pos - nearest_real
                if self.convergence_logger is not None:
                    self.convergence_logger.log("referee_miss_distance_frames", self.mmpd_frame, miss_frames, 0, raw_value=miss_frames)
            elapsed_s = referee_new_peak_index / self.cap_fps
            logger_process.debug(f"[FABRICATED-PEAK] t={elapsed_s:.1f}s window=[{self.min_pred_loca},{self.max_pred_loca}]")
            if self.convergence_logger is not None:
                self.convergence_logger.log("referee_fabricated_peak", self.mmpd_frame, 1, 0, raw_value=1)

        elif peaks_idx.size == 1:
            # Accept the single peak found
            referee_new_peak_index = peaks_idx[0]

        else:
            # Choose peak closest to predicted center
            predicted_center = (self.max_pred_loca + self.min_pred_loca) / 2
            distance = np.abs(peaks_idx - predicted_center)
            referee_new_peak_index = peaks_idx[np.argmin(distance)]

        return referee_new_peak_index

    def _compute_frame_features(self):
        """
        Computes the features for the current frame.
        Calls functions to calculate both pulse rate and HRV features. 
        """

        self.features.update_pr_long_term(self.referee_pp, self.referee_num_peaks)

        self.features.update_pr_instant(self.referee_pp,  self.referee_num_peaks)
        
        self.features.update_pr_time_window(
            self.last_frame_POS, self.cap_fps, self.referee_pp_peaks, self.referee_pp
        )

    def get_features(self):
        """
        Get the latest mean and standard deviation of selected hrv features.

        Returns:
            dict: A dictionary.
        """
        N  = self.features._time_counter - 1
        Ni = self.features._intervals_count
        Nl = self.features._long_term_count
        result={}

        if Ni > 1:
            result["pr_instant"] = {
                "mean": round(self.features.pr_instant[0], 3),
                "sd":   round(np.sqrt(self.features.pr_instant[1] / Ni), 3),
                "min":  round(self.features._pr_minmax[0], 3),
                "max":  round(self.features._pr_minmax[1], 3),
            }
        if Nl > 1:
            result["pr_long_term"] = {
                "mean": round(self.features.pr_long_term[0], 3),
                "sd":   round(np.sqrt(self.features.pr_long_term[1] / Nl), 3),
                "min":  round(self.features._pr_long_minmax[0], 3),
                "max":  round(self.features._pr_long_minmax[1], 3),
            }
        if N > 1:
            for key, mm in [("hr","_hr_minmax"), ("sdnn","_sdnn_minmax"),
                            ("rmssd","_rmssd_minmax"), ("lf","_lf_minmax"), ("hf","_hf_minmax")]:
                mean_val, m2 = getattr(self.features, key)
                lo, hi = getattr(self.features, mm)
                result[key] = {"mean": round(mean_val, 3), "sd": round(np.sqrt(m2 / N), 3),
                                "min": round(lo, 3), "max": round(hi, 3)}
        return result


    def do_hrv_analysis(self, frame, landmarks, video, ft_displayer, show_masked_face=False, inhibit=False):
        """
        Perform HRV analysis on a given frame using the landmarks.
        """
        frame_counter = video.frame_counter
        frame_pointer = frame_counter % self.buffer_size

        mask = self._create_mask(frame, landmarks)
        masked_face = self._apply_mask(frame, mask, draw_mask=show_masked_face)
        avg_rgb = self._calculate_mean_rgb(masked_face, mask)
        self._update_color_signals(avg_rgb, frame_pointer)
        self._resample_color_signal(video, frame_counter)
        self._extract_bvp_signal_using_pos_method()
        self._compute_ar_model()
        self._detect_peak()
        self._check_referee()
        self._compute_frame_features()

        ft_displayer.update_hrv_labels(self.features.features_values)
            
        
