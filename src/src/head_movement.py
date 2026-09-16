"""
Filename: movement.py
Author: Diogo Ramalho

Copyright (C) 2023 Diogo Ramalho

This software is the property of Diogo Ramalho. Use, distribution, and modification of this code are exclusively permitted 
to individuals affiliated with the Institute of Systems and Robotics. All other use, distribution, or modification is 
prohibited without written permission from the author.

Unauthorized use, distribution, or modification of this software is a violation of applicable laws.
"""

import cv2
import numpy as np

from acoustics import Welford_algorithm


class MovementSignals:
    """
    A class to store and update movement-related signals,
    including velocity and its components.

    Attributes:

        velocity (np.ndarray): Array to store the velocity values.
        velocity_x (np.ndarray): Array to store the x component of the velocity.
        velocity_y (np.ndarray): Array to store the y component of the velocity.
    """

    def __init__(self, buffer_size):
        self.velocity   = np.zeros(buffer_size, dtype=np.float32)
        self.velocity_x = np.zeros(buffer_size, dtype=np.float32)
        self.velocity_y = np.zeros(buffer_size, dtype=np.float32)


    def update_velocity(self, frame_idx, value):
        """
        Update the norm of the velocity for a specific frame index.
        """
        self.velocity[frame_idx] = value

    def update_velocity_x(self, frame_idx, value):
        """
        Update the x component of the velocity for a specific frame index.
        """
        self.velocity_x[frame_idx] = value

    def update_velocity_y(self, frame_idx, value):
        """
        Update the y component of the velocity for a specific frame index.
        """
        self.velocity_y[frame_idx] = value


class MovementFeatures:
    """
    The BlinkFeatures class is responsible for storing the number of blinks and incrementing it
    every time a blink occurs.
    """

    def __init__(self):
        self.mean_velocities        = (0,0)
        self._velocities_minmax     = (float('inf'), float('-inf'))
        self.mean_velocities_x      = (0,0)
        self._velocities_minmax_x   = (float('inf'), float('-inf'))
        self.mean_velocities_y      = (0,0)
        self._velocities_minmax_y   = (float('inf'), float('-inf'))
        self.velocity_instant       = 0

        


class Movement:
    """
    The Movement class is responsible for analyzing the head movement of a subject in a video.

    Parameters:
        buffer_size (int)                   : The maximum number of frames in the buffer.
        store_signals (int)                 : Store the movement signals in a buffer arrays.

    """

    def __init__(self, buffer_size, store_signals=False, convergence_logger=None):
        self.buffer_size          = buffer_size
        self.signals              = MovementSignals(self.buffer_size) if store_signals else None
        self.features             = MovementFeatures()
        self.previous_coordinates = np.zeros(2)
        self.current_coordinates  = np.zeros(2)
        # === Modified for Convergence Check ===
        self.convergence_logger = convergence_logger

     # === Modified for Convergence Check (feature_name: str = None) ===
    def _update_feature_stats(self, current_values:tuple, current_minmax:tuple, new_value:float, buffer_count:int,  feature_name: str = None) -> tuple:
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
        # Check if the raw value is NaN
        if np.isnan(new_value):
            # If NaN, return the current statistics
            return current_values, current_minmax
        
        # Welford's algorithm for mean and M2
        updated_values = Welford_algorithm(buffer_count, current_values[0],
                                           current_values[1], new_value)

        # Update min/max
        updated_minmax = (min(current_minmax[0], new_value), 
                          max(current_minmax[1], new_value))

        # === Modified for Convergence Check ===
        if self.convergence_logger is not None and feature_name is not None:
            self.convergence_logger.log(feature_name, buffer_count, updated_values[0], updated_values[1], raw_value=new_value)

        return updated_values, updated_minmax
    
    def _get_current_coordinates(self, frame, landmarks, draw=False):
        """
        Get the nose landmark coordinates from the given landmarks.

        Parameters:
            frame     : The current video frame.
            landmarks : The facial landmarks detected in the frame.
            draw      : If True, draw a circle around the nose landmark on the frame.
        """
        x_pos = landmarks.part(27).x
        y_pos = landmarks.part(27).y
        self.current_coordinates = np.array([x_pos, y_pos])

        if draw:
            cv2.circle(
               frame, tuple(self.current_coordinates.astype(int)), 2, (0, 255, 0), -1
            )
            cv2.imshow("frame", frame)

    @staticmethod
    def _compute_euclidean_distance(point1, point2):
        """
        Compute the Euclidean distance between two points.

        Parameters:
            point1: A numpy array representing the first point.
            point2: A numpy array representing the second point.

        Returns
            The Euclidean distance between the two points.
        """
        return np.linalg.norm(point2 - point1)

    def _compute_velocity(self):
        """
        Compute the velocity and its components in x and y directions.

        Returns:
            A tuple containing the overall velocity, velocity_x, and velocity_y.
        """
        velocity = int(
            self._compute_euclidean_distance(
                self.previous_coordinates, self.current_coordinates
            )
        )
        velocity_x = self.current_coordinates[0] - self.previous_coordinates[0]
        velocity_y = self.current_coordinates[1] - self.previous_coordinates[1]

        self.features.velocity_instant = velocity

        return velocity, velocity_x, velocity_y

    def _update_movement_variables(self, frame_counter, velocities):
        """
        Update the movement signals with the current frame's velocity values.

        Parameters:
            frame_counter: The index of the current frame in the video.
        """
  
        velocity, velocity_x, velocity_y = velocities

        # Update the mean and min/max values for the velocities
        self.features.mean_velocities, self.features._velocities_minmax = self._update_feature_stats(
            self.features.mean_velocities, self.features._velocities_minmax, 
            velocity, frame_counter, feature_name="mean_velocities"
        )
        self.features.mean_velocities_x, self.features._velocities_minmax_x = self._update_feature_stats(
            self.features.mean_velocities_x, self.features._velocities_minmax_x, 
            velocity_x, frame_counter, feature_name="mean_velocities_x"
        )
        self.features.mean_velocities_y, self.features._velocities_minmax_y = self._update_feature_stats(
            self.features.mean_velocities_y, self.features._velocities_minmax_y, 
            velocity_y, frame_counter, feature_name="mean_velocities_y"
        )

        if self.signals is not None:
            frame_pointer = frame_counter % self.buffer_size
            self.signals.update_velocity(frame_pointer, velocity)
            self.signals.update_velocity_x(frame_pointer, velocity_x)
            self.signals.update_velocity_y(frame_pointer, velocity_y)


    def get_features(self, frame_counter=None):
        """
        Get the mean and standard deviation of the latest selected movement features.
        """
        N = frame_counter
        if N > 1:
            return {"mean_velocities": {"mean": round(self.features.mean_velocities[0],3),
                                        "sd": round(np.sqrt(self.features.mean_velocities[1]/N),3),
                                        "min": round(self.features._velocities_minmax[0],3),
                                        "max": round(self.features._velocities_minmax[1],3)},
                    "mean_velocities_x": {"mean": round(self.features.mean_velocities_x[0],3),
                                            "sd": round(np.sqrt(self.features.mean_velocities_x[1]/N),3),
                                            "min": round(self.features._velocities_minmax_x[0],3),
                                            "max": round(self.features._velocities_minmax_x[1],3)},
                    "mean_velocities_y": {"mean": round(self.features.mean_velocities_y[0],3),
                                            "sd": round(np.sqrt(self.features.mean_velocities_y[1]/N),3),
                                            "min": round(self.features._velocities_minmax_y[0],3),
                                            "max": round(self.features._velocities_minmax_y[1],3)}
                        }
        else:
            return {}

    def do_movement_analysis(self, frame, landmarks, frame_counter, ft_displayer):
        """
        Perform movement analysis on the given frame.

        Parameters:
            frame: A single frame from the video.
            landmarks: A set of facial landmarks detected in the frame.
            plot: A Plot object to visualize the movement data.
            video: A Video object containing frames and frame-related information.
        """
        
        self._get_current_coordinates(frame, landmarks, draw=False)

        if frame_counter > 0:
            velocities = self._compute_velocity()
            self._update_movement_variables(frame_counter, velocities)
            
        self.previous_coordinates = self.current_coordinates.copy()
        ft_displayer.update_movement_labels(self.features.velocity_instant)
    
    def is_stable(self, velocity_threshold=5.0):
        """
        Determine if the head movement is stable based on the current velocity

        Parameters:
            velocity_threshold: A threshold value for the velocity to consider the movement as stable.
        """
        return self.features.velocity_instant < velocity_threshold
