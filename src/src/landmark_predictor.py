"""
Filename: landmark_predictor.py
Author: Diogo Ramalho & João Monteiro
 
Copyright (C) 2023 Diogo Ramalho

This software is the property of Diogo Ramalho. Use, distribution, and modification of this code are exclusively permitted 
to individuals affiliated with the Institute of Systems and Robotics. All other use, distribution, or modification is 
prohibited without written permission from the author.

Unauthorized use, distribution, or modification of this software is a violation of applicable laws.
"""

import dlib
import cv2
import numpy as np

from OneEuroFilter import OneEuroFilter


class LandmarkPredictor:
    """
    Class that predicts facial landmarks using the dlib library.

    Attributes:
        predictor (dlib.shape_predictor): The shape predictor object used to predict landmarks.
        use_smoothing (bool): Flag to indicate whether to apply smoothing to the predicted landmarks.
    """

    def __init__(self, landmark_smoothing, freq=30, mincutoff=1e-5, beta=1e-1, dcutoff=1):
        self.predictor = self.init_landmark_predictor()
        self.landmark_smoothing = landmark_smoothing

        if landmark_smoothing:
            self.one_euro_filters = [
            {'x': OneEuroFilter(freq=freq,mincutoff=mincutoff,beta=beta,dcutoff=dcutoff),
             'y': OneEuroFilter(freq=freq,mincutoff=mincutoff,beta=beta,dcutoff=dcutoff)}
            for _ in range(68)]


    def init_landmark_predictor(self):
        """
        Initializes the shape predictor object using the "shape_predictor_68_face_landmarks.dat" file.

        Returns:
            The initialized shape predictor object (type: dlib.shape_predictor).
        """
        return dlib.shape_predictor("./src/static/shape_predictor_68_face_landmarks.dat")


    def predict_landmarks(self, frame_gray: np.ndarray, face: dlib.rectangle, t: float = 0.0):
        """
        Predicts the landmarks for the input face in the input frame.

        Parameters:
            frame (numpy.ndarray): The input frame, which can be an image or a video frame.
            face (dlib.rectangle): The face rectangle for which landmarks are to be predicted.

        Returns:
            landmarks (dlib.full_object_detection): The predicted landmarks for the input face.
        """
        
        raw_landmarks = self.predictor(frame_gray, face)
        if not self.landmark_smoothing:
            return raw_landmarks
        
        # If smoothing is enabled, apply OneEuroFilter to smooth the landmark coordinates
        smoothed_coords = []
        for j,lm in enumerate(raw_landmarks.parts()):
            one_euro_filter = self.one_euro_filters[j]
            smoothed_x = one_euro_filter['x'].filter(lm.x, t)
            smoothed_y = one_euro_filter['y'].filter(lm.y, t)
            smoothed_coords.append(dlib.point(int(smoothed_x), int(smoothed_y)))
        
        smoothed_landmarks = dlib.full_object_detection(face, smoothed_coords)
        return smoothed_landmarks


    def draw_landmarks(self, frame: np.ndarray, landmarks: dlib.full_object_detection):
        """
        Draws the predicted landmarks on the input frame.

        Parameters:
            frame (numpy.ndarray): The input frame, which can be an image or a video frame.
            landmarks (dlib.full_object_detection): The predicted landmarks for the input face.
        """
        
        for j in range(68):
            x, y = landmarks.part(j).x, landmarks.part(j).y
            cv2.circle(frame, (x, y), 1, (0, 255, 0), -1)