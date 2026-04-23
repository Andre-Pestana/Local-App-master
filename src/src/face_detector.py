"""
Filename: face_detector.py
Author: Diogo Ramalho and João Monteiro

Copyright (C) 2023 Diogo Ramalho

This software is the property of Diogo Ramalho. Use, distribution, and modification of this code are exclusively permitted 
to individuals affiliated with the Institute of Systems and Robotics. All other use, distribution, or modification is 
prohibited without written permission from the author.

Unauthorized use, distribution, or modification of this software is a violation of applicable laws.
"""

import dlib
import cv2
from numpy import ndarray
from config import logger_process


class FaceDetector:
    """
    Class that detects faces using the dlib library with optional GPU acceleration.
    Attributes:
        detector: The face detector object used to detect faces.
        resize_factor (float): The factor by which the input frame is resized for detection.
        detector_type (str): Type of detector being used ("hog" or "cnn").
    
    Note: Resizing of 0.5 makes the maximum distance from the camera to the face to 1 meters.
    """

    def __init__(self, resize_factor: float = 0.5, use_gpu: bool = True):
        self.resize_factor = resize_factor
        self.use_gpu = use_gpu
    
        if self.use_gpu:
            try:
                # Try to load the CNN model 
                self.detector = dlib.cnn_face_detection_model_v1("./src/static/mmod_human_face_detector.dat")
                # Check if the detector is using GPU
                logger_process.debug("DLIB_USE_CUDA:", dlib.DLIB_USE_CUDA)
                self.detector_type = "cnn"
            except Exception as e:
                logger_process.debug(f"GPU detector initialization failed: {e}")
                logger_process.debug("Falling back to CPU HOG detector")
                self.detector = dlib.get_frontal_face_detector()
                self.detector_type = "hog"
        else:
            # Use CPU detector
            self.detector = dlib.get_frontal_face_detector()
            self.detector_type = "hog"

    def make_small(self, frame: ndarray) -> ndarray:
        """
        Resizes the input frame to a smaller size.

        Args:
            frame (numpy.ndarray) : The input frame.

        Returns:
            small_frame (numpy.ndarray): The resized frame.
        """

        small_frame = cv2.resize(frame, (0, 0), fx=self.resize_factor, fy=self.resize_factor)
        return small_frame

    def make_gray(self, frame: ndarray) -> ndarray:
        """
        Converts the input frame to grayscale.

        Args:
            frame (numpy.ndarray) : The input frame.

        Returns:
            gray (numpy.ndarray): The grayscale version of the input frame.
        """

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        return gray

    def detect_face(self, frame: ndarray) -> dlib.rectangles:
        """
        Detects faces in the input frame.
        Args:
            frame (numpy.ndarray): The input frame.
        Returns:
            faces (dlib.rectangles): A list of detected faces.
        """
        # Resize the frame for faster detection
        small_frame = self.make_small(frame)
        # Convert to grayscale
        small_frame_gray = self.make_gray(small_frame)
        
        if self.detector_type == "cnn":
            # CNN detector returns detections 
            detections = self.detector(small_frame_gray)
            
            # Convert to dlib.rectangles format for compatibility
            faces = [d.rect for d in detections]
            return dlib.rectangles(faces)
        else:
            # HOG detector returns rectangles directly
            faces = self.detector(small_frame_gray)
            return faces

    def exists_face(self, faces):
        """ 
        Checks if there are any detected faces.

        Args:
            faces (List[dlib.rectangle]): A list of detected faces.

        Returns:
            True if faces exist, False otherwise.
        """

        return bool(faces)

    def get_face(self, faces):
        """
        Returns the first detected face.

        Args:
            faces (List[dlib.rectangle]): A list of detected faces.

        Returns:
            face_original (dlib.rectangle object): The first detected face.
        """

        face          = faces[0]
        left          = int(face.left() / self.resize_factor)
        top           = int(face.top() / self.resize_factor)
        right         = int(face.right() / self.resize_factor)
        bottom        = int(face.bottom() / self.resize_factor)
        face_original = dlib.rectangle(left, top, right, bottom)
        return face_original

    def draw_face(self, frame: ndarray, face: dlib.rectangle):
        """
        Draws a rectangle around the detected/tracked face.

        Args:
            frame (numpy.ndarray): The input frame.
            face (dlib.rectangle): The detected/tracked face.
        """
        if face: 
            cv2.rectangle(frame, (face.left(), face.top()), (face.right(), face.bottom()), (0, 0, 255), 2)