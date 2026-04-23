"""
Filename: video_source.py
Author: Diogo Ramalho

Copyright (C) 2023 Diogo Ramalho

This software is the property of Diogo Ramalho. Use, distribution, and modification of this code are exclusively permitted 
to individuals affiliated with the Institute of Systems and Robotics. All other use, distribution, or modification is 
prohibited without written permission from the author.

Unauthorized use, distribution, or modification of this software is a violation of applicable laws.
"""

import cv2
import numpy as np
import mss
import time
from collections import deque
from config import logger_process
import pygetwindow as gw

class VideoSource:
    def __init__(self):
        pass

    def get_frames(self):
        raise NotImplementedError("Subclasses must implement this method.")


class FileVideoSource(VideoSource):
    """
    This class captures frames from a video file.
    The video file path is user defined and can be adjusted as needed.
    """
    def __init__(self, file_path=None, camera_index=0, screen_region=None):
        self.type = "video_file"
        self.file_path       = file_path
        self.cap             = cv2.VideoCapture(self.file_path)
        self.frame_shape     = self._init_frame_shape()
        self.fps             = self._init_fps()
        self.fps_resampled   = 30
        self.frames          = self._init_number_of_total_frames()
        self.max_frames      = self.fps_resampled*30
        self.timestamps      = deque(maxlen=self.max_frames)
        self.frame_counter   = 0
        self.last_frame_time = None
        self.actual_fps      = self.fps

    def _init_fps(self):
        return self.cap.get(cv2.CAP_PROP_FPS)

    def _init_number_of_total_frames(self):
        return int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))

    def _init_video_duration(self):
        return self.frames / self.fps

    def _init_frame_shape(self):
        width = self.cap.get(cv2.CAP_PROP_FRAME_WIDTH)
        height = self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
        return (width, height)

    def _update_timestamps(self):
        timestamp = self.cap.get(cv2.CAP_PROP_POS_MSEC)/1000
        self.timestamps.append(timestamp)
        current_time = time.time()
        if self.last_frame_time is not None:
            delta = current_time - self.last_frame_time
            if delta > 0:
                self.actual_fps = 1/(delta) # Processing time per frame
            delay_ms =  (1 / self.fps - delta)*1000
            if delay_ms > 0:
                wait_arg = max(1, int(delay_ms)) 
                cv2.waitKey(wait_arg)  # Try to account for real-time playback
        self.last_frame_time = time.time()
        

    def get_frames(self):
        while self.cap.isOpened():
            ret, frame = self.cap.read()
            if ret:
                self._update_timestamps()
                yield frame
            else:
                break
        self.cap.release()
    
    def get_current_duration(self):
        # Get the session duration from the last timestamp
        if len(self.timestamps) == 0:
            hours = 0
            minutes = 0
            final_seconds = 0
        else:
            hours, remainder_seconds = divmod(self.timestamps[-1], 3600)
            minutes, final_seconds = divmod(remainder_seconds, 60)
        return f"{int(hours):02d}:{int(minutes):02d}:{int(final_seconds):02d}"

    def close_cap(self):
        self.cap.release()


class ScreenCaptureVideoSource(VideoSource):
    """
    This class captures frames from a specified screen region.
    The screen region is user defined and can be adjusted as needed.
    """
    def __init__(self, file_path=None, camera_index=0, screen_region=None):
        self.type            = "screen_capture"
        self.sct             = mss.mss()
        self.screen_region   = screen_region
        self.frame_shape     = self._init_frame_shape() 
        self.fps             = 15
        self.fps_resampled   = 30
        self.max_frames      = self.fps_resampled*30 
        self.frame_counter   = 0
        self.last_frame_time = None
        self.timestamps      = deque(maxlen=self.max_frames)
        self.capture_flag    = True

    def _init_frame_shape(self):
        return (self.screen_region["width"], self.screen_region["height"])

    def _update_timestamps(self, start_time):
        current_time = time.time()
        if self.last_frame_time is not None:
            delta = current_time - self.last_frame_time
            self.fps = 1 / delta
        self.last_frame_time = current_time

        timestamp = current_time - start_time
        self.timestamps.append(timestamp)

    def get_frames(self):
        start_time = time.time()

        # Pre-allocate memory for the frame
        frame =  np.zeros((self.screen_region["height"], self.screen_region["width"], 4), dtype=np.uint8)
        
        while self.capture_flag:
            sct_img = self.sct.grab(self.screen_region)
            np.copyto(frame, np.array(sct_img, dtype=np.uint8))
            if frame is not None: 
                self._update_timestamps(start_time)
                yield frame
            else:
                logger_process.error("Failed to capture frame.")
    
    def get_current_duration(self):
        # Get the session duration from the last timestamp
        if len(self.timestamps) == 0:
            hours = 0
            minutes = 0
            final_seconds = 0
        else:
            hours, remainder_seconds = divmod(self.timestamps[-1], 3600)
            minutes, final_seconds = divmod(remainder_seconds, 60)
        return f"{int(hours):02d}:{int(minutes):02d}:{int(final_seconds):02d}"

    def close_cap(self):
        self.capture_flag = False
        self.sct.close()

class WindowCaptureVideoSource(VideoSource):
    """
    This class captures frames from a specific window by title.
    It uses pygetwindow to obtain the window's position and size,
    then passes that region to mss, just like ScreenCaptureVideoSource.
    """
    def __init__(self, window_title: str, refresh_region_each_frame: bool = False,
                 file_path=None, camera_index=0, screen_region=None):
        self.type                   = "window_capture"
        self.window_title           = window_title
        self.refresh_region_each_frame = refresh_region_each_frame

        self.sct                    = mss.mss()
        self.screen_region          = self._get_window_region()
        if self.screen_region is None:
            print("Entered error and ran screen region is None")
            raise RuntimeError(f"Window with title containing '{window_title}' not found.")

        self.frame_shape            = self._init_frame_shape()
        self.fps                    = 15
        self.fps_resampled          = 30
        self.max_frames             = self.fps_resampled * 30
        self.frame_counter          = 0
        self.last_frame_time        = None
        self.timestamps             = deque(maxlen=self.max_frames)
        self.capture_flag           = True

    def _get_window_region(self):
        print("Entered _get_window_region with title:", repr(self.window_title))
        if not self.window_title:
            logger_process.error("WindowCaptureVideoSource: window_title is empty or None.")
            return None

        all_windows = gw.getAllWindows()
        print("ALL WINDOWS CONSIDERED IN VIDEO SOURCE:")
        for w in all_windows:
            print(repr(w), '->', w.title)

        print("GET SPECIFIC WINDOWS WITH TITLE CONTAINING:", repr(self.window_title))
        windows = gw.getWindowsWithTitle(self.window_title)
        if not windows:
            return None

        win = windows[0]

        # If minimized, restore so content is drawn
        if win.isMinimized:
            win.restore()

        # Optionally bring it to front (may help with some apps)
        try:
            win.activate()
        except Exception:
            pass

        left, top = win.left, win.top
        width, height = win.width, win.height

        # mss expects dict: {"top": ..., "left": ..., "width": ..., "height": ...}
        return {
            "left":   int(left),
            "top":    int(top),
            "width":  int(width),
            "height": int(height),
        }

    def _init_frame_shape(self):
        return (self.screen_region["width"], self.screen_region["height"])

    def _update_timestamps(self, start_time):
        current_time = time.time()
        if self.last_frame_time is not None:
            delta = current_time - self.last_frame_time
            if delta > 0:
                self.fps = 1 / delta
        self.last_frame_time = current_time

        timestamp = current_time - start_time
        self.timestamps.append(timestamp)

    def get_frames(self):
        start_time = time.time()

        # Pre-allocate memory for the frame (BGRA, like ScreenCaptureVideoSource)
        frame = np.zeros(
            (self.screen_region["height"], self.screen_region["width"], 4),
            dtype=np.uint8,
        )

        while self.capture_flag:
            if self.refresh_region_each_frame:
                # Re-query window position/size (e.g., if user moves or resizes it)
                region = self._get_window_region()
                if region is not None:
                    self.screen_region = region

            sct_img = self.sct.grab(self.screen_region)
            np.copyto(frame, np.array(sct_img, dtype=np.uint8))

            if frame is not None:
                self._update_timestamps(start_time)
                yield frame
            else:
                logger_process.error("Failed to capture frame.")
                break

    def get_current_duration(self):
        if len(self.timestamps) == 0:
            hours = minutes = final_seconds = 0
        else:
            hours, remainder_seconds = divmod(self.timestamps[-1], 3600)
            minutes, final_seconds = divmod(remainder_seconds, 60)
        return f"{int(hours):02d}:{int(minutes):02d}:{int(final_seconds):02d}"

    def close_cap(self):
        self.capture_flag = False
        self.sct.close()


class CameraVideoSource(VideoSource):
    """
    This class captures frames from a camera.
    The camera index is user defined and can be adjusted as needed.
    """
    def __init__(self, file_path=None, camera_index=0, screen_region=None):
        self.type = "camera"
        self.cap  = cv2.VideoCapture(camera_index) 
        self.frame_shape     = self._set_frame_resolution()
        self.fps             = 15
        self.fps_resampled   = 30
        self.max_frames      = self.fps_resampled * 30 
        self.last_frame_time = None
        self.frame_counter   = 0
        self.timestamps      = deque(maxlen=self.max_frames)

    def _set_frame_resolution(self, width=640, height=480):
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        return (width, height)

    def _update_timestamps(self, start_time):
        current_time = time.time()
        if self.last_frame_time is not None:
            delta = current_time - self.last_frame_time
            self.fps = 1 / delta
        self.last_frame_time = current_time

        timestamp = current_time - start_time
        self.timestamps.append(timestamp)

    def get_frames(self):
        start_time = time.time()
        while self.cap.isOpened():
            ret, frame = self.cap.read()
            if ret:
                self._update_timestamps(start_time)
                yield frame
            else:
                break
        self.cap.release()
    
    def get_current_duration(self):
        # Get the session duration from the last timestamp
        if len(self.timestamps) == 0:
            hours = 0
            minutes = 0
            final_seconds = 0
        else:
            hours, remainder_seconds = divmod(self.timestamps[-1], 3600)
            minutes, final_seconds = divmod(remainder_seconds, 60)
        return f"{int(hours):02d}:{int(minutes):02d}:{int(final_seconds):02d}"

    def close_cap(self): 
        self.cap.release()


class VideoSourceFactory:
    @staticmethod
    def create_video_source(source_type:str, *args, **kwargs):
        if source_type == "screen_capture":
            return ScreenCaptureVideoSource(*args, **kwargs)
        elif source_type == "video_file":
            return FileVideoSource(*args, **kwargs)
        elif source_type == "camera":
            return CameraVideoSource(*args, **kwargs)
        elif source_type == "window_capture":
            return WindowCaptureVideoSource(*args, **kwargs)

        else:
            raise ValueError(f"Invalid source type: {source_type}")
