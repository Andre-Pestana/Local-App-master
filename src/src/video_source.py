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
import queue
import threading
from config import logger_process
import pygetwindow as gw
import time
import win32gui
import win32ui
import win32con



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

from windows_capture import WindowsCapture, Frame, InternalCaptureControl

class WindowCaptureVideoSource(VideoSource):
    """
    Captura os frames diretamente do buffer interno da janela pelo título,
    permitindo que a janela fique tapada por outras (background capture).
    Não usa mss nem coordenadas globais do ecrã.
    """
    def __init__(self, window_title: str, refresh_region_each_frame: bool = False,
                 file_path=None, camera_index=0, screen_region=None):
        self.type = "window_capture"
        self.window_title = window_title
        self.refresh_region_each_frame = refresh_region_each_frame

        # 1. Obter o identificador único (HWND) da janela ANTES de usar
        self.hwnd = self._get_window_hwnd()
        if not self.hwnd:
            logger_process.error(f"Janela contendo '{window_title}' não foi encontrada.")
            raise RuntimeError(f"Window with title containing '{window_title}' not found.")

        # 2. Obter dimensões internas da janela (Client Area) para saber o tamanho do Bitmap
        self.width, self.height = self._get_window_dimensions()

        # 3. Alocação PERSISTENTE de memória gráfica na inicialização (Ganho de FPS)
        self.hwnd_dc = win32gui.GetWindowDC(self.hwnd)
        self.mfc_dc = win32ui.CreateDCFromHandle(self.hwnd_dc)
        self.save_dc = self.mfc_dc.CreateCompatibleDC()

        self.bitmap = win32ui.CreateBitmap()
        self.bitmap.CreateCompatibleBitmap(self.mfc_dc, self.width, self.height)
        self.save_dc.SelectObject(self.bitmap)

        # 4. Inicialização de metadados da sessão
        self.frame_shape = (self.width, self.height)
        self.fps = 15
        self.fps_resampled = 30
        self.max_frames = self.fps_resampled * 30
        self.frame_counter = 0
        self.last_frame_time = None
        self.timestamps = deque(maxlen=self.max_frames)
        self.capture_flag = True

    def _get_window_hwnd(self):
        """Procura o HWND da janela cujo título contém a string alvo"""
        hwnd_target = []

        def callback(hwnd, extra):
            if win32gui.IsWindowVisible(hwnd):
                title = win32gui.GetWindowText(hwnd)
                if self.window_title.lower() in title.lower():
                    hwnd_target.append(hwnd)
            return True

        win32gui.EnumWindows(callback, None)
        
        if hwnd_target:
            win = hwnd_target[0]
            if win32gui.IsIconic(win):
                win32gui.ShowWindow(win, win32con.SW_RESTORE)
            return win
        return None

    def _get_window_dimensions(self):
        """Obtém o tamanho real da área útil da janela"""
        _, _, width, height = win32gui.GetClientRect(self.hwnd)
        return max(width, 1), max(height, 1)

    def _update_timestamps(self, start_time):
        current_time = time.time()
        if self.last_frame_time is not None:
            delta = current_time - self.last_frame_time
            if delta > 0:
                self.fps = 1 / delta
        self.last_frame_time = current_time

        timestamp = current_time - start_time
        self.timestamps.append(timestamp)

    def _capture_single_frame(self):
        import ctypes
        try:
            # Chama a função nativa diretamente usando os contextos pré-alocados no __init__
            user32 = ctypes.windll.user32
            result = user32.PrintWindow(self.hwnd, self.save_dc.GetSafeHdc(), 2)

            if result == 1:
                # Extrai os bits diretamente do bitmap persistente (Operação ultra-rápida na RAM)
                bmpinfo = self.bitmap.GetInfo()
                bmpstr = self.bitmap.GetBitmapBits(True)
                frame = np.frombuffer(bmpstr, dtype=np.uint8)
                frame.shape = (bmpinfo['bmHeight'], bmpinfo['bmWidth'], 4)
                return frame
            return None
        except Exception as e:
            logger_process.error(f"Erro na captura otimizada: {e}")
            return None

    def get_frames(self):
        start_time = time.time()

        while self.capture_flag:
            if self.refresh_region_each_frame:
                # Se houver redimensionamento, o buffer antigo do bitmap torna-se inválido!
                new_w, new_h = self._get_window_dimensions()
                if new_w != self.width or new_h != self.height:
                    self.width, self.height = new_w, new_h
                    # Realocar o tamanho do bitmap dinamicamente para evitar distorção de memória
                    self.bitmap.CreateCompatibleBitmap(self.mfc_dc, self.width, self.height)
                    self.save_dc.SelectObject(self.bitmap)

            frame = self._capture_single_frame()

            if frame is not None:
                self.frame_counter += 1
                self._update_timestamps(start_time)
                yield frame
            else:
                logger_process.error("Failed to capture frame from native buffer.")
                time.sleep(0.033)
                continue

    def get_current_duration(self):
        if len(self.timestamps) == 0:
            hours = minutes = final_seconds = 0
        else:
            hours, remainder_seconds = divmod(self.timestamps[-1], 3600)
            minutes, final_seconds = divmod(remainder_seconds, 60)
        return f"{int(hours):02d}:{int(minutes):02d}:{int(final_seconds):02d}"

    def close_cap(self):
        self.capture_flag = False
        try:
            win32gui.DeleteObject(self.bitmap.GetHandle())
            self.save_dc.DeleteDC()
            self.mfc_dc.DeleteDC()
            win32gui.ReleaseDC(self.hwnd, self.hwnd_dc)
            logger_process.debug("Recursos do buffer gráfico liberados com sucesso.")
        except Exception as e:
            logger_process.error(f"Erro ao libertar recursos de vídeo: {e}")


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
