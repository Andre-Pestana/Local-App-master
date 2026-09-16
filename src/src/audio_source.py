"""
Filename: audio_source.py
Author: João Monteiro, André Pestana

Copyright (C) 2025 João Monteiro

This software is the property of João Monteiro.
All other use, distribution, or modification is prohibited without written permission from the author.

Unauthorized use, distribution, or modification of this software is a violation of applicable laws.
"""
import os, sys
import torch
import subprocess
import numpy as np
import sounddevice as sd

import threading
import queue

# Set cache directory for torch hub
if getattr(sys, 'frozen', False):
    # Running in PyInstaller bundle
    base_path = sys._MEIPASS
    torch_hub_dir = os.path.join(base_path, 'src', 'static', 'silero-vad')
else:
    # Running normally
    base_path = os.path.dirname(__file__)
    torch_hub_dir = './src/static/silero-vad'
    
# Set number of threads for PyTorch
torch.set_num_threads(1)

class AudioSource:
    def __init__(self):
        pass

    def _get_chunks(self):
        raise NotImplementedError("Subclasses must implement this method.")


class MicrophoneAudioSource(AudioSource):
    """
    Class that streams audio from a file, saves it in chunks, and performs VAD. 

    Attributes:
        indata (numpy.ndarray)    : The most recent chunk of audio data.
        collect (bool)            : Flag indicating whether to collect and store audio data.
        buffer (list)             : A list that holds the collected audio data in a flattened format.
        activity_list (list)      : Stores VAD results (1 = speech, 0 = no speech).

    """

    def __init__(self, index:int, format:str, channels:int, samplerate:int, frames_per_buffer:int, filename:str = None):
        """ 
        Initialize an audio stream object.

        Parameters:
            index (int)             : Audio input device index.
            format (string)         : Data format('int16' vs 'float32').
            channels (int)          : Number of audio channels(mono vs stereo).
            samplerate (int)        : Sampling rate in Hertz.
            frames_per_buffer (int) : Number of frames per buffer.
        """

        self.samplerate    = samplerate
        print(f"Initializing MicrophoneAudioSource with samplerate: {samplerate}, channels: {channels}, format: {format}, frames_per_buffer: {frames_per_buffer}, device index: {index}")
        self.buffer        = []
        self.activity_list = []
        self.collect       = False

        # Buffer to hold all frames for the current session (used for saving to file) and testing purposes
        self.all_session_frames = []
        self.format_str = format 

        # Load the VAD model
        self.vad_model, _ = torch.hub.load(repo_or_dir="snakers4/silero-vad",
                                            model="silero_vad",
                                            verbose=False,
                                            onnx=True,
                                            trust_repo=True)

        # Create a simple thread-safe queue for audio chunks
        self.vad_queue = queue.Queue()
        
        # Start VAD processing thread
        self.vad_running = False
        self.vad_thread  = None

        self.stream = sd.InputStream(device=index,
                                channels=channels,
                                samplerate=samplerate,
                                blocksize=frames_per_buffer,
                                dtype=format,
                                callback=self._get_chunks)
    
    def _get_chunks(self, indata: np.ndarray, frames: int, time: float, status: sd.CallbackFlags):
        """ Callback function that collects audio data from the input stream. """

        if self.collect:
            # Flatten the audio data and store it in the buffer
            audio_chunk = indata.copy().flatten()
            self.buffer.extend(audio_chunk)
                
            # Store the entire session frames for testing purposes
            # [NOTE] If you dont want to store the entire session, you can comment this line out
            #self.all_session_frames.append(audio_chunk)

            # Queue chunk for VAD processing 
            self.vad_queue.put(audio_chunk.copy())

    def _process_vad(self):
        """ Process VAD in a separate thread. """

        while self.vad_running:
            try:
                # Get a chunk from the queue with timeout
                audio_chunk = self.vad_queue.get(timeout=0.1)

                # Perform VAD analysis and store the activity data if VAD is active
                with torch.no_grad():
                    tensor = torch.from_numpy(audio_chunk).float()
                    if len(tensor.shape) == 1: # Add batch dimension if needed
                        tensor = tensor.unsqueeze(0)  
                
                    vad_prob = self.vad_model(tensor, self.samplerate).item()
                speech_active = vad_prob > 0.4  # Threshold for speech activity
                self.activity_list.append(1 if speech_active else 0)

                self.vad_queue.task_done()

            except queue.Empty:
                pass

    def start_collecting(self):
        """Start audio stream, vad and collect buffer data."""
        self.collect = True

        if not self.stream.active:
            self.stream.start()

        if not self.vad_running:
            self.vad_running = True
            self.vad_thread = threading.Thread(target=self._process_vad, daemon=True)
            self.vad_thread.start()

    def stop_collecting(self):
        """ 
        Stop collecting audio data and return the collected data and clear the buffer.

        Returns:
            buffer_data (numpy.ndarray)   : The collected audio data.
            activity_data (numpy.ndarray) : The activity data for each chunck in relation to speech.
        """

        buffer_data = np.array(self.buffer)
        self.buffer.clear()

        # Return the activity data and clear the activity list only if VAD is active
        activity_data = np.array(self.activity_list)
        self.activity_list.clear() 
        
        return buffer_data, activity_data

    def get_all_recorded_data(self):
        """ Retorna todos os bytes de áudio acumulados ao longo de toda a sessão """
        if not self.all_session_frames:
            return b""
        
        # Concatenate all frames into a single array
        full_signal = np.concatenate(self.all_session_frames)
        
        # Convert to int16 if captured in float32
        if self.format_str == 'float32':
            int16_signal = (full_signal * 32767.0).astype(np.int16)
            return int16_signal.tobytes()
        
        # Se já for int16, basta extrair os bytes diretamente
        return full_signal.tobytes()

    def close_stream(self):
        """Terminate the audio stream."""

        self.collect = False
        self.vad_running = False

        # End audio stream
        if self.stream.active:
            self.stream.stop()  # Stop audio stream
            self.stream.close()  # Shutdown audio stream

        # Stop VAD processing thread - wait for it to finish
        if self.vad_thread:
            self.vad_queue.join()
            self.vad_thread.join()  

class FileAudioSource(AudioSource):
    """
    Class that streams audio from a file, saves it in chunks, and performs VAD.

    Attributes:
        buffer (list)          : Stores collected audio data.
        activity_list (list)   : Stores VAD results (1 = speech, 0 = no speech).
        samplerate (int)       : Audio sample rate.
        collect (bool)         : Flag to control data collection.
        dtype (numpy.dtype)    : Data type of the audio samples.
        bufsize (int)          : Size of the audio buffer in bytes.
        channels (int)         : Number of audio channels.
    """

    def __init__(self, filename:str, format:str, channels:int, samplerate:int, frames_per_buffer:int, index:int = None):
        """ 
        Initialize an audio stream object.

        Parameters:
            filename (string)       : Path to the audio file.
            format (string)         : Data format('int16' vs 'float32').
            channels (int)          : Number of audio channels(mono vs stereo).
            samplerate (int)        : Sampling rate in Hertz.
            frames_per_buffer (int) : Number of frames per buffer.
        """

        self.samplerate    = samplerate
        self.buffer        = []
        self.activity_list = []
        self.collect       = False 
        self.channels      = channels

        self.eof = False

        fformat = 'f32le' if format == 'float32' else 's16le'           # Setting ffmpeg format based on input format - defaulting to little-endian
        self.dtype = np.float32 if format == 'float32' else np.int16    # Setting numpy data type based on input format 
        bytes_per_sample = np.dtype(format).itemsize                    # Size of one sample in bytes
        self.bufsize = frames_per_buffer * channels * bytes_per_sample  # Buffer size in bytes

        # Load Silero VAD model
        self.vad_model, _ = torch.hub.load(repo_or_dir="snakers4/silero-vad",
                                           model="silero_vad",
                                           force_reload=False,
                                           verbose=False,
                                           onnx=True,
                                           trust_repo=True) 
        
        # Create a simple thread-safe queue for audio chunks
        self.vad_queue = queue.Queue()
        
        # Start VAD processing thread
        self.vad_running = False
        self.vad_thread  = None

        # Start FFmpeg process to read audio from file
        self.process = subprocess.Popen([
            "ffmpeg", "-i", filename,
            "-vn",  # Disable video stream
            "-f", str(fformat),  
            "-ar", str(samplerate),  
            "-ac", str(channels),  
            "pipe:1"  # Output to stdout (pipe)
        ], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, bufsize=self.bufsize) 

        # Start audio playback stream
        self.stream = sd.OutputStream(samplerate=samplerate,
                                      channels=channels,
                                      dtype=format,
                                      blocksize=frames_per_buffer,
                                      callback=self._get_chunks)

    
    def set_transcription_callback(self, callback):
        """Set callback for real-time transcription"""
        self.transcription_callback = callback

    def _get_chunks(self, outdata: np.ndarray, frames: int, time: float, status: sd.CallbackFlags):
        """ Audio processing callback function. """

        data = self.process.stdout.read(self.bufsize)  # Read raw PCM bytes
        
        if not data:
            outdata.fill(0)  # Fill output buffer with zeros if no data is read 
            self.collect = False
            self.eof = True # Set end-of-file flag
            self.close_stream()  # Close the stream and FFmpeg process

            return

        # Convert ffmpeg output to numpy array
        audio_chunk = np.frombuffer(data, dtype=self.dtype)  
        
        # Check if the audio chunk length matches the expected size
        expected_samples = frames * self.channels
        if len(audio_chunk) < expected_samples:
            # Add zeros to the end of the chunk to match the expected size
            padding = np.zeros(expected_samples - len(audio_chunk), dtype=self.dtype)
            audio_chunk = np.concatenate((audio_chunk, padding))
        elif len(audio_chunk) > expected_samples:
            # Trim the chunk to match the expected size
            audio_chunk = audio_chunk[:expected_samples]

        # Output audio for playback - reshape to match the number of channels
        outdata[:] = audio_chunk.reshape(-1, self.channels)
        
        if self.collect:
            # Store the audio data in the buffer
            self.buffer.extend(audio_chunk.flatten())  
            
            # Queue chunk for VAD processing 
            self.vad_queue.put(audio_chunk.copy())


    def _process_vad(self):
        """ Process VAD in a separate thread. """

        while self.vad_running:
            try:
                # Get a chunk from the queue with timeout
                audio_chunk = self.vad_queue.get(timeout=0.1)

                # Perform VAD analysis and store the activity data if VAD is active
                with torch.no_grad():
                    tensor = torch.from_numpy(audio_chunk).float()
                    if len(tensor.shape) == 1: # Add batch dimension if needed
                        tensor = tensor.unsqueeze(0)  
                
                    vad_prob = self.vad_model(tensor, self.samplerate).item()
                speech_active = vad_prob > 0.4  # Threshold for speech activity
                self.activity_list.append(1 if speech_active else 0)

                self.vad_queue.task_done()

            except queue.Empty:
                pass

    def start_collecting(self):
        """Start audio playback, vad and collect buffer data."""
        self.collect = True
        
        if not self.stream.active:
            self.stream.start()

        if not self.vad_running:
            self.vad_running = True
            self.vad_thread = threading.Thread(target=self._process_vad, daemon=True)
            self.vad_thread.start()

    def stop_collecting(self):
        """ 
        Stop collecting audio data and return the collected data and clear the buffer.

        Returns:
            buffer_data (numpy.ndarray)   : The collected audio data.
            activity_data (numpy.ndarray) : The activity data for each chunck in relation to speech.
        """
    
        buffer_data = np.array(self.buffer)
        self.buffer.clear()
        
        activity_data = np.array(self.activity_list)
        self.activity_list.clear()

        return buffer_data, activity_data

    def close_stream(self):
        """ Stop the stream and close FFmpeg. """

        self.collect = False
        self.vad_running = False 
        
        # End FFmpeg process 
        self.process.terminate() # Terminate FFmpeg process
        try:
            self.process.wait(timeout=2)      # Wait for process to end
        except subprocess.TimeoutExpired:
            self.process.kill()               # Force kill if it doesn't terminate

        # End audio playback
        if self.stream.active:
            self.stream.stop()  # Stop audio playback
            self.stream.close() # Shutdown audio

        # Stop VAD processing thread - wait for it to finish
        if self.vad_thread:
            self.vad_queue.join()
            self.vad_thread.join()  

class AudioSourceFactory:
    @staticmethod
    def create_audio_source(source_type, *args, **kwargs):
        if source_type == "screen_capture" or source_type == "camera" or source_type == "window_capture":
            return MicrophoneAudioSource(*args, **kwargs)
        elif source_type == "video_file":
            return FileAudioSource(*args, **kwargs)
        else:
            raise ValueError(f"Invalid source type: {source_type}")
