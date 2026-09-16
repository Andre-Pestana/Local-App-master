"""
Filename: audio_processor.py
Author: João Monteiro

Copyright (C) 2024 João Monteiro

This software is the property of João Monteiro. 
All other use, distribution, or modification is prohibited without written permission from the author.

Unauthorized use, distribution, or modification of this software is a violation of applicable laws.
"""

import warnings
import numpy as np

import acoustics
import parselmouth

from audio_source import AudioSource
from config import logger_process

class AudioProcessor:
    """
    Class responsible for processing audio data by accessing buffer data from a AudioSource.

    Attributes:
        feature variables (tuple)          : Tuples with the mean and variance of the feature.
        feature minmax (tuple)             : Tuples with the min and max values of the feature.
        buffer_count (int)                 : Number of processed audio buffers.
    """

    def __init__(self,convergence_logger=None):
        """
        Initialize the audio processor.
        """
        # Variables for speech activity
        self.speech_activity = False
        
        # Variables for syllable nuclei features
        self.pauses                   = (0,0)
        self.pauses_minmax            = (float('inf'), float('-inf'))
        self.speech_rate              = (0,0)
        self.speech_rate_minmax       = (float('inf'), float('-inf'))
        self.articulation_rate        = (0,0)
        self.articulation_rate_minmax = (float('inf'), float('-inf'))

        # Variables for acoustic audio features
        self.buffer_count    = 0
        self.jitter          = (0,0)
        self.jitter_minmax   = (float('inf'), float('-inf'))
        self.shimmer         = (0,0)
        self.shimmer_minmax  = (float('inf'), float('-inf'))
        self.pitch           = (0,0)
        self.pitch_minmax    = (float('inf'), float('-inf'))
        self.pitch_sd        = (0,0)
        self.pitch_sd_minmax = (float('inf'), float('-inf'))
        self.hnr             = (0,0)
        self.hnr_minmax      = (float('inf'), float('-inf'))
        self.formant1        = (0,0)
        self.formant1_minmax = (float('inf'), float('-inf'))
        self.formant2        = (0,0)
        self.formant2_minmax = (float('inf'), float('-inf'))
        self.formant3        = (0,0)
        self.formant3_minmax = (float('inf'), float('-inf'))

        self.pauses_count = 0
        self.speech_rate_count = 0
        self.articulation_rate_count = 0
        self.jitter_count   = 0
        self.shimmer_count  = 0
        self.pitch_count    = 0
        self.pitch_sd_count = 0
        self.hnr_count      = 0
        self.formant1_count = 0
        self.formant2_count = 0
        self.formant3_count = 0

        # Feature dictionary
        self.feature_data = {}

        self.convergence_logger = convergence_logger
        # === Modified for Convergence Check (feature_name: str = None)===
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
            # Check if the raw value is NaN
            if np.isnan(new_value):
                # If NaN, return the current statistics
                return current_values, current_minmax, False
            
            # Welford's algorithm for mean and M2
            updated_values = acoustics.Welford_algorithm(buffer_count, current_values[0],
                                            current_values[1], new_value)

            # Update min/max
            updated_minmax = (min(current_minmax[0], new_value), 
                              max(current_minmax[1], new_value))

            if self.convergence_logger is not None and feature_name is not None:
                self.convergence_logger.log(feature_name, buffer_count, updated_values[0], updated_values[1], raw_value=new_value)
            return updated_values, updated_minmax, True
    
    def process_buffer(self, audio_source:AudioSource, speech_threshold:float = 0.6, 
                       prints:bool = False):
        """
            Process the audio buffer data and store the calculated features.

            Parameters:
                audio_source (AudioSource)          : Audio source object that provides the buffer data.
                plot_object_getter (function)       : Function that returns the audio plot object.
                ft_displayer (FeatureDisplayer)     : Feature displayer object.
                data_for_processing (numpy.ndarray) : Audio data for processing collected until this instance.
                activity_list (list)                : List of activity data until this instance.
        """

        # Create sound object from buffer data
        data_for_processing, activity_list = audio_source.stop_collecting()

        # Check if there is enough speech data to process
        self.speech_activity = np.mean(activity_list) > speech_threshold
        # logger_process.debug(f"DEBUG ÁUDIO: Atividade média={np.mean(activity_list):.4f} (Threshold={speech_threshold})")
        
        if not self.speech_activity:
            # Do not process the data if the audio segment doesn't contain enough speech
            # logger_process.debug(f"DEBUG ÁUDIO: Status Prints={prints}")
            if prints:
                logger_process.debug("* Not enough speech detected")
            return
        
        sound        = parselmouth.Sound(data_for_processing, audio_source.samplerate)
        pointProcess = parselmouth.praat.call(sound, "To PointProcess (periodic, cc)", 80, 300)

        # Call syllable nuclei script on the combined audio - Minimum 0.128s of data is required
        with warnings.catch_warnings():
            warnings.simplefilter("error")  # Turn warnings into errors
            try:
                output = parselmouth.praat.run_file(sound, 
                                                    './src/static/syllable_nuclei3.praat', '', 'None', -20, 2, 0.2, 'Praat Info window', 'OverWriteData', False, capture_output=True)[-1] 
            except Warning as w:
                logger_process.debug(f"* Not enough data to process: {str(w)}")
                return  # Exit the function 
        
        result = output.strip().split(',')[8:]
        if ' --undefined--' in result:
            logger_process.debug("* Undefined features detected")
            return  # Exit the function

        # Extract the values from the syllaable nuclei script output 
        values = [float(item) if '.' in item else int(item) for item in result]

        self.buffer_count += 1

        # Update syllable nuclei features
        pauses = (values[1]/values[2])*60 # Pauses per minute
        # === Modified for Convergence Check ===
        self.pauses, self.pauses_minmax, updated = (
            self._update_feature_stats(self.pauses, self.pauses_minmax, 
                                       pauses, self.pauses_count+1, feature_name="pauses")
                                       )
        if updated:
            self.pauses_count +=1

        # === Modified for Convergence Check ===
        self.speech_rate, self.speech_rate_minmax, updated = (
            self._update_feature_stats(self.speech_rate, self.speech_rate_minmax, 
                                       values[4], self.speech_rate_count + 1, feature_name="speech_rate")
                                       )
        if updated:
                self.speech_rate_count +=1

        # === Modified for Convergence Check ===
        self.articulation_rate, self.articulation_rate_minmax, updated = (
            self._update_feature_stats(self.articulation_rate, self.articulation_rate_minmax, 
                                       values[5], self.articulation_rate_count + 1, feature_name="articulation_rate")
                                       )
        if updated:
                self.articulation_rate_count +=1

        # Measure audio features
        js_data      = acoustics.measureJitter_Shimmer(sound, pointProcess)
        F0_data      = acoustics.measureF0(sound, 80, 300)
        hnr_data     = acoustics.measureHNR(sound)
        formant_list = acoustics.measureFormants(sound, pointProcess)

        # === Modified for Convergence Check ===
        # Update the feature stats
        self.jitter, self.jitter_minmax, updated = self._update_feature_stats(
            self.jitter, self.jitter_minmax, js_data[0], self.jitter_count + 1, feature_name="jitter"
            )
        if updated:
                self.jitter_count +=1
        # === Modified for Convergence Check ===
        self.shimmer, self.shimmer_minmax, updated = self._update_feature_stats(
            self.shimmer, self.shimmer_minmax, js_data[1], self.shimmer_count + 1, feature_name="shimmer"
            )
        if updated:
                self.shimmer_count +=1
        # === Modified for Convergence Check ===
        self.pitch, self.pitch_minmax, updated = self._update_feature_stats(
            self.pitch, self.pitch_minmax, F0_data[0], self.pitch_count + 1, feature_name="pitch"
            )
        if updated:
                self.pitch_count +=1
        # === Modified for Convergence Check ===
        self.pitch_sd, self.pitch_sd_minmax, updated = self._update_feature_stats(
            self.pitch_sd, self.pitch_sd_minmax, F0_data[1], self.pitch_sd_count +1, feature_name="pitch_sd" 
            )
        if updated:
                self.pitch_sd_count +=1
        # === Modified for Convergence Check ===
        self.hnr, self.hnr_minmax, updated = self._update_feature_stats(
            self.hnr, self.hnr_minmax, hnr_data, self.hnr_count +1, feature_name="hnr"
            )
        if updated:
                self.hnr_count +=1
        # === Modified for Convergence Check ===
        self.formant1, self.formant1_minmax, updated = self._update_feature_stats(
            self.formant1, self.formant1_minmax, formant_list[0], self.formant1_count + 1, feature_name="formant1"
            )
        if updated:
            self.formant1_count +=1
        # === Modified for Convergence Check ===
        self.formant2, self.formant2_minmax, updated = self._update_feature_stats(
            self.formant2, self.formant2_minmax, formant_list[1], self.formant2_count + 1, feature_name="formant2"
            )

        if updated:
                self.formant2_count +=1
        # === Modified for Convergence Check ===
        self.formant3, self.formant3_minmax, updated = self._update_feature_stats(
            self.formant3, self.formant3_minmax, formant_list[2], self.formant3_count + 1, feature_name="formant3"
            )
        if updated:
                self.formant3_count +=1


        feature_data = {
        'duration': values[2],
        'speech_rate': self.speech_rate[0],
        'pauses': self.pauses[0],
        'jitter': self.jitter[0],
        'shimmer': self.shimmer[0],
        'pitch': self.pitch[0],
        'pitch_sd': self.pitch_sd[0],
        'hnr': self.hnr[0],
        'formant1': self.formant1[0],
        'formant2': self.formant2[0],
        'formant3': self.formant3[0],

        # Raw values for research mode
        'pitch_raw': F0_data[0],       # Valor bruto de Pitch do buffer atual
        'pitch_sd_raw': F0_data[1],    # Desvio padrão bruto do buffer atual
        'jitter_raw': js_data[0],      # Jitter bruto do buffer atual
        'shimmer_raw': js_data[1],    # Shimmer bruto do buffer atual
        'hnr_raw': hnr_data
        }

        return feature_data
    
    def get_features(self):
        """
        Get the features of the audio processor.

        Returns:
            dict: Dictionary with the features of the audio processor.
        """
        
        N = self.buffer_count - 1
        if N > 1:
            return {
                'pauses': {"mean": self.pauses[0], "sd": np.sqrt(self.pauses[1]/N),
                                "min": self.pauses_minmax[0], "max": self.pauses_minmax[1]},
                'speech_rate': {"mean": self.speech_rate[0], "sd": np.sqrt(self.speech_rate[1]/N),
                                "min": self.speech_rate_minmax[0], "max": self.speech_rate_minmax[1]},
                'articulation_rate': {"mean": self.articulation_rate[0], "sd": np.sqrt(self.articulation_rate[1]/N),
                                    "min": self.articulation_rate_minmax[0], "max": self.articulation_rate_minmax[1]}, 
                'jitter': {"mean": self.jitter[0]*10**(6), "sd": np.sqrt(self.jitter[1]/N)*10**(6),
                        "min": self.jitter_minmax[0]*10**(6), "max": self.jitter_minmax[1]*10**(6)},
                'shimmer': {"mean": self.shimmer[0], "sd": np.sqrt(self.shimmer[1]/N),
                            "min": self.shimmer_minmax[0], "max": self.shimmer_minmax[1]},
                'pitch': {"mean": self.pitch[0], "sd": np.sqrt(self.pitch[1]/N),
                        "min": self.pitch_minmax[0], "max": self.pitch_minmax[1]},
                'pitch_sd': {"mean": self.pitch_sd[0], "sd": np.sqrt(self.pitch_sd[1]/N),
                            "min": self.pitch_sd_minmax[0], "max": self.pitch_sd_minmax[1]},
                'hnr': {"mean": self.hnr[0], "sd": np.sqrt(self.hnr[1]/N),
                        "min": self.hnr_minmax[0], "max": self.hnr_minmax[1]},
                'formant1': {"mean": self.formant1[0], "sd": np.sqrt(self.formant1[1]/N),
                            "min": self.formant1_minmax[0], "max": self.formant1_minmax[1]},
                'formant2': {"mean": self.formant2[0], "sd": np.sqrt(self.formant2[1]/N),
                            "min": self.formant2_minmax[0], "max": self.formant2_minmax[1]},
                'formant3': {"mean": self.formant3[0], "sd": np.sqrt(self.formant3[1]/N),
                            "min": self.formant3_minmax[0], "max": self.formant3_minmax[1]},
            }
        else:
            return {}
        
    def cleanUp(self, save_to_db:bool = False):
        """
        Clean up the audio processor if needed and return the features.

        Returns:
            dict: Dictionary with the features of the audio processor.
        """
        if save_to_db:
            self.feature_data = self.get_features()

        return self.feature_data 