"""
Filename: acoustics.py
Author: João Monteiro

Copyright (C) 2025 João Monteiro

This software is the property of João Monteiro. 
All other use, distribution, or modification is prohibited without written permission from the author.

Unauthorized use, distribution, or modification of this software is a violation of applicable laws.
"""
import sys

#TODO: Check this import, it is failing
try:
    from parselmouth import praat
except ImportError as e:
    print(f"Could not import parselmouth: {e}")
    sys.exit(1)  # Stop the app with error code 1
import numpy as np



def Welford_algorithm(count: int, avg: float, m2: float, new_value:float) -> tuple:
    """
    Function to calculate the mean and m2 using the Welford's algorithm.

    Returns:
        tuple (floats): Tuple with the mean and m2 of the data.
    """

    if count == 1:
        avg = new_value
        m2 = 0
    else: 
        delta = new_value - avg
        avg += delta / count
        delta2 = new_value - avg
        m2 += delta * delta2
        # std = np.sqrt(m2 / (count - 1))
    return (avg, m2)


def measureJitter_Shimmer(sound, pointProcess) -> tuple:
    """
    Function to measure the jitter and shimmer of a sound using Praat functions.

    Parameters:
        sound (parselmouth.Sound)              : Praat object with a value array of floating point values between -1 and 1 and fixed samplying rate.
        pointProcess (parselmouth.PointProcess): Praat object with a list of times of glottal closure instants.
    
    Returns:
        tuple (floats): Tuple with the jitter and shimmer values.

    """

    localabsoluteJitter = praat.call(pointProcess, "Get jitter (local, absolute)", 0, 0, 0.0001, 0.02, 1.3)
    localdbShimmer      = praat.call([sound, pointProcess], "Get shimmer (local_dB)", 0, 0, 0.0001, 0.02, 1.3, 1.6)


    return (localabsoluteJitter, localdbShimmer)


def measureHNR(sound) -> float:
    """
    Function to measure the Harmonic-to-Noise Ratio (HNR) of a sound using Praat functions.

    Parameters:
        sound (parselmouth.Sound): Praat object with a value array of floating point values between -1 and 1 and fixed samplying rate.

    Returns:
        float: HNR value.
    """

    harmonicity = praat.call(sound, "To Harmonicity (cc)", 0.01, 75, 0.1, 1.0)
    hnr = praat.call(harmonicity, "Get mean", 0, 0)

    return hnr


def measureF0(sound, f0min: int, f0max: int, unit='Hertz') -> tuple:
    """
    Function to measure the Fundamental Frequency (F0) of a sound using Praat functions.

    Parameters:
        sound (parselmouth.Sound): Praat object with a value array of floating point values between -1 and 1 and fixed samplying rate.
        f0min (int)              : Minimum value for the period floor.
        f0max (int)              : Maximum value for the period ceiling.

    Returns:
        tuple (floats): Tuple with the mean and standard deviation of the F0 values.
    """

    pitch   = praat.call(sound, "To Pitch", 0.0, f0min, f0max) 
    meanF0  = praat.call(pitch, "Get mean", 0, 0, unit) 
    stdevF0 = praat.call(pitch, "Get standard deviation", 0 ,0, unit) 

    return meanF0, stdevF0

## The following functions where based on 2018 David R. Feinberg's https://doi.org/10.17605/OSF.IO/6DWR3 where Parselmouth Praat Scripts in Python are available ##
def measureExtra(sound,pointProcess) -> list:
    """
    Function to measure extra shimmer and jitter features of a sound using Praat functions.

    Parameters:
        sound (parselmouth.Sound)              : Praat object with a value array of floating point values between -1 and 1 and fixed samplying rate.
        pointProcess (parselmouth.PointProcess): Praat object with a list of times of glottal closure instants.

    Returns:
        list (floats): List with the extra shimmer and jitter
    """

    localJitter = praat.call(pointProcess, "Get jitter (local)", 0, 0, 0.0001, 0.02, 1.3) 
    rapJitter   = praat.call(pointProcess, "Get jitter (rap)", 0, 0, 0.0001, 0.02, 1.3) 
    ppq5Jitter  = praat.call(pointProcess, "Get jitter (ppq5)", 0, 0, 0.0001, 0.02, 1.3)
    ddpJitter   = praat.call(pointProcess, "Get jitter (ddp)", 0, 0, 0.0001, 0.02, 1.3)

    localShimmer = praat.call([sound, pointProcess], "Get shimmer (local)", 0, 0, 0.0001, 0.02, 1.3, 1.6)
    apq3Shimmer  = praat.call([sound, pointProcess], "Get shimmer (apq3)", 0, 0, 0.0001, 0.02, 1.3, 1.6)
    aqpq5Shimmer = praat.call([sound, pointProcess], "Get shimmer (apq5)", 0, 0, 0.0001, 0.02, 1.3, 1.6)
    apq11Shimmer = praat.call([sound, pointProcess], "Get shimmer (apq11)", 0, 0, 0.0001, 0.02, 1.3, 1.6)
    ddaShimmer   = praat.call([sound, pointProcess], "Get shimmer (dda)", 0, 0, 0.0001, 0.02, 1.3, 1.6)
    
    extra_list = [round(localJitter,5),round(rapJitter,5),round(ppq5Jitter,5),round(ddpJitter,5),
                  round(localShimmer,5),round(apq3Shimmer,5),round(aqpq5Shimmer,5),round(apq11Shimmer,5),round(ddaShimmer,5)]
    
    return extra_list 


# This function measures formants using Formant Position formula 
def measureFormants(sound, pointProcess) -> list:
    """
    Function to measure the three first formants of a sound using Praat functions.

    Parameters:
        sound (parselmouth.Sound)              : Praat object with a value array of floating point values between -1 and 1 and fixed samplying rate.
        pointProcess (parselmouth.PointProcess): Praat object with a list of times of glottal closure instants.

    Returns:
        list (floats): List with the three calculated formant means.

    """

    # Create a praat pitch object 
    formants  = praat.call(sound, "To Formant (burg)", 0.0025, 5, 5000, 0.025, 50)
    numPoints = praat.call(pointProcess, "Get number of points")
    times = [praat.call(pointProcess, "Get time from index", point) for point in range(1, numPoints + 1)]

    # Create formant lists
    f1_values = np.zeros(numPoints)
    f2_values = np.zeros(numPoints)
    f3_values = np.zeros(numPoints)

    # Get formant values at each time (glottal pulses)
    for i, t in enumerate(times):
        for formant_num in range(1, 4):
            value = praat.call(formants, "Get value at time", formant_num, t, 'Hertz', 'Linear')
            if formant_num == 1:
                f1_values[i] = value
            elif formant_num == 2:
                f2_values[i] = value
            else:
                f3_values[i] = value
    
    # Compute means
    formant_list = [
        round(np.nanmean(f1_values), 5),
        round(np.nanmean(f2_values), 5),
        round(np.nanmean(f3_values), 5)
    ]

    return formant_list


