"""
Filename: utils.py
Author: Susana Medeiros

Copyright (C) 2023 Diogo Ramalho

This software is the property of Diogo Ramalho. Use, distribution, and modification of this code are exclusively permitted 
to individuals affiliated with the Institute of Systems and Robotics. All other use, distribution, or modification is 
prohibited without written permission from the author.

Unauthorized use, distribution, or modification of this software is a violation of applicable laws.
"""

import numpy as np
import cv2
import gc
import ctypes
from typing import Union, Any, Dict

def predict_mean(previous_mean_value: Union[float, np.ndarray],
                 new_value: Union[float, np.ndarray],
                 sliding_window: int
                ) -> np.ndarray:
    """
    Streaming mean estimator using a sliding window.

    Args:
        previous_mean_value (float or np.ndarray): Previous mean value(s).
        new_value (float or np.ndarray): New incoming observation(s).
        sliding_window (int): Window size to weigh past vs new observations.

    Returns:
        np.ndarray: Updated mean value(s).
    """
    new  = np.asarray(new_value)
    prev = np.broadcast_to(previous_mean_value, new.shape)  # promote if needed
    
    prediction_constant = sliding_window / (sliding_window + 1)
    updated_mean = prediction_constant * prev + (1 - prediction_constant) * new
    return updated_mean


def predict_standard_deviation(previous_standard_deviation: Union[float, np.ndarray],
                               previous_mean_value: Union[float, np.ndarray],
                               new_value: Union[float, np.ndarray],
                               sliding_window: int
                              ) -> np.ndarray:
    """
    Streaming standard deviation estimator using a sliding window.

    Args:
        previous_standard_deviation (float or np.ndarray): Previous SD.
        previous_mean_value (float or np.ndarray): Previous mean value(s).
        new_value (float or np.ndarray): New observation(s).
        sliding_window (int): Window size to weigh past vs new observations.

    Returns:
        np.ndarray: Updated standard deviation value(s).
    """

    new       = np.asarray(new_value)
    prev_std  = np.broadcast_to(previous_standard_deviation, new.shape)
    prev_mean = np.broadcast_to(previous_mean_value, new.shape)
    
    prediction_constant = sliding_window / (sliding_window + 1)
    updated_std = np.sqrt(
        prediction_constant * prev_std**2
        + ((1 - prediction_constant**2) / 2) * (new - prev_mean) ** 2
    )
    return updated_std


def round_feature(feature_value: Any,
                  ndigits: int = 3,
                  scale_factor: float = 1.0
                 ) -> Any:
    """
    Convert a feature to a numeric type and round it.
    Handles int, float, np types, strings, and byte arrays (BLOBs).

    Args:
        feature_value: Input feature value.
        ndigits: Number of decimal places for rounding.
        scale_factor: Factor to scale the feature before rounding.

    Returns:
        Rounded numeric value or original value if conversion fails.
    """

    if isinstance(feature_value, (int,float, np.integer, np.floating, np.ndarray)):
        converted_feature_value = feature_value
    elif isinstance(feature_value, str):
        #Convert string
        try:
            converted_feature_value = float(feature_value)
        except Exception as e:
            return feature_value

    # Convert Bytes or bytearray (BLOB)
    elif isinstance(feature_value, (bytes, bytearray)):
        import struct
        try:
            # Try UTF-8 decode first (common case for b"12.34")
            converted_feature_value = float(feature_value.decode("utf-8"))
        except Exception:
            try:
                # Try interpreting as 4-byte float
                converted_feature_value =  struct.unpack("f", feature_value[:4])[0]
            except Exception:
                try:
                    # Try interpreting as 8-byte double
                    converted_feature_value = struct.unpack("d", feature_value[:8])[0]
                except Exception:
                    return "No Data"       
    if ndigits == 0:
        return int(np.round(converted_feature_value*scale_factor, ndigits))
    else:
        return np.round(converted_feature_value*scale_factor, ndigits)


def generate_n_order_curve(coefficients: np.ndarray,
                           size: int,
                           order: int
                          ) -> np.ndarray:
    """
    Generate a curve based on n-order autoregressive coefficients.

    Args:
        coefficients (np.ndarray): AR coefficients for the curve.
        size (int): Length of the output curve.
        order (int): AR order.

    Returns:
        np.ndarray: Generated curve of given size.
    """
    curve = np.zeros(size)
    curve[:order] = coefficients[order:]

    for i in range(order,size):
        for k in range(order):
            curve[i] += coefficients[k]*curve[i-(k+1)]
    
    return curve


def dict_to_manager_dict(dictionary: Dict, manager) -> Dict:
    """
    Recursively convert a nested dictionary into a multiprocessing manager dict.
    Lists and other values remain unchanged.

    Args:
        d (dict): Input nested dictionary.
        manager: Multiprocessing manager instance.

    Returns:
        manager.dict: Dictionary shared across processes.
    """

    result = manager.dict()
    for k, v in dictionary.items():
        if isinstance(v, dict):
            # recursively convert nested dict
            result[k] = dict_to_manager_dict(v, manager)
        else:
            # assign primitive types or lists as is
            result[k] = v
    return result


def cleanup_resources():
    """
    Safely clean up OpenCV and Python resources to prevent memory leaks.

    Steps:
        1. Terminate all active child processes.
        2. Destroy all OpenCV GUI windows.
        3. Force Python garbage collection.
        4. Optionally free memory at the OS level (Windows).
    """
    
    # 1. Kill all child processes still running
    import multiprocessing as mp
    for p in mp.active_children():
        p.terminate()

    # 2. Destroy all OpenCV windows
    try:
        cv2.destroyAllWindows()
        cv2.waitKey(1)  # small delay to flush GUI events
    except Exception:
        pass

    # 3. Force Python garbage collection
    gc.collect()

    # 4. Optionally free memory at OS level (Windows)
    try:
        ctypes.windll.kernel32.SetProcessWorkingSetSize(-1, -1, -1)
    except Exception:
        pass

    gc.collect()

