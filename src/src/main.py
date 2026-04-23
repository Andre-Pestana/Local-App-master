"""
Filename: main.py
Authors: Diogo Ramalho & João Monteiro
Last Update: 2025-08-21, Susana Medeiros
Description: Main file for testing and research.

Copyright (C) 2025 João Monteiro

This software is the property of João Monteiro. Use, distribution, and modification of this code are exclusively permitted 
to individuals affiliated with the Institute of Systems and Robotics. All other use, distribution, or modification is 
prohibited without written permission from the author.

Unauthorized use, distribution, or modification of this software is a violation of applicable laws.
"""

# General Imports
import time
import sys
import traceback
import os
from PyQt5.QtWidgets import QDialog, QApplication, QMessageBox
from pathlib import Path
import multiprocessing as mp
import logging

# Get base directory and logger
from config import BASE_DIR, logger_main

#Local imports
from multi_processor import MultiModalProcessor
from utils import cleanup_resources

from config import BASE_DIR, CACHE_DIR_SRC, CACHE_DIR_APP, logger_main


#######################################################################
# Clear cache to avoid OOM errors
for filename in os.listdir(f"{BASE_DIR}/{CACHE_DIR_SRC}"):
    file_path = os.path.join(f"{BASE_DIR}/{CACHE_DIR_SRC}", filename)
    try:
        if os.path.isfile(file_path) or os.path.islink(file_path):
            os.unlink(file_path)  # remove file or symlink
        elif os.path.isdir(file_path):
            shutil.rmtree(file_path)  # remove subdirectory
    except Exception as e:
        logger_main.error(f"Could not delete {file_path}: {e}")

for filename in os.listdir(f"{BASE_DIR}/{CACHE_DIR_APP}"):
    file_path = os.path.join(f"{BASE_DIR}/{CACHE_DIR_APP}", filename)
    try:
        if os.path.isfile(file_path) or os.path.islink(file_path):
            os.unlink(file_path)  # remove file or symlink
        elif os.path.isdir(file_path):
            shutil.rmtree(file_path)  # remove subdirectory
    except Exception as e:
        logger_main.error(f"Could not delete {file_path}: {e}")
#######################################################################

def main():
    mp.freeze_support()

    ######################################################################################
    screen_region = {"top": 95, "left": 1055, "width": 760, "height": 430,}
    
    # List of video files to process
    #ll = {"1": "mp4", "2": "mp4","3": "mp4","4": "mp4","5": "mp4","6": "mp4","7": "mp4","8": "mp4","9": "mp4","10": "mp4"}
    ll =   {
            '1_0':'mov',
            '1_1':'mov',
            '2_0':'mov',
            '2_1':'mov',
            '3_0':'mov',
            '3_1':'mov',
            '5_0':'mov',
            '5_1':'mov',
            '7_0':'mp4',
            '7_1':'mp4',
            '8_0':'mp4',
            '8_1':'mp4',
            '9_0':'mp4',
            '9_1':'mp4',
            '11_0':'mp4',
            '11_1':'mp4',
            '15_0':'mp4',
            '15_1':'mp4',
            '17_0':'mp4',
            '17_1':'mp4',
            '18_0':'mov',
            '18_1':'mov',
            '19_0':'mov',
            '19_1':'mov',
            '20_0':'mp4',
            '20_1':'mp4',
            '24_0':'mp4',
            '24_1':'mp4',
            '27_0':'mov',
            '27_1':'mov',
            '28_0':'mov',
            '28_1':'mov',
            '40_0':'mp4',
            '40_1':'mp4',
            '23_0':'mp4',
            '23_1':'mp4',
            '14_0':'mp4',
            '14_1':'mp4',
            '22_0':'mov',
            '22_1':'mov',
            '30_0':'mp4',
            '30_1':'mp4',
            '41_0':'mp4',
            '41_1':'mov'
        }
    # ll = {
    #     "1": "avi",
    #     "9": "avi",
    #     "11": "avi",
    #     "12": "avi",
    #     "13": "avi",
    #     "14": "avi",
    #     "15": "avi",
    #     "16": "avi",
    #     "17": "avi",
    #     "22": "avi",
    #     "25": "avi",
    #     "26": "avi",
    #     "30": "avi",
    #     "31": "avi",
    #     "33": "avi",
    #     "34": "avi",
    #     "35": "avi",
    #     "36": "avi",
    #     "37": "avi",
    #     "38": "avi",
    #     "39": "avi",
    #     "40": "avi",
    #     "42": "avi",
    #     "43": "avi",
    #     "48": "avi",
    #     "49": "avi"
    #       }

    #Update Path
    video_files = {i: f"C:/Users/susan/OneDrive - Universidade de Lisboa/04. Datasets/UTA Real-Life Drowsiness Dataset/Videos/{i}.{extension}" for i, extension in ll.items()}
    #video_files = {i: f"C:/Users/susan/OneDrive - Universidade de Lisboa/03. NewVideos/Cut20s/video{i}.{extension}" for i, extension in ll.items()}
    #video_files = {i: f"C:/Users/susan/OneDrive - Universidade de Lisboa/01. Onboarding/signals/videos/subject_{i}.{extension}" for i, extension in ll.items()}
    # ######################################################################################
    
    # Create a QApplication once for all videos
    app = QApplication(sys.argv)
    
    cleanup_resources()

    for video_id, video_file in video_files.items():
        logger_main.debug(f"Processing video: {os.path.basename(video_file)}")
        subject_data = {
            "name": "Test Subject",
            "subject_id": video_id,
            #"groundtruth_files": {"blink": f"C:/Users/susan/OneDrive - Universidade de Lisboa/03. NewVideos/GroundTruth/video{video_id}.txt"}
            "groundtruth_files": {"blink": f"C:/Users/susan/OneDrive - Universidade de Lisboa/04. Datasets/UTA Real-Life Drowsiness Dataset/Groundtruth/{video_id}.txt"}
            #"groundtruth_files": {"blink": f"C:/Users/susan/OneDrive - Universidade de Lisboa/01. Onboarding/signals/groundtruth/subject{video_id}_blink_groundtruth.txt"}
        }

        # Create a VideoProcessor for each video
        Processor = MultiModalProcessor(app,
                                        subject_data = subject_data,
                                        save_to_db = False,
                                        research_mode = True,
                                        save_plots = False,
                                        research_interval = 3600, #default 15 (seconds)
                                        research_filepath = f"{BASE_DIR}/data/research/BugFixAmplitude_UTA.csv")
        
        # Configure the features to study by setting each flag
        Processor.setup_video_processor(
            video_source_type = 'video_file',
            file_path = video_file,
            screen_region = screen_region,
            camera_index = 0,
            show_video = False,
            analyze_blink = True,
            analyze_hrv = False,
            analyze_movement = False,
            print_results = False,
            file = video_id)
        
        # Process the current video
        Processor.start_processing()
        
        # Clean up resources after each video
        time.sleep(1)  # Short pause between videos    

        # Kill all child processes
        for p in mp.active_children():
            p.terminate()

    logger_main.debug("All videos processed successfully.")

if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        logger_main.error(f"An error occurred: {e}")
        traceback.print_exc()
        QMessageBox.critical(None, "Error", f"An error occurred: {e}")
        # Kill all child processes
        for p in mp.active_children():
            p.terminate()
        sys.exit(1)

# Terminal command for executable creation:
#pyinstaller --collect-data=spectrum --collect-data=nolds --icon=meeting_icon2.ico --onefile -w src/main.py 
#pyinstaller seems to need the folder to be excluded from the windows virus check - https://stackoverflow.com/questions/77239487/win32ctypes-pywin32-pywintypes-error-when-using-pyinstaller-in-vs-code-possib
