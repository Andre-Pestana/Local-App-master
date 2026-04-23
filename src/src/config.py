"""
Filename: config.py
Author: Susana Medeiros

Copyright (C) 2023 Diogo Ramalho

This software is the property of Diogo Ramalho. Use, distribution, and modification of this code are exclusively permitted 
to individuals affiliated with the Institute of Systems and Robotics. All other use, distribution, or modification is 
prohibited without written permission from the author.

Unauthorized use, distribution, or modification of this software is a violation of applicable laws.
"""

import os
from pathlib import Path
import logging

# global configurations, used in all python notebooks
BASE_DIR  = Path(__file__).resolve().parent
CACHE_DIR_SRC = "__pycache__"
CACHE_DIR_APP = "app/__pycache__"


# logs configs
# Silence root logger
root_logger = logging.getLogger()
root_logger.setLevel(logging.CRITICAL + 1)  # effectively disables it

# create project loggers
logger_main = logging.getLogger("main")
logger_process = logging.getLogger("process")

logger_main.setLevel(logging.DEBUG)
logger_process.setLevel(logging.DEBUG)

logger_main.propagate = False
logger_process.propagate = False

# Create separate handler for project loggers
formatter = logging.Formatter(
    '%(asctime)s | %(levelname)s | %(module)s:%(funcName)s:%(lineno)d \n%(message)s\n',
    datefmt='%Y-%m-%d %H:%M:%S'
)
ch_main = logging.StreamHandler()
ch_main.setFormatter(formatter)
logger_main.addHandler(ch_main)

ch_process = logging.StreamHandler()
ch_process.setFormatter(formatter)
logger_process.addHandler(ch_process)

def set_log_level(log_level):
    if log_level == "DEBUG":
        logger_process.setLevel(logging.DEBUG)
    elif log_level == "INFO":
        logger_process.setLevel(logging.INFO)
    elif log_level == "WARNING":
        logger_process.setLevel(logging.WARNING)
    elif log_level == "ERROR":
        logger_process.setLevel(logging.ERROR)
