"""
Filename: features.py
Author: Diogo Ramalho

Copyright (C) 2023 Diogo Ramalho

This software is the property of Diogo Ramalho. Use, distribution, and modification of this code are exclusively permitted 
to individuals affiliated with the Institute of Systems and Robotics. All other use, distribution, or modification is 
prohibited without written permission from the author.

Unauthorized use, distribution, or modification of this software is a violation of applicable laws.
"""

from time import time
from utils import round_feature
from PyQt5 import QtChart, QtGui, QtWidgets
from config import logger_main
import numpy as np


class FeaturesDisplayer:
    def __init__(self, ui):
        logger_main.debug("FeaturesDisplayer.__init__ entered")
        self.ui = ui
        try:
            logger_main.debug("Initializing FeaturesDisplayer UI...")
            self.create_lf_hf_chart()
            logger_main.debug("FeaturesDisplayer UI init completed")
        except Exception as e:
            logger_main.error(f"Exception inside FeaturesDisplayer.__init__: {e}", exc_info=True)
            raise
        logger_main.debug("FeaturesDisplayer.__init__ finished")
        

    def update_hrv_labels(self, features):
        self.ui.bpm_label.setLeaveText(f'{int(round(features["hr"]))} bpm')
        self.ui.sdnn_label.setLeaveText(f'{int(round(features["sdnn"]))} ms')
        self.ui.rmssd_label.setLeaveText(f'{int(round(features["rmssd"]))} ms')

        self.update_lf_hf_chart(features)

    def update_movement_labels(self, velocity):
        self.ui.velocity_label.setLeaveText(f"{int(round(velocity))} px/frame")

    def update_blink_labels(self, blink_rate):
        if not isinstance(blink_rate, str):
            self.ui.blink_rate_label.setLeaveText(f"{round_feature(blink_rate,0)} blinks/min") 

    def update_video_labels(self, time, fps):
        self.ui.time_label.setText(f"Time: {time}")
        self.ui.fps_label.setText(f"FPS: {fps}")
    
    def update_audio_labels(self, features): 
        self.ui.jitter_label.setLeaveText(f'{round(features["jitter"]*10**(6),1)} μs')
        self.ui.shimmer_label.setLeaveText(f'{round(features["shimmer"],1)} dB')
        self.ui.pitch_label.setLeaveText(f'{int(round(features["pitch"]))} ± {int(round(features["pitch_sd"]))} Hz')
        self.ui.spm_label.setLeaveText(f'{int(round(features["speech_rate"]*60))} spm')
        self.ui.pauses_label.setLeaveText(f'{round(features["pauses"],1)} pauses/min')
        self.ui.hnr_label.setLeaveText(f'{round(features["hnr"],1)} dB')
        self.ui.formant1_label.setLeaveText(f'{int(round(features["formant1"]))} Hz')
        self.ui.formant2_label.setLeaveText(f'{int(round(features["formant2"]))} Hz')
        self.ui.formant3_label.setLeaveText(f'{int(round(features["formant3"]))} Hz')

        # Update the RTF label
        self.ui.rtf_label.setText(f"RTF {round(features['rtf'],1)}")

    def update_lf_hf_chart(self, features):
        hf = features["hf"]
        lf = features["lf"]

        if not (np.isfinite(hf) and np.isfinite(lf)):
            return

        if hf != 0:
            self.series.clear()

            slice_hf = QtChart.QPieSlice()
            slice_hf = self.series.append(f"HF {int(round(hf))}%", hf)
            slice_hf.setLabelVisible()

            slice_lf = QtChart.QPieSlice()
            slice_lf = self.series.append(f"LF {int(round(lf))}%", lf)
            slice_lf.setLabelVisible()

    def create_lf_hf_chart(self):
        logger_main.debug("create_lf_hf_chart entered")
        try:
            logger_main.debug("Creating LF/HF chart...")
            self.series = QtChart.QPieSeries()
            self.series.setHoleSize(0.3)

            logger_main.debug("Adding initial slices to LF/HF chart...")
            slice_hf = QtChart.QPieSlice()
            slice_hf = self.series.append("HF 100%", 100)
            # slice_hf.setLabelVisible()

            logger_main.debug("Adding another LF slice to LF/HF chart...")
            slice_lf = QtChart.QPieSlice()
            slice_lf = self.series.append("LF 0%", 0)
            # slice_lf.setLabelVisible()

            logger_main.debug("Setting up LF/HF chart view...")
            logger_main.debug("Creating QChart...")
            logger_main.debug(f"QtChart module: {QtChart}")
            logger_main.debug(f"Has QChart: {hasattr(QtChart, 'QChart')}")
            self.chart = QtChart.QChart()

            logger_main.debug("Hiding legend...")
            self.chart.legend().hide()

            logger_main.debug("Adding series to chart...")
            self.chart.addSeries(self.series)
            # chart.setAnimationOptions(QtChart.QChart.SeriesAnimations)

            logger_main.debug("Finalizing LF/HF chart view setup...")
            self.ui.chart_view = QtChart.QChartView(self.chart)
            self.ui.chart_view.setRenderHint(QtGui.QPainter.Antialiasing)

            logger_main.debug("Setting size policy for LF/HF chart view...")
            size_policy = QtWidgets.QSizePolicy(
                QtWidgets.QSizePolicy.Preferred, QtWidgets.QSizePolicy.Preferred
            )
            logger_main.debug("Setting height for width for LF/HF chart view size policy...")
            size_policy.setHeightForWidth(self.chart.sizePolicy().hasHeightForWidth())
            self.ui.chart_view.setSizePolicy(size_policy)

            logger_main.debug("Adding LF/HF chart view to layout...")
            self.ui.lf_hf_cont.addWidget(self.ui.chart_view)
        
            logger_main.debug("create_lf_hf_chart finished")
        except Exception as e:
            logger_main.error(f"Exception inside create_lf_hf_chart: {e}", exc_info=True)
            raise
        
