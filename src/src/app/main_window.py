"""
Filename: main_window.py
Author: Diogo Ramalho

Copyright (C) 2023 Diogo Ramalho

This software is the property of Diogo Ramalho. Use, distribution, and modification of this code are exclusively permitted
to individuals affiliated with the Institute of Systems and Robotics. All other use, distribution, or modification is
prohibited without written permission from the author.

Unauthorized use, distribution, or modification of this software is a violation of applicable laws.
"""

# Import external modules
import os
import sqlite3
from PyQt5 import QtWidgets

# Import local modules
import acoustics
from app.ui_interface import *
import app.features as ft
from utils import round_feature
from config import logger_process, logger_main


class MainWindow(QtWidgets.QMainWindow):
    def __init__(self, subject_data, parent=None):
        logger_main.debug("MainWindow.__init__ entered")
        super().__init__(parent)
        self.ui = Ui_MainWindow()
        self.ui.setupUi(self)

        logger_main.debug(f"subject_data received: {subject_data}")
        self.subject_data = subject_data

        try:
            logger_main.debug("Creating FeaturesDisplayer...")
            self.ft_displayer = ft.FeaturesDisplayer(self.ui)
            logger_main.debug("FeaturesDisplayer created.")

            logger_main.debug("Calling FillHoverLabels...")
            self.FillHoverLabels()
            logger_main.debug("FillHoverLabels finished.")
        except Exception as e:
            logger_main.error(f"Exception inside MainWindow.__init__: {e}", exc_info=True)
            raise
        logger_main.debug("MainWindow.__init__ finished")

    def FillHoverLabels(self):
        '''Fill hover labels with data from the last recorded session of the subject.'''

        db_path = './src/static/biomarkers.db'

        conn = None
        try:
            conn = sqlite3.connect(db_path)
            cursor = conn.cursor()

            subject_id = self.subject_data.get('subject_id',-1)

            # Get session_id based on subject_id and the highest subject_session_nr
            cursor.execute(
                "\
                SELECT session_id, subject_session_nr\
                FROM sessions\
                WHERE subject_id = ?\
                AND subject_session_nr = (SELECT MAX(subject_session_nr) FROM sessions WHERE subject_id = ?)\
                ",
                (subject_id, subject_id)
            )
            session_id, subject_session_nr = cursor.fetchone() or (None, None)

            if not session_id or not subject_session_nr:
                logger_process.info(f"No session found for subject_id {subject_id}.")
                return

            # Fetch all biomarker data for this session
            cursor.execute(
                "\
                SELECT b.biomarker_name, bv.mean_value\
                FROM biomarker_values bv\
                JOIN biomarkers b ON bv.biomarker_id = b.biomarker_id\
                WHERE bv.session_id = ?;\
                "
                , (session_id,))
            biomarker_results = cursor.fetchall()

            session_data = {}
            for name, mean in biomarker_results:
                session_data[name] = {'mean': mean}

            # Video related biomarkers
            hr_data = session_data.get('hr', {}).get('mean')
            if hr_data is not None:
                self.ui.bpm_label.setHoverText(f"{round_feature(hr_data,0)} bpm")

            sdnn_data = session_data.get('sdnn', {}).get('mean')
            if sdnn_data is not None:
                self.ui.sdnn_label.setHoverText(f"{round_feature(sdnn_data,0)} ms")

            rmssd_data = session_data.get('rmssd', {}).get('mean')
            if rmssd_data is not None:
                self.ui.rmssd_label.setHoverText(f"{round_feature(rmssd_data,0)} ms")

            velocity_data = session_data.get('mean_velocities', {}).get('mean')
            if velocity_data is not None:
                self.ui.velocity_label.setHoverText(f"{round_feature(velocity_data,0)} px/frame")

            blink_rate_data = session_data.get('blink_rate_per_minute', {}).get('mean')
            if blink_rate_data is not None:
                self.ui.blink_rate_label.setHoverText(f"{round_feature(blink_rate_data,0)} blinks/min") 

            # Audio related biomarkers
            jitter_data = session_data.get('jitter', {}).get('mean')
            if jitter_data is not None:
                self.ui.jitter_label.setHoverText(f"{round_feature(jitter_data,0)} μs")

            shimmer_data = session_data.get('shimmer', {}).get('mean')
            if shimmer_data is not None:
                self.ui.shimmer_label.setHoverText(f"{round_feature(shimmer_data, 1)} dB")

            pitch_mean = session_data.get('pitch', {}).get('mean')
            pitch_sd = session_data.get('pitch_sd', {}).get('mean')
            if pitch_mean is not None and pitch_sd is not None:
                self.ui.pitch_label.setHoverText(f"{round_feature(pitch_mean,0)} ± {round_feature(pitch_sd,0)} Hz")

            speech_rate_data = session_data.get('speech_rate', {}).get('mean')
            if speech_rate_data is not None:
                self.ui.spm_label.setHoverText(f"{round_feature(speech_rate_data,0) * 60} spm")

            pauses_data = session_data.get('pauses', {}).get('mean')
            if pauses_data is not None:
                self.ui.pauses_label.setHoverText(f"{round_feature(pauses_data, 1)} pauses/min")

            hnr_data = session_data.get('hnr', {}).get('mean')
            if hnr_data is not None:
                self.ui.hnr_label.setHoverText(f"{round_feature(hnr_data,1)} dB")

            formant1_data = session_data.get('formant1', {}).get('mean')
            if formant1_data is not None:
                self.ui.formant1_label.setHoverText(f"{round_feature(formant1_data,0)} Hz")
            formant2_data = session_data.get('formant2', {}).get('mean')
            if formant2_data is not None:
                self.ui.formant2_label.setHoverText(f"{round_feature(formant2_data,0)} Hz")
            formant3_data = session_data.get('formant3', {}).get('mean')
            if formant3_data is not None:
                self.ui.formant3_label.setHoverText(f"{round_feature(formant3_data,0)} Hz")

        except sqlite3.Error as e:
            logger_process.error(f"Database error in FillHoverLabels: {e}")
        except Exception as e:
            logger_process.error(f"An unexpected error occurred in FillHoverLabels: {e}")
            import traceback
            logger_process.error(traceback.format_exc())
        finally:
            if conn:
                conn.close()
    
    def close_window(self):
        self.close()