"""
Filename: main.py
Authors: João Monteiro, André Pestana

Copyright (C) 2025 João Monteiro

This software is the property of João Monteiro. Use, distribution, and modification of this code are exclusively permitted 
to individuals affiliated with the Institute of Systems and Robotics. All other use, distribution, or modification is 
prohibited without written permission from the author.

Unauthorized use, distribution, or modification of this software is a violation of applicable laws.
"""

import sqlite3
from pathlib import Path
import pygetwindow as gw
from cv2 import CAP_MSMF # Windows specific backend
import sounddevice as sd
from cv2_enumerate_cameras import enumerate_cameras

from PyQt5.QtWidgets import QDialog, QLabel, QLineEdit, QPushButton, QVBoxLayout, QHBoxLayout, QComboBox, QStackedLayout, QWidget, QDesktopWidget, QApplication, QFileDialog, QGridLayout, QCheckBox, QSizePolicy, QMessageBox, QProgressBar, QGroupBox, QListWidget, QInputDialog
from PyQt5.QtGui import QIcon, QPainter, QColor, QPen, QFontMetrics
from PyQt5.QtCore import Qt, QRect, QTimer
import os
from datetime import datetime

from config import logger_process

# Get available audio devices 
devices = sd.query_devices()
# Limit to first 5 audio input devices
audio_devices = [device['name'] for device in devices if device['max_input_channels'] > 0][0:5] 

# Get available video devices through OpenCV's MSMF (Microsoft Media Foundation) backend
video_devices = enumerate_cameras(CAP_MSMF) 


class StartupWindow(QDialog):
    """
    Class responsible for a dialog window that allows the user to select microphone and video source for the analysis as well as create or select a subject for that analysis.

    Attributes:
        data (dict)                 : Dictionary with the subject data.
        audio_devices (list)        : List of available input devices.
        selected_subject (dict)     : Dictionary with the selected subject data.
        selected_video_source (str) : String with the selected video source - Camera, Screen, File.

    """
    def __init__(self):
        super().__init__()

        # Initialize variables
        self.selected_mic          = None
        self.selected_subject      = None
        self.selected_video_source = None
        self.selected_camera       = None
        self.db_path               = "./src/static/biomarkers.db"
        

        # Setup the window
        self.setWindowIcon(QIcon("./src/app/icons/form.png"))
        self.setWindowTitle("Setup Window")
        #self.setWindowFlags(self.windowFlags() | Qt.WindowMinimizeButtonHint | Qt.MSWindowsFixedSizeDialogHint)
        #self.setGeometry(100, 100, 400, 100)

        #Allow resizing
        self.setWindowFlags(self.windowFlags() | Qt.WindowMinimizeButtonHint)
        

        # Load subject data
        self.subject_data = self._load_subject_data()

        # Subject selection 
        self.subject_label = QLabel("Choose or add a subject:", self)
        self.combo = QComboBox(self)  
        for key, value in self.subject_data.items():
            self.combo.addItem(value['name'], key)
        self.combo.addItem("Add a new subject", -1)
        
        # Layouts for subject selection or creating a new subject
        self.existing_subject_layout = QHBoxLayout()
        self.existing_subject_layout.addWidget(self.subject_label)
        self.existing_subject_layout.addStretch(1)
        self.existing_subject_layout.addWidget(self.combo)
        self.existing_subject_widget = QWidget()
        self.existing_subject_layout.setContentsMargins(0, 0, 0, 0)
        self.existing_subject_layout.setAlignment(Qt.AlignLeft)
        self.existing_subject_widget.setLayout(self.existing_subject_layout)

        # Widgets for creating a new subject
        self.name_label = QLabel("New Subject Name:", self)
        self.name_input = QLineEdit(self)
        self.back_button = QPushButton("<-", self)
        self.back_button.setToolTip("Go back")
        self.back_button.setSizePolicy(QSizePolicy.Fixed, QSizePolicy.Fixed)
        self.back_button.clicked.connect(self._go_back_to_subject)

        self.new_subject_layout = QHBoxLayout()
        self.new_subject_layout.addWidget(self.name_label)
        self.new_subject_layout.addWidget(self.name_input)
        self.new_subject_layout.addWidget(self.back_button)
        self.new_subject_widget = QWidget()
        self.new_subject_layout.setAlignment(Qt.AlignLeft)
        self.new_subject_layout.setContentsMargins(0, 0, 0, 0)
        self.new_subject_widget.setLayout(self.new_subject_layout)

        # Stacked layout to switch between existing and new subject panels
        self.stacked_layout = QStackedLayout()
        self.stacked_layout.addWidget(self.existing_subject_widget)
        self.stacked_layout.addWidget(self.new_subject_widget)
        self.stacked_layout.setContentsMargins(0, 0, 0, 0)
        self.combo.currentIndexChanged.connect(self._on_combobox_changed)
        
        # Camera Selection Section
        self.camera_label = QLabel("Select Camera:", self)
        self.camera_combo = QComboBox(self)
        self.cback_button  = QPushButton("<-", self)
        self.cback_button.setToolTip("Go back")
        self.cback_button.setSizePolicy(QSizePolicy.Fixed, QSizePolicy.Fixed)
        self.cback_button.clicked.connect(self._go_back_to_video)
        for cam in video_devices:
            self.camera_combo.addItem(cam.name, cam.index)
        
        self.camera_selection_layout = QHBoxLayout()
        self.camera_selection_layout.addWidget(self.camera_label)
        self.camera_selection_layout.addWidget(self.camera_combo)
        self.camera_selection_layout.addWidget(self.cback_button)
        self.camera_selection_layout.setContentsMargins(0, 0, 0, 0)
        self.camera_selection_widget = QWidget()
        self.camera_selection_widget.setLayout(self.camera_selection_layout)
        
        # Video source selection
        self.video_input_layout = QHBoxLayout() 
        self.video_input_type_label = QLabel("Select Video Input:", self)
        self.video_input_type_combo = QComboBox(self)
        self.video_input_type_combo.addItem("Screen Capture", "screen_capture")
        self.video_input_type_combo.addItem("Video File", "video_file")
        self.video_input_type_combo.addItem("Camera", "camera")
        self.video_input_type_combo.addItem("Window Capture", "window_capture")
        self.video_input_type_combo.setCurrentIndex(2)  # Default to Camera
        self.video_input_type_combo.currentIndexChanged.connect(self._on_video_input_type_changed)
        self.video_input_type_combo.currentIndexChanged.connect(self._hide_mic_selection)

        # Layout for the main video input type selector
        self.video_type_selection_layout = QHBoxLayout()
        self.video_type_selection_layout.addWidget(self.video_input_type_label)
        self.video_type_selection_layout.addWidget(self.video_input_type_combo)
        self.video_type_selection_layout.setContentsMargins(0, 0, 0, 0)
        self.video_type_selection_widget = QWidget()
        self.video_type_selection_widget.setLayout(self.video_type_selection_layout)
        
        # Stacked layout for video input options
        self.video_stacked_layout = QStackedLayout()
        self.video_stacked_layout.addWidget(self.video_type_selection_widget)  

        # Combined widget for camera selection
        self.camera_options_widget = QWidget()
        self.camera_options_layout = QVBoxLayout(self.camera_options_widget)
        self.camera_options_layout.setContentsMargins(0,0,0,0)
        self.camera_options_layout.addWidget(self.video_type_selection_widget) 
        self.camera_options_layout.addWidget(self.camera_selection_widget) 

        # Replace the camera_selection_widget in stacked_layout with the combined one
        self.video_stacked_layout.removeWidget(self.camera_selection_widget) 
        self.video_stacked_layout.addWidget(self.camera_options_widget) 

        # Microphone Selection Section
        self.mic_layout = QHBoxLayout() 
        self.mic_label = QLabel("Select Microphone Input:", self)
        self.mic_combo = QComboBox(self)
        self.mic_combo.addItems(audio_devices)
        self.mic_combo.setCurrentIndex(1)

        self.mic_layout.addWidget(self.mic_label)
        self.mic_layout.addWidget(self.mic_combo)   

        # Submit section
        self.submit_layout = QHBoxLayout()
        self.submit_button = QPushButton("Submit", self)
        self.submit_button.clicked.connect(self._submit)
        self.submit_button.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Preferred)
        self.research_mode_checkbox = QCheckBox(self)
        self.research_mode_checkbox.setToolTip("Research mode")

        self.submit_layout.addWidget(self.submit_button)
        self.submit_layout.addWidget(self.research_mode_checkbox)

        # Main layout assembly
        self.main_layout = QVBoxLayout()
        self.main_layout.setSpacing(15)
        self.main_layout.addLayout(self.stacked_layout)
        self.main_layout.addLayout(self.video_stacked_layout)
        self.main_layout.addLayout(self.mic_layout)
        self.main_layout.addLayout(self.submit_layout)
        self.setLayout(self.main_layout)
        self._center_window()
        
    def _center_window(self):
        """Method to center the window on the screen."""
        frame_geometry = self.frameGeometry()
        center_point = QDesktopWidget().availableGeometry().center()
        frame_geometry.moveCenter(center_point)
        self.move(frame_geometry.topLeft())
    
    def _load_subject_data(self):
        """Method to load the subject data from a sqlite database."""
        data = {}
        try:
            with sqlite3.connect(self.db_path) as conn:
                cursor = conn.cursor()
                cursor.execute("SELECT subject_id, name FROM subjects")
                rows = cursor.fetchall()
                for row in rows:
                    subject_id, name = row
                    data[str(subject_id)] = {"name": name,"subject_id": subject_id}
        except sqlite3.Error as e:
            QMessageBox.warning(self, "Database Error", f"Couldn't access subjects: {e}")
        
        return data

    def _on_combobox_changed(self, index):
        """Method to handle GUI change for the subject selection."""
        if self.combo.itemData(index) == -1: # New subject option is the last one
            self.stacked_layout.setCurrentWidget(self.new_subject_widget)
            self.name_label.setText("New Subject Name:") 
        else:
            self.stacked_layout.setCurrentWidget(self.existing_subject_widget)

    def _go_back_to_subject(self):
        """Method to go back to the existing subject selection."""
        self.stacked_layout.setCurrentWidget(self.existing_subject_widget)
        self.name_label.setText("New Subject Name:")   
    
    def _on_video_input_type_changed(self, index):
        """Method to handle GUI change for the video input type selection."""
        video_type = self.video_input_type_combo.itemData(index)
        if video_type == "camera":
            self.video_stacked_layout.setCurrentWidget(self.camera_options_widget)
        else:
            self.video_stacked_layout.setCurrentWidget(self.video_type_selection_widget)
    
    def _hide_mic_selection(self):
        """Method to hide the microphone selection when the video input type is not camera."""
        if self.video_input_type_combo.currentData() == "video_file":
            self.mic_layout.setEnabled(False)
            self.mic_combo.setEnabled(False)
        else:
            self.mic_layout.setEnabled(True)
            self.mic_combo.setEnabled(True)

    def _go_back_to_video(self):
        """Method to go back to the video input type selection."""
        self.video_stacked_layout.setCurrentWidget(self.video_type_selection_widget)

    def _submit(self):
        """Method to handle the submit button click event and creation/selection of a subject."""
        selected_id_idx            = self.combo.currentData()
        self.selected_video_source = self.video_input_type_combo.currentData()
        self.selected_camera       = self.camera_combo.currentData()

        subject_id = None
        subject_name = ""

        if selected_id_idx == -1:  # Add new subject
            logger_process.debug("Adding a new subject to DB...")
            new_name = self.name_input.text().strip()
            if new_name:
                try:
                    with sqlite3.connect(self.db_path) as conn:
                        cursor = conn.cursor()
                        # Check if subject name already exists
                        cursor.execute("SELECT subject_id FROM subjects WHERE name = ?", (new_name,))
                        if cursor.fetchone():
                            QMessageBox.warning(self, "Input Error", f"A subject with the name '{new_name}' already exists.")
                            return
                        cursor.execute("INSERT INTO subjects (name) VALUES (?)", (new_name,))
                        conn.commit()
                        subject_id = cursor.lastrowid 
                        subject_name = new_name
                        
                        # Update self.subject_data and combobox
                        self.subject_data[str(subject_id)] = {"subject_id": subject_id, "name": subject_name}
                        self.selected_subject = {
                                                    "subject_id": subject_id,
                                                    "name": subject_name,
                                                }

                        # Insert before "Add new subject" item, then select it
                        self.combo.insertItem(self.combo.count() - 1, subject_name, str(subject_id))
                        self.combo.setCurrentIndex(self.combo.findData(str(subject_id)))
                        self.stacked_layout.setCurrentWidget(self.existing_subject_widget) # Switch back
                        self.accept()
                except sqlite3.Error as e:
                    QMessageBox.critical(self, "Database Error", f"Could not add new subject: {e}")
                    return 
            else:
                self.name_label.setText("<font color='red'>Please enter a name!</font>")
                QMessageBox.warning(self, "Input Error", "Please enter a name for the new subject.")
                return 
        else: # Existing subject selected
            subject_id = int(selected_id_idx)
            subject_name = self.subject_data[selected_id_idx]['name']
            self.selected_subject = {
                "subject_id": subject_id,
                "name": subject_name,
            }

            self.selected_mic = self.mic_combo.currentIndex()
            self.accept() 

    def get_selected_subject(self):
        """
        Getter method for the selected subject and video source.
        
        Returns:
            selected_subject (dict)     : Dictionary with the selected subject data.
            selected_video_source (str) : String with the selected video source - Camera, Screen, File.
        """
        return self.selected_subject, self.selected_video_source
    
    def get_selected_mic(self):
        """
        Getter method for the selected microphone.
        
        Returns:
            selected_mic (int) : Index of the selected microphone
        """
        return self.selected_mic
    
    def get_selected_camera(self):
        """
        Getter method for the selected camera.
        
        Returns:
            selected_camera (int) : Index of the selected camera
        """
        return self.selected_camera
    
    def get_research_mode(self):
        """
        Getter method for research mode activation.
        
        Returns:
            research_mode (bool) : True if the checkbox is checked, False otherwise.
        """
        return self.research_mode_checkbox.isChecked()
    

class ScreenRegionSelector(QDialog):
    """
    Class responsible for a fullscreen overlay widget that allows the user to select a screen region for recording.

    Attributes:
        start_x (int) : The x-coordinate where the user started the selection.
        start_y (int) : The y-coordinate where the user started the selection.
        end_x (int)   : The x-coordinate where the user ended the selection.
        end_y (int)   : The y-coordinate where the user ended the selection.
    """

    def __init__(self):
        super().__init__()
        
        # Initialize variables
        self.start_x = None
        self.start_y = None
        self.end_x = None
        self.end_y = None

        # Set up the window
        self.setWindowTitle("Select Screen Region")
        self.setWindowFlags(Qt.FramelessWindowHint | Qt.WindowStaysOnTopHint | Qt.Tool)
        self.setWindowOpacity(0.6)  # Slight transparency
        self.setGeometry(0, 0, QApplication.primaryScreen().geometry().width(), QApplication.primaryScreen().geometry().height())
        self.setStyleSheet("background-color: black;")  # Fullscreen dark overlay
        self.selection_rect = QRect()
        
        # Instruction Label
        self.instruction_label = QLabel("Click and drag to select a region\nPress 'Esc' to cancel action", self)
        self.instruction_label.setAlignment(Qt.AlignCenter)
        self.instruction_label.setStyleSheet("color: red; font-size: 24px; font-weight: bold;")
        self.showFullScreen()

        # Center the label after the window is shown
        QTimer.singleShot(0, self._center_label)

    def _center_label(self):
        """Calculate and set center coordinates based on the full-screen widget size and the label size."""
        
        label_width = self.instruction_label.width()
        label_height = self.instruction_label.height()
        x = (self.width() - label_width) // 2
        y = (self.height() - label_height) // 2
        self.instruction_label.setGeometry(x, y, label_width, label_height)

    def keyPressEvent(self, event):
        """Close the window when Esc key is pressed."""

        if event.key() == Qt.Key_Escape:
            self.close()

    def mousePressEvent(self, event):
        """Capture the starting coordinates when the user clicks."""

        self.start_x = event.x()
        self.start_y = event.y()
        self.selection_rect.setTopLeft(event.pos())

    def mouseMoveEvent(self, event):
        """Update the selection rectangle as the user drags."""
        
        self.selection_rect.setBottomRight(event.pos())
        self.update()

    def mouseReleaseEvent(self, event):
        """Capture the ending coordinates, close the window, and print the selection."""

        self.end_x = event.x()
        self.end_y = event.y()
        self.accept()

    def get_region(self) -> dict:
        """
        Getter method for the calculation of the selected screen region.
        
        Returns:
            screen_region (dict): Dictionary with the top, left, width, and height of the selected region.
        """
        
        left   = min(self.start_x, self.end_x)
        top    = min(self.start_y, self.end_y)
        width  = abs(self.end_x - self.start_x)
        height = abs(self.end_y - self.start_y)

        screen_region = {"top": top, "left": left, "width": width, "height": height,}
        return screen_region


    def paintEvent(self, event):
        """Draw the selection rectangle in red."""

        if not self.selection_rect.isNull():
            painter = QPainter(self)
            painter.setPen(QPen(QColor(255, 0, 0), 2, Qt.SolidLine))
            painter.drawRect(self.selection_rect)


class FileBrowser(QDialog):
    """
    Class reponsible for a dialog window that alows the user to browse or write a file path.
    """

    def __init__(self):
        super().__init__()
        
        # Setup the window
        self.setWindowIcon(QIcon("./src/app/icons/form.png"))
        self.setModal(True)
        self.setWindowTitle('File Browser')
        self.setGeometry(100, 100, 400, 80)
        self.setWindowFlags(self.windowFlags() | Qt.WindowMinimizeButtonHint)
        self._center_window()

        # Setup the layout
        layout = QGridLayout()
        self.setLayout(layout)

        # Create buttons
        file_browse = QPushButton('Browse')
        file_browse.clicked.connect(self._open_file_dialog)
        self.filename_edit = QLineEdit()
        file_submit = QPushButton('Submit', self)
        file_submit.clicked.connect(self._submit_button)

        # Layout assembly
        layout.addWidget(QLabel('File:'), 0, 0)
        layout.addWidget(self.filename_edit, 0, 1)
        layout.addWidget(file_browse, 0 ,2)
        layout.addWidget(file_submit, 0, 3)

    def _center_window(self):
        """Method to center the window on the screen."""

        frame_geometry = self.frameGeometry()
        center_point = QDesktopWidget().availableGeometry().center()
        frame_geometry.moveCenter(center_point)
        self.move(frame_geometry.topLeft())

    def _submit_button(self):
        """Submit the selected file path."""
        if self.filename_edit.text().strip():
            self.accept()
        else:
            QMessageBox.warning(self, "Input Error", "Please select a file before submitting.")

    def _open_file_dialog(self):
        """Open a window to select a file."""

        filename, _ = QFileDialog.getOpenFileName(
            self,
            "Select a File",
            "",
            "Video Files (*.mp4 *.avi *.mov *.mkv);;Audio Files (*.mp3 *.wav *.aac *.ogg)" 
        )
        if filename:
            path = Path(filename)
            self.filename_edit.setText(str(path))

    def get_file_path(self):
        """Return the selected file path."""

        return self.filename_edit.text()
    

class StartProcessingDialog(QDialog):
    """Simple dialog to confirm the start of processing."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Initiation Confirmation")
        self.setWindowIcon(QIcon("./src/app/icons/ico-videoconf.png"))
        self.setGeometry(100, 100, 300, 150)
        self.setWindowFlags(self.windowFlags() | Qt.WindowMinimizeButtonHint |Qt.WindowStaysOnTopHint)
        self._center_window()

        layout = QVBoxLayout(self)
        
        self.startButton = QPushButton("Start Processing")
        self.startButton.setMinimumSize(100, 50)
        self.startButton.clicked.connect(self.accept)
        
        
        layout.addWidget(self.startButton)
        self.setLayout(layout)

    def _center_window(self):
        """Method to center the window on the screen."""

        frame_geometry = self.frameGeometry()
        center_point = QDesktopWidget().availableGeometry().center()
        frame_geometry.moveCenter(center_point)
        self.move(frame_geometry.topLeft())


def progress_window(shutdown_event):
    """Progress bar window during processor setup."""

    progress_app = QApplication([])
    window = QWidget()
    window.setWindowIcon(QIcon("./src/app/icons/form.png"))
    window.setWindowTitle("Setting up processors...")
    window.setWindowFlags(Qt.WindowStaysOnTopHint)

    label = QLabel("Please wait while processors are being initialized...")
    progress = QProgressBar()
    progress.setRange(0, 100)
    progress.setValue(0)

    layout = QVBoxLayout()
    layout.addWidget(label)
    layout.addWidget(progress)
    window.setLayout(layout)
    window.resize(400, 100)
    window.show()

    finishing = False
    
    def update():
        nonlocal finishing
        current_val = progress.value()
        
        # Check if we should start finishing
        if shutdown_event.is_set() and not finishing:
            finishing = True
            label.setText("Finalizing setup...")
        
        if finishing:
            # Quickly fill to 100%
            if current_val < 100:
                remaining = 100 - current_val
                increment = max(5, remaining // 2) 
                new_val = min(100, current_val + increment)
                progress.setValue(new_val)

                if new_val >= 100:
                    # Add a small delay to ensure the user sees 100%
                    QTimer.singleShot(300, progress_app.quit)
            else:
                progress_app.quit()
        else:
            # Normal cycling progress
            new_val = current_val + 2
            if new_val > 100:
                new_val = 0
            progress.setValue(new_val)

    timer = QTimer()
    timer.timeout.connect(update)
    timer.start(600)  # 600ms * 100 = 60 seconds

    progress_app.exec_()


class ExtraSettingsWindow(QDialog):
    """Configuration window for Processor settings."""
    
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Video Processor Configuration")
        self.setWindowIcon(QIcon("./src/app/icons/form.png"))
        # self.setFixedSize(350, 515)
        frame_geometry = self.frameGeometry()
        center_point = QDesktopWidget().availableGeometry().center()
        frame_geometry.moveCenter(center_point)
        self.move(frame_geometry.topLeft())
        
        self.setModal(True)
        
        # Track the action to take when the dialog is closed
        self.close_action = "submit"

        self.setWhatsThis("Be aware that these are advanced settings. Changing them may affect the performance of the application. If you are not sure what these options do, please leave them as they are.")

        # Default values for configuration options
        self.video_config = {
            'analyze_blink': True,
            'analyze_movement': True,
            'analyze_hrv': True,
            'store_mov_signals': False,
            'print_results': False,
            'show_video': True,
            'show_blinks_window': True,
            'show_masked_face': False,
            'draw_landmarks': True,
            'resize_factor': '0.50',
            'use_gpu': False,
            'landmark_smoothing': False
        }
        
        self.audio_config  = True
        self.save_data     = False
        self.save_db       = False
        self.save_plots    = False
        self.main_ui       = True
        self.generate_report = False

        self.groundtruth_files = {
            "blink": None,
            "movement": None,
            "hrv": None,
            "audio": None
        }

        self._setup_ui()
        
    def _setup_ui(self):
        """Set up the user interface."""
        layout = QVBoxLayout(self)
        title = QLabel("Configure Research Options")
        title.setAlignment(Qt.AlignCenter)
        title.setStyleSheet("font-weight: bold; font-size: 14px; margin-bottom: 10px;")
        layout.addWidget(title)
        
        # Analysis options group
        analysis_group  = QGroupBox("Analysis Options")
        analysis_layout = QVBoxLayout(analysis_group)
        
        self.analyze_blink_cb = QCheckBox("Analyze Blink")
        self.analyze_blink_cb.setChecked(self.video_config['analyze_blink'])
        analysis_layout.addWidget(self.analyze_blink_cb)
        
        self.analyze_movement_cb = QCheckBox("Analyze Movement")
        self.analyze_movement_cb.setChecked(self.video_config['analyze_movement'])
        analysis_layout.addWidget(self.analyze_movement_cb)
        
        self.analyze_hrv_cb = QCheckBox("Analyze HRV")
        self.analyze_hrv_cb.setChecked(self.video_config['analyze_hrv'])
        analysis_layout.addWidget(self.analyze_hrv_cb)

        self.analyze_audio_cb = QCheckBox("Analyze Audio")
        self.analyze_audio_cb.setChecked(self.audio_config)
        analysis_layout.addWidget(self.analyze_audio_cb)

        layout.addWidget(analysis_group)

        # Display options group
        display_group  = QGroupBox("Display Options")
        display_layout = QVBoxLayout(display_group)
        
        self.show_video_cb = QCheckBox("Show Video")
        self.show_video_cb.setChecked(self.video_config['show_video'])
        display_layout.addWidget(self.show_video_cb)

        self.show_blinks_window_cb = QCheckBox("Show Blinks Window")
        self.show_blinks_window_cb.setChecked(self.video_config['show_blinks_window'])
        display_layout.addWidget(self.show_blinks_window_cb)
        
        self.draw_landmarks_cb = QCheckBox("Draw Landmarks")
        self.draw_landmarks_cb.setChecked(self.video_config['draw_landmarks'])
        display_layout.addWidget(self.draw_landmarks_cb)

        self.show_masked_face_cb = QCheckBox("Show Masked Face")
        self.show_masked_face_cb.setChecked(self.video_config['show_masked_face'])
        display_layout.addWidget(self.show_masked_face_cb)

        self.show_main_ui = QCheckBox("Show Live Data UI")
        self.show_main_ui.setChecked(self.main_ui)
        display_layout.addWidget(self.show_main_ui)
        
        layout.addWidget(display_group)
        
        # Processing options group
        processing_group  = QGroupBox("Processing Options")
        processing_layout = QVBoxLayout(processing_group)

        self.use_gpu_cb = QCheckBox("Use GPU for Face Detection")
        self.use_gpu_cb.setChecked(self.video_config['use_gpu'])
        self.use_gpu_cb.setToolTip("Use GPU for face detection. Requires dlib with CUDA support.")
        processing_layout.addWidget(self.use_gpu_cb)
        
        self.resize_factor_label = QLabel("Face Detection Resolution:")
        self.resize_factor_cb = QComboBox()
        self.resize_factor_cb.addItems(["0.25", "0.50", "0.75", "1.00"])
        self.resize_factor_cb.setCurrentIndex(1)
        font_metrics = QFontMetrics(self.resize_factor_cb.font())
        char_width = font_metrics.horizontalAdvance('0')
        self.resize_factor_cb.setFixedWidth(char_width * 3 + 35) 
        res_layout = QHBoxLayout()
        res_layout.addWidget(self.resize_factor_label)
        res_layout.addWidget(self.resize_factor_cb)
        res_layout.addStretch(1)
        processing_layout.addLayout(res_layout)

        self.landmark_smoothing_cb= QCheckBox("Activate Landmark Smoothing")
        self.landmark_smoothing_cb.setChecked(self.video_config['landmark_smoothing'])
        self.landmark_smoothing_cb.setToolTip("Activate landmark smoothing to reduce jitter in landmark detection.")
        processing_layout.addWidget(self.landmark_smoothing_cb)

        layout.addWidget(processing_group)

        # Other options group
        other_group  = QGroupBox("Other Options")
        other_layout = QVBoxLayout(other_group)

        self.print_results_cb = QCheckBox("Print Results")
        self.print_results_cb.setChecked(self.video_config['print_results'])
        other_layout.addWidget(self.print_results_cb)

        self.save_db_cb = QCheckBox("Save To Database")
        self.save_db_cb.setChecked(self.save_db)
        other_layout.addWidget(self.save_db_cb)
        
        self.save_data_cb = QCheckBox("Save Temporary Data")
        self.save_data_cb.setChecked(self.save_data)
        self.save_data_cb.setToolTip("Save data into the 'research' folder as a csv file.")
        self.save_data_cb.stateChanged.connect(self._on_save_data_checked)
        other_layout.addWidget(self.save_data_cb)

        self.save_plots_cb = QCheckBox("Save Plots")
        self.save_plots_cb.setChecked(self.save_plots)
        other_layout.addWidget(self.save_plots_cb)
        self.save_data_cb.setToolTip("Save plots as images in data/processed/images.")

        self.store_mov_signals_cb = QCheckBox("Store Movement Signals")
        self.store_mov_signals_cb.setChecked(self.video_config['store_mov_signals'])
        other_layout.addWidget(self.store_mov_signals_cb)

        self.generate_report_cb = QCheckBox("Generate Report")
        other_layout.addWidget(self.generate_report_cb)

        layout.addWidget(other_group)
        
        # Buttons
        button_layout = QHBoxLayout()
        
        # Reset to defaults button
        reset_button = QPushButton("Reset to Defaults")
        reset_button.clicked.connect(self._reset_to_defaults)
        button_layout.addWidget(reset_button)
        
        button_layout.addStretch()
        
        # OK and Cancel buttons
        submit_button = QPushButton("Submit")
        submit_button.clicked.connect(self.accept)
        submit_button.setDefault(True)
        button_layout.addWidget(submit_button)
        
        cancel_button = QPushButton("Cancel")
        cancel_button.clicked.connect(self._handle_cancel_button)
        button_layout.addWidget(cancel_button)
        
        layout.addLayout(button_layout)
        
        # Connect checkboxes to update config
        self._connect_checkboxes()

    def _handle_cancel_button(self):
        """Sets the close action to 'cancel' and rejects the dialog."""
        self.close_action = "cancel"
        self.reject()
    
    def closeEvent(self, event):
        """Sets the close action to 'exit' when the 'X' button is clicked."""
        self.close_action = "exit"
        self.reject()
        event.accept()

    def _connect_checkboxes(self):
        """Connect checkboxes to update the config dictionary."""
        self.analyze_blink_cb.toggled.connect(
            lambda checked: self.video_config.update({'analyze_blink': checked})
        )
        self.analyze_movement_cb.toggled.connect(
            lambda checked: self.video_config.update({'analyze_movement': checked})
        )
        self.analyze_hrv_cb.toggled.connect(
            lambda checked: self.video_config.update({'analyze_hrv': checked})
        )
        self.store_mov_signals_cb.toggled.connect(
            lambda checked: self.video_config.update({'store_mov_signals': checked})
        )
        self.resize_factor_cb.currentTextChanged.connect(
            lambda text: self.video_config.update({'resize_factor': float(text)})
        )
        self.use_gpu_cb.toggled.connect(
            lambda checked: self.video_config.update({'use_gpu': checked})
        )
        self.landmark_smoothing_cb.toggled.connect(
            lambda checked: self.video_config.update({'landmark_smoothing': checked})
        )
        self.print_results_cb.toggled.connect(
            lambda checked: self.video_config.update({'print_results': checked})
        )
        self.show_video_cb.toggled.connect(
            lambda checked: self.video_config.update({'show_video': checked})
        )
        self.show_blinks_window_cb.toggled.connect(
            lambda checked: self.video_config.update({'show_blinks_window': checked})
        )
        self.show_masked_face_cb.toggled.connect(
            lambda checked: self.video_config.update({'show_masked_face': checked})
        )
        self.draw_landmarks_cb.toggled.connect(
            lambda checked: self.video_config.update({'draw_landmarks': checked})
        )
        self.analyze_audio_cb.toggled.connect(
        lambda checked: setattr(self, 'audio_config', checked)
        )
        self.save_data_cb.toggled.connect(
            lambda checked: setattr(self, 'save_data', checked)
        )
        self.save_db_cb.toggled.connect(
            lambda checked: setattr(self, 'save_db', checked)
        )
        self.save_plots_cb.toggled.connect(
            lambda checked: setattr(self, 'save_plots', checked)
        )

        self.show_main_ui.toggled.connect(
            lambda checked: setattr(self, 'main_ui', checked)
        )
        self.generate_report_cb.toggled.connect(
            lambda checked: setattr(self, 'generate_report', checked)
        )
    def _reset_to_defaults(self):
        """Reset all checkboxes to their default values."""
        defaults = {
            'analyze_blink': True,
            'analyze_movement': True,
            'analyze_hrv': True,
            'store_mov_signals': False,
            'print_results': False,
            'show_video': False,
            'show_blinks_window': False,
            'show_masked_face': False,
            'draw_landmarks': True,
            'resize_factor': '0.50', 
            'use_gpu': False,
            'landmark_smoothing': False
        }
        self.audio_config = True
        self.save_data    = False
        self.save_db      = False
        self.save_plots   = False
        self.generate_report = False
        self.analyze_blink_cb.setChecked(defaults['analyze_blink'])
        self.analyze_movement_cb.setChecked(defaults['analyze_movement'])
        self.analyze_hrv_cb.setChecked(defaults['analyze_hrv'])
        self.store_mov_signals_cb.setChecked(defaults['store_mov_signals'])
        self.resize_factor_cb.setCurrentText(defaults['resize_factor'])
        self.use_gpu_cb.setChecked(defaults['use_gpu'])
        self.landmark_smoothing_cb.setChecked(defaults['landmark_smoothing'])
        self.print_results_cb.setChecked(defaults['print_results'])
        self.show_video_cb.setChecked(defaults['show_video'])
        self.show_blinks_window_cb.setChecked(defaults['show_blinks_window'])
        self.show_masked_face_cb.setChecked(defaults['show_masked_face'])
        self.draw_landmarks_cb.setChecked(defaults['draw_landmarks'])
        self.analyze_audio_cb.setChecked(True)
        self.save_data_cb.setChecked(True)
        self.save_db_cb.setChecked(False)
        self.save_plots_cb.setChecked(False)
        self.show_main_ui.setChecked(False)
        self.generate_report_cb.setChecked(True)
        self.video_config.update(defaults)
        
    def get_config(self):
        """Return the current configuration."""
        return self.video_config.copy(), self.audio_config
    
    def get_save_data(self):
        """Return the save data option."""
        return self.save_data, self.save_db, self.save_plots, self.main_ui, self.generate_report
    
    def get_close_action(self):
        """Return the action to take when the dialog is closed."""
        return self.close_action
    
    def get_groundtruth_files(self):
        """Return groundtruth files"""
        return {"groundtruth_files": self.groundtruth_files}

    ### == NEW FUNCTIONS TO SAVE GROUNDTRUTH == ###
    def _on_save_data_checked(self, state):

        if state == 2:  # Checked
            dialog = GroundTruthDialog(self)
            if dialog.exec_() == QDialog.Accepted:
                self.groundtruth_files = dialog.get_files()
            else:
                # If canceled, uncheck
                self.save_data_cb.setChecked(False)

### == NEW CLASS TO SAVE GROUNDTRUTH == ###
class GroundTruthDialog(QDialog):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Select groundtruth files")
        frame_geometry = self.frameGeometry()
        center_point = QDesktopWidget().availableGeometry().center()
        frame_geometry.moveCenter(center_point)
        self.move(frame_geometry.topLeft())

        # Dict with friendly names
        self.file_labels = {
            "blink": "Blink GroundTruth",
            "movement": "Movement GroundTruth",
            "hrv": "HRV GroundTruth",
            "audio": "Audio GroundTruth"
        }

        # Store selected file paths
        self.files = {key: None for key in self.file_labels.keys()}

        layout = QVBoxLayout()

        self.ui_labels = {}
        for key, text in self.file_labels.items():
            row = QHBoxLayout()
            label = QLabel(f"{text}: Not selected")
            self.ui_labels[key] = label
            btn = QPushButton("Browse")
            btn.clicked.connect(lambda _, k=key: self._select_file(k))
            row.addWidget(label)
            row.addWidget(btn)
            layout.addLayout(row)

        # OK / Cancel buttons
        button_row = QHBoxLayout()
        ok_btn = QPushButton("OK")
        ok_btn.clicked.connect(self.accept)
        cancel_btn = QPushButton("Cancel")
        cancel_btn.clicked.connect(self.reject)
        button_row.addWidget(ok_btn)
        button_row.addWidget(cancel_btn)

        layout.addLayout(button_row)
        self.setLayout(layout)

    def _select_file(self, key):
        file_path, _ = QFileDialog.getOpenFileName(
            self,
            f"Select {self.file_labels[key]}",
            "",
            "TXT Files (*.txt);;All Files (*)"
        )
        if file_path:
            self.files[key] = file_path
            self.ui_labels[key].setText(f"{self.file_labels[key]}: {file_path}")
        else:
            self.files[key] = None
            self.ui_labels[key].setText(f"{self.file_labels[key]}: Not selected")

    def get_files(self):
        return self.files

class WindowPicker(QDialog):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Select Remote Call Window")
        self.resize(400, 300)
        self.selected_window = None

        layout = QVBoxLayout()
        
        self.label = QLabel("Select the window to analyze:")
        layout.addWidget(self.label)

        # 1. Enumerate Windows
        self.list_widget = QListWidget()
        self.refresh_window_list()
        self.list_widget.itemClicked.connect(self.preview_window)
        layout.addWidget(self.list_widget)

        # 2. Controls
        btn_layout = QHBoxLayout()
        self.refresh_btn = QPushButton("Refresh List")
        self.refresh_btn.clicked.connect(self.refresh_window_list)
        
        self.ok_btn = QPushButton("Confirm Selection")
        self.ok_btn.clicked.connect(self.accept_selection)
        
        btn_layout.addWidget(self.refresh_btn)
        btn_layout.addWidget(self.ok_btn)
        layout.addLayout(btn_layout)

        self.setLayout(layout)

    def refresh_window_list(self):
        """Filters out invisible/utility windows and populates the list."""
        self.list_widget.clear()
        # Filter for windows that have titles and are likely UI windows
        self.all_windows = [w for w in gw.getAllWindows() if w.title and w.width > 0]
        for w in self.all_windows:
            self.list_widget.addItem(w.title)

    def preview_window(self, item):
        """Brings the clicked window to the front so the user can verify it."""
        try:
            target = next(w for w in self.all_windows if w.title == item.text())
            target.activate()
            target.restore() # Un-minimize if necessary
        except Exception:
            pass # Handle cases where window might have closed

    def accept_selection(self):
        if self.list_widget.currentItem():
            title = self.list_widget.currentItem().text()
            self.selected_window = next(w for w in self.all_windows if w.title == title)
            self.accept()

    def get_window_data(self):
        """Returns the window object and its initial coordinates."""
        if self.selected_window:
            return self.selected_window, self.selected_window._rect
        return None, None
    
class StopControlWindow(QWidget):
    def __init__(self, stop_callback):
        super().__init__()
        self.stop_callback = stop_callback
        self.initUI()

    def initUI(self):
        self.setWindowTitle('Control')
        # Window always on top and compact
        self.setWindowFlags(Qt.WindowStaysOnTopHint | Qt.Tool)
        self.setFixedSize(160, 110)

        layout = QVBoxLayout()

        layout.setContentsMargins(5, 5, 5, 5) # Reduz as margens para maximizar espaço
        layout.setSpacing(5)

        # --- Status Indicator ---
        status_layout = QHBoxLayout()
        status_layout.setAlignment(Qt.AlignCenter)

        self.led_indicator = QLabel()
        self.led_indicator.setFixedSize(10, 10)
        self.led_indicator.setStyleSheet("background-color: #00FF00; border-radius: 5px;")

        self.status_label = QLabel("A correr...")
        self.status_label.setStyleSheet("color: #555555; font-size: 11px; font-weight: bold;")
        status_layout.addWidget(self.led_indicator)
        status_layout.addWidget(self.status_label)

        # --- Alert Layout ---
        self.alert_layout = QHBoxLayout()
        self.alert_layout.setAlignment(Qt.AlignCenter)

        self.alert_led = QLabel()
        self.alert_led.setFixedSize(12, 12)
        self.alert_led.setStyleSheet("background-color: #00C853; border-radius: 6px;")

        self.alert_label = QLabel("Sinais normais")
        self.alert_label.setStyleSheet("color: #555555; font-size: 10px;")
        self.alert_label.setWordWrap(True)

        self.alert_layout.addWidget(self.alert_led)
        self.alert_layout.addWidget(self.alert_label)

        # --- Note Button ---
        self.note_button = QPushButton('📝 ADICIONAR NOTA')
        self.note_button.setStyleSheet("""
            QPushButton {
                background-color: #0078D7; 
                color: white; 
                font-size: 10px; 
                font-weight: bold; 
                height: 22px;
                border-radius: 3px;
            }
            QPushButton:hover { background-color: #005A9E; }
        """)
        self.note_button.clicked.connect(self.add_note_popup)

        # --- STOP Button ---
        self.stop_button = QPushButton('STOP PLATFORM')
        self.stop_button.setStyleSheet("background-color: red; color: white; font-weight: bold;")
        self.stop_button.clicked.connect(self.stop_callback)

       
        
        layout.addLayout(status_layout)
        layout.addLayout(self.alert_layout)
        layout.addWidget(self.note_button)
        layout.addWidget(self.stop_button)
        self.setLayout(layout)

    def update_biofeedback(self, alert_level, message=None, details=None):
        """
        Updates the traffic-light biosignal indicator.
        alert_level: 0 = normal (green), 1 = mild (yellow), 2 = critical (red)
        """
        colors = {0: "#00C853", 1: "#FFD600", 2: "#D50000"}
        default_messages = {0: "Sinais normais", 1: "Alerta ligeiro", 2: "Desvio crítico"}

        color = colors.get(alert_level, colors[0])
        text = message or default_messages.get(alert_level, default_messages[0])

        self.alert_led.setStyleSheet(f"background-color: {color}; border-radius: 6px;")
        self.alert_label.setText(text)

        tooltip = details or ""
        self.alert_led.setToolTip(tooltip)
        self.alert_label.setToolTip(tooltip)

    def add_note_popup(self):
        # Abre a caixa nativa do Windows/Mac para input de texto
        dialog = QInputDialog(self)
        dialog.setWindowTitle('Nova Nota')
        dialog.setLabelText('Escreva a observação:')
        
        dialog.setWindowModality(Qt.NonModal)

        def on_accepted():
            text = dialog.textValue()
            if text.strip():
                now = datetime.now()
                timestamp = now.strftime("%Y-%m-%d %H:%M:%S")
                log_line = f"[{timestamp}] - {text.strip()}\n"
                
                try:
                    filepath = os.path.join(os.getcwd(), "log_notas.txt")
                    with open(filepath, "a", encoding="utf-8") as file:
                        file.write(log_line)
                except Exception as e:
                    print(f"Erro ao guardar nota: {e}")

        dialog.accepted.connect(on_accepted)
        dialog.show()
