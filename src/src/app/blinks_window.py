"""
Filename: blinks_window.py
Author: Susana Medeiros

Copyright (C) 2023 Diogo Ramalho

This software is the property of Diogo Ramalho. Use, distribution, and modification of this code are exclusively permitted
to individuals affiliated with the Institute of Systems and Robotics. All other use, distribution, or modification is
prohibited without written permission from the author.

Unauthorized use, distribution, or modification of this software is a violation of applicable laws.
"""
# Get base directory
from config import BASE_DIR
from config import logger_process

import os
import json
from datetime import datetime
from typing import Dict, Any
import numpy as np

from PyQt5.QtWidgets import (
    QWidget,
    QVBoxLayout,
    QHBoxLayout,
    QGroupBox,
    QGridLayout,
    QLabel,
    QScrollArea
)
from PyQt5.QtCore import QTimer, Qt
from matplotlib.figure import Figure
from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg as FigureCanvas

class BlinksWindow(QWidget):
    """
    BlinksWindow class is responsible for displaying blink curves and blink features in real-time:
        - Shows a plot of extracted blink curves for both eyes.
        - Provides a scrollable panel of blink-related statistics.
        - Updates the plot and features asynchronously using a queue.

    Attributes:
        features_dict (Dict[str, Dict[str, Any]]): Stores the initial blink features dictionary passed to the window.
        feature_labels (Dict[str, QLabel]): Stores QLabel widgets for each blink feature for dynamic updates.
        features_layout (QVBoxLayout): Layout for organizing the scrollable feature labels.
        canvas (FigureCanvas): Matplotlib canvas used for plotting blink curves.
        figure (Figure): Matplotlib figure object for plotting.
        ax (Axes): Matplotlib axes used to draw the blink curves.
        prediction_curve_handle (Line2D | None): Handle to the main prediction curve, used for updating/removing the line.
        features_queue (Any): Queue used to fetch asynchronous feature updates.
        timer (QTimer): Timer that periodically triggers `fetch_updates` to refresh the display.
        plot_flag (bool): Flag indicating whether the plot should be shown. If False, only features are updated.
    """
    def __init__(
            self, 
            blink_features: Dict[str, Dict[str, Any]], 
            features_queue: Any,
            plot_flag: bool
            ):
        """
        Initialize BlinksWindow.
        This window displays:
            - A plot of extracted blink curves for both eyes.
            - Scrollable feature labels showing blink-related statistics.
        The structrue for the showing features is given by a src/configs/blink_struture_features.json

        Args:
            blink_features (Dict[str, Dict[str, Any]]):
                Dictionary containing blink features. Each feature must have a 'description' and statistics
                such as 'mean' or 'total'.
            features_queue (Any):
                Queue for asynchronously receiving feature updates.
            plot_flag (bool, optional):
                Flag to enable or disable showing the plot canvas. If False, the plot is not displayed, but features are still updated.
        """
        super().__init__()

        # Set plot flag
        self.plot_flag = plot_flag

        # Set Window structure
        self.setWindowTitle("Blinks Features Window")
        self.setGeometry(100, 100, 600, 800)

        # Set variables to store features dict and widgets
        self.features_dict = blink_features
        self.feature_labels = {}

        # -------- MAIN LAYOUT (split horizontally: left=plot, right=features) ----------
        main_layout = QHBoxLayout(self)

        # ========== LEFT: Matplotlib Plot ==========
        self.figure = Figure(figsize=(6, 6))
        self.canvas = FigureCanvas(self.figure)
        self.ax = self.figure.add_subplot(111)
        self.ax.set_title("Extracted Blink Curves - Both Eyes")
        self.ax.set_xlabel("Time (s)")
        self.ax.set_ylabel("Filtered Blink Curves")
        #self.ax.set_ylim(0,1.02)
        
        # Initialize empty line and handle for updates
        self.ax.plot(
            [],
            [], 
            color="#66425B", 
            alpha=0.7, 
            label = "Right Eye"
            )
        self.ax.plot(
            [],
            [],  
            color="#1F5E9D", 
            alpha=0.7, 
            label = "Left Eye")
        self.ax.plot(
            [], 
            [],  
            color="#B67547", 
            alpha=0.9, 
            linewidth = 3, 
            label = "Mean Curve (Both Eyes)"
            )
        self.ax.legend()  # only called once

        self.prediction_curve_handle = None

        main_layout.addWidget(self.canvas, stretch=1)  # bigger space for plot

        # ========== RIGHT: Features (scrollable) ==========
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)

        container = QWidget()
        self.features_layout = QVBoxLayout(container)
        self.features_layout.setAlignment(Qt.AlignTop)

        # === Logical structure for plots or feature grouping ===
        with open(os.path.join(BASE_DIR, "configs/blink_structure_features.json"), "r", encoding="utf-8") as f:
            structure_features = json.load(f)

        for group_name, feature_keys in structure_features.items():
            group_box = QGroupBox(group_name)
            vbox = QVBoxLayout()

            for feature in feature_keys:
                feature_content = self.features_dict[feature]
                if "mean" in feature_content:
                    value = feature_content["mean"]
                    stat = "mean"
                elif "total" in feature_content:
                    value = feature_content["total"]
                    stat = "total"
                else:
                    continue

                label = QLabel(f"{feature} ({stat}): {value}")
                vbox.addWidget(label)
                self.feature_labels[feature] = label

            group_box.setLayout(vbox)
            self.features_layout.addWidget(group_box)

        scroll.setWidget(container)
        main_layout.addWidget(scroll, stretch=1)  # smaller space for features

        # Handle updates
        self.features_queue = features_queue
        self.timer = QTimer(self)
        self.timer.timeout.connect(self.fetch_updates)
        self.timer.start(1000)  # check every 1s

        # Display window
        if self.plot_flag:
            self.show()

        logger_process.debug("Finish setting up blinks window.")
    
    def fetch_updates(
            self
            ) -> None:
        """
        Fetch updates from the features queue and refresh the window.
        This method checks the features queue for new data. For each item:
            - Updates the blink curves plot for the corresponding eye.
            - Updates the feature labels if new blink feature statistics are available.

        Each queue item is expected to be a tuple:
            blink_curve (np.ndarray): Array of blink curve values for one eye or prediction.
            time_vector (np.ndarray): Corresponding time vector for the blink curve.
            blink_features (Dict[str, Dict[str, Any]] | None): Updated blink features to display.
            eye (str): One of 'right', 'left', or 'predicted', indicating which curve to update.
        """
        while not self.features_queue.empty():
            blink_curve, time_vector, blink_features, eye = self.features_queue.get()
            self.update_curves(
                blink_curve = blink_curve, 
                time_vector = time_vector, 
                eye         = eye
                )
            if blink_features is not None:
                self.update_widgets(
                    blink_features = blink_features
                    )

    def update_curves(
            self,
            blink_curve: np.ndarray,
            time_vector: np.ndarray,
            eye:str = "predicted"
            ) -> None:
        """
        Update the blink curves plot for a specific eye or combined prediction.
        Args:
            blink_curve (np.ndarray): Array of blink curve values to plot.
            time_vector (np.ndarray): Time vector corresponding to the blink curve.
            eye (str, optional): Indicates which curve to update; one of 'right', 'left', or 'predicted'. Defaults to 'predicted'.
        """
        time_vector = time_vector - time_vector[0]
        if eye == 'right':
            self.ax.plot(
                time_vector, 
                blink_curve, 
                color="#66425B", 
                alpha=0.7, 
                label = "Right Eye"
                )
        elif eye == 'left':
            self.ax.plot(
                time_vector, 
                blink_curve, 
                color="#1F5E9D", 
                alpha=0.7, 
                label = "Left Eye"
                )
        else:
            if self.prediction_curve_handle is not None:
                self.prediction_curve_handle.remove()
            self.prediction_curve_handle, = self.ax.plot(
                time_vector, 
                blink_curve, 
                color="#B67547", 
                linewidth = 3, 
                alpha=0.9, 
                label = "Prediction Curve (Both Eyes)"
                )
        
        if self.plot_flag:
            self.canvas.draw()
    
    def update_widgets(
            self, 
            blink_features: Dict[str, Dict[str, Any]]
            ) -> None:
        """
        Updates the displayed feature labels with the latest blink statistics.
        Iterates over the provided blink_features dictionary and updates the corresponding QLabel text for each feature.
        Each feature is expected to have a 'description' and one or more statistics, such as 'mean' or 'total'.

        Args:
            blink_features (Dict[str, Dict[str, Any]]): Dictionary of updated blink features.
                Each key is a feature name, and its value is another dictionary containing:
                    - 'description' (str): Human-readable description of the feature.
                    - 'mean' (float, optional): Mean value of the feature, if available.
                    - 'total' (int, optional): Total value of the feature, if available.
        """
        for feature, feature_content in blink_features.items():
            if feature in self.feature_labels:
                if "mean" in feature_content:
                    value = feature_content["mean"]
                    stat = "mean"
                if "total" in feature_content:
                    value = feature_content["total"]
                    stat = "total"
                self.feature_labels[feature].setText(f"{feature} ({stat}): {value}")

    def save_plot(
            self,
            subject_data: Dict
            ) -> None:
        """
        Save the current blink curves plot to a PNG file.
        The plot is saved in the `data/processed/images` folder under the base directory, with a filename containing the subject ID and the current timestamp.

        Args:
            subject_data (dict): Dictionary containing information about the subject, 
                must include the key 'subject_id'.
        """
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        subject_id = subject_data.get('subject_id', 'unknown')
        sink_path = f"{BASE_DIR}/data/processed/images/BlinkCurves_{subject_id}_{timestamp}.png"
        self.figure.savefig(sink_path, dpi=100)

        logger_process.debug(f"Saved plot 'BlinkCurves' in {sink_path}")

    def close_window(
            self
            ):
        """
        Stop the update timer and close the BlinksWindow.
        This method stops the QTimer responsible for periodically fetching feature updates from the features queue and then closes the QWidget window.
        """
        self.timer.stop()
        self.close()


