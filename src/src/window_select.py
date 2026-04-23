"""
Filename: window_select.py
Author: André Pestana

Copyright (C) 2026 André Pestana

This software is the property of André Pestana. 
All other use, distribution, or modification is prohibited without written permission from the author.

Unauthorized use, distribution, or modification of this software is a violation of applicable laws.
"""

import pygetwindow as gw
from PyQt5.QtWidgets import QInputDialog
from config import logger_main


class WindowSelector:
    """Helper list open windows and let the user pick one."""

    @staticmethod
    def list_open_windows():
        """Return a list of non-empty window titles."""
        logger_main.debug("Listing open windows for selection...")
        windows = gw.getAllWindows()
        titles = []

        for w in windows:
            title = w.title.strip()
            if title:
                titles.append(title)

        logger_main.debug(f"Found {len(titles)} windows with titles.")
        return titles

    @staticmethod
    def select_window_title(parent=None):
        """
        Show a dialog with all open window titles and let the user choose one.
        Returns the selected title string, or None if cancelled.
        """
        titles = WindowSelector.list_open_windows()
        if not titles:
            logger_main.error("No open windows with titles found.")
            return None

        title, ok = QInputDialog.getItem(
            parent,
            "Select Window",
            "Choose a window to capture:",
            titles,
            0,      # initial index
            False   # editable = False
        )
        if ok:
            logger_main.debug(f"User selected window title: {title!r}")
            return title.strip() or None

        logger_main.debug("Window selection cancelled by user.")
        return None
