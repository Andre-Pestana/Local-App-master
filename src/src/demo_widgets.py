# demo_widgets.py

import math
from PyQt5.QtWidgets import QWidget, QVBoxLayout, QHBoxLayout, QLabel
from PyQt5.QtCore import Qt, QPropertyAnimation, pyqtProperty, QPointF, QTimer
from PyQt5.QtGui import QPainter, QColor, QLinearGradient, QPixmap, QPen, QBrush, QFont


class PulsingHeart(QLabel):
    """A heart icon that scales up and down when a beat occurs."""
    def __init__(self, parent=None):
        super().__init__(parent)
        # Load a heart icon – replace with your own image path
        self.original_pixmap = QPixmap("heart_icon.png")
        if self.original_pixmap.isNull():
            # Fallback: draw a red heart using text
            self.setText("❤️")
            self.setFont(QFont("Arial", 72))
            self.setStyleSheet("color: red;")
        else:
            self.setPixmap(self.original_pixmap.scaled(120, 120, Qt.KeepAspectRatio, Qt.SmoothTransformation))
        self._scale = 1.0
        self.animation = QPropertyAnimation(self, b"scale")
        self.animation.setDuration(300)
        self.animation.setEasingCurve(Qt.OutElastic)

    def get_scale(self):
        return self._scale

    def set_scale(self, scale):
        self._scale = scale
        if not self.original_pixmap.isNull():
            new_size = int(120 * scale)
            self.setPixmap(self.original_pixmap.scaled(new_size, new_size, Qt.KeepAspectRatio, Qt.SmoothTransformation))
        else:
            # For text fallback, we adjust font size
            font = self.font()
            font.setPointSize(int(72 * scale))
            self.setFont(font)

    scale = pyqtProperty(float, get_scale, set_scale)

    def beat(self):
        """Call this each time a heartbeat is detected."""
        self.animation.setStartValue(1.4)
        self.animation.setEndValue(1.0)
        self.animation.start()


class StressMeter(QWidget):
    """A horizontal bar that changes colour based on stress level (0.0–1.0)."""
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMinimumHeight(40)
        self.setMaximumHeight(40)
        self.value = 0.0

    def set_stress(self, val):
        self.value = max(0.0, min(1.0, val))
        self.update()

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)

        rect = self.rect().adjusted(2, 2, -2, -2)
        # Background
        painter.fillRect(rect, QColor(240, 240, 240))

        # Filled portion
        fill_width = rect.width() * self.value
        fill_rect = rect.adjusted(0, 0, -int(rect.width() - fill_width), 0)
        if fill_rect.width() > 0:
            gradient = QLinearGradient(rect.topLeft(), rect.topRight())
            gradient.setColorAt(0.0, QColor(0, 200, 0))    # green
            gradient.setColorAt(0.5, QColor(255, 255, 0))  # yellow
            gradient.setColorAt(1.0, QColor(200, 0, 0))    # red
            painter.fillRect(fill_rect, gradient)

        # Border
        painter.setPen(QPen(Qt.darkGray, 1))
        painter.drawRect(rect)

        # Label
        painter.setPen(Qt.black)
        painter.setFont(QFont("Arial", 10))
        painter.drawText(rect, Qt.AlignCenter, f"Stress: {int(self.value*100)}%")


class BreathingWave(QWidget):
    """A scrolling sine wave that represents breathing rate and depth."""
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMinimumHeight(120)
        self.setMaximumHeight(120)
        self.points = []
        self.amplitude = 20
        self.frequency = 0.02   # waves per pixel
        self.phase = 0.0
        self.timer = QTimer()
        self.timer.timeout.connect(self.update_phase)
        self.timer.start(50)     # update every 50 ms

    def update_phase(self):
        self.phase += 0.1
        self.update()

    def set_breathing(self, rate, depth):
        """rate in breaths per minute, depth as relative amplitude (0-1)."""
        # Convert rate to frequency (waves per pixel) – depends on widget width
        # For simplicity, we just adjust frequency, but you can map properly.
        self.frequency = rate / 600.0   # tweak this scaling
        self.amplitude = depth * 30

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)
        w = self.width()
        h = self.height()
        mid_y = h / 2

        # Draw axis line
        painter.setPen(QPen(Qt.lightGray, 1, Qt.DashLine))
        painter.drawLine(0, mid_y, w, mid_y)

        # Draw wave
        painter.setPen(QPen(QColor(0, 120, 215), 3))
        path = []
        for x in range(0, w, 2):
            y = mid_y + self.amplitude * math.sin(x * self.frequency + self.phase)
            path.append(QPointF(x, y))
        painter.drawPolyline(*path)


class DemoContainer(QWidget):
    """Main container that holds all demo widgets and provides update methods."""
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setStyleSheet("background-color: #2b2b2b; border-radius: 10px;")
        layout = QVBoxLayout()

        # Title
        title = QLabel("Live Physiological Feedback")
        title.setAlignment(Qt.AlignCenter)
        title.setStyleSheet("color: white; font-size: 24px; font-weight: bold; padding: 10px;")
        layout.addWidget(title)

        # Heart and stress in a horizontal row
        row1 = QHBoxLayout()
        self.heart = PulsingHeart()
        self.stress_meter = StressMeter()
        row1.addWidget(self.heart, alignment=Qt.AlignCenter)
        row1.addWidget(self.stress_meter)
        layout.addLayout(row1)

        # Breathing wave
        self.breathing_wave = BreathingWave()
        layout.addWidget(self.breathing_wave)

        self.setLayout(layout)

    def heartbeat(self):
        self.heart.beat()

    def update_stress(self, value):
        self.stress_meter.set_stress(value)

    def update_breathing(self, rate, depth=0.5):
        self.breathing_wave.set_breathing(rate, depth)