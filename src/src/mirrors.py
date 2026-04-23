import sys
import subprocess
import platform
from PyQt5.QtWidgets import (QApplication, QDialog, QVBoxLayout, QHBoxLayout, 
                             QRadioButton, QLabel, QComboBox, QPushButton, 
                             QMessageBox, QFrame)
from PyQt5.QtCore import Qt
import pygetwindow as gw
import obsws_python as obs


# Placeholder functions (replace with yours)
def setup_remote_video_audio(window_title: str):
    """
    Mirrors VIDEO (window) + AUDIO (app) to OBS VirtualCam + VirtualMic.
    
    Args:
        window_title: Exact window title (e.g. "Zoom Meeting - João Prazeres")
    """
    
    # 1. Connect to OBS WebSocket (OBS → Tools → WebSocket Server → Enable)
    try:
        ws = obs.ReqClient(host='localhost', port=4455, password='pestanoide')
        print("Connected to OBS WebSocket")
    except:
        print("OBS WebSocket not running. OBS → Tools → WebSocket Server → Enable")
        sys.exit(1)
    
    # 2. Verify/create window exists
    windows = gw.getWindowsWithTitle(window_title)
    if not windows:
        print(f"No window found: '{window_title}'")
        print("Available windows:")
        for w in gw.getAllWindows():
            if w.visible:
                print(f"  - {w.title}")
        sys.exit(1)
    
    target = windows[0]
    print(f"Found window: {target.title}")
    
    # 3. Create dedicated scene
    scene_name = f"CallMirror_{target.title[:30]}"
    try:
        ws.call('CreateScene', {'sceneName': scene_name})
    except:
        pass  # Scene may exist
    ws.call('SetCurrentProgramScene', {'sceneName': scene_name})
    
    # 4. VIDEO: Add Window Capture source
    source_video = "CallVideo"
    ws.call('CreateInput', {
        'sceneName': scene_name,
        'inputName': source_video,
        'inputKind': 'windows_capture',  # Windows Graphics Capture (best)
        'inputSettings': {
            'window': target.title,
            'match_title': True,
            'match_priority': 'title_match'
        }
    })
    
    # Scale to fill
    sources = ws.call('GetSourcesList')
    source_id = next((s.sceneItemId for s in sources.getSources() if s.name == source_video), None)
    if source_id:
        ws.call('SetSceneItemTransform', {
            'sceneName': scene_name,
            'sceneItemId': source_id,
            'sceneItemTransform': {'bounds': {'x': 1920, 'y': 1080}}
        })
    
    # 5. AUDIO: Add Application Audio Capture (OBS 28+)
    source_audio = "CallAudio"
    ws.call('CreateInput', {
        'sceneName': scene_name,
        'inputName': source_audio,
        'inputKind': 'application_audio_capture',
        'inputSettings': {'process': 'chrome.exe'}  # Change to 'zoom.exe', etc.
    })
    
    # 6. Start Virtual Camera
    ws.call('StartVirtualCamera')
    
    # 7. Create Virtual Microphone (Audio Monitor)
    monitor_name = "OBS Virtual Mic"
    try:
        ws.call('CreateInput', {
            'sceneName': scene_name,
            'inputName': monitor_name,
            'inputKind': 'audio_output_capture'
        })
        ws.call('SetInputAudioMonitorType', {
            'inputName': monitor_name,
            'monitorType': 0  # Monitor + mute output (no feedback)
        })
    except:
        print("Audio monitor already exists")
    
    print(f"""
MIRRORING COMPLETE
======================
Video: OBS Virtual Camera
Audio: OBS Virtual Mic / CABLE Output
Scene: {scene_name}
Window: {target.title}
    """)
    
    return ws, scene_name

def run_analysis(mode: str, window_title: str | None = None):
    cmd = subprocess.run(["python", "main_block.py"])
    if window_title:
        cmd.append(f"--window_title={window_title}")
    """
    # DETACHED subprocess (survives launcher closure)
    if platform.system() == "Windows":
        subprocess.Popen(cmd, creationflags=subprocess.DETACHED_PROCESS)
    else:
        subprocess.Popen(cmd, start_new_session=True)
        """


class ModeSelector(QDialog):
    """Step 1: Equivalent to StartupWindow - chooses Local vs Remote"""
    
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Acquisition Mode")
        self.setFixedSize(400, 200)
        
        layout = QVBoxLayout()
        
        layout.addWidget(QLabel("Select Acquisition Mode:"))
        
        self.mode_local = QRadioButton("Local Device")
        self.mode_remote = QRadioButton("Remote call")
        self.mode_local.setChecked(True)
        
        layout.addWidget(self.mode_local)
        layout.addWidget(self.mode_remote)
        
        btn_start = QPushButton("Next")
        btn_start.clicked.connect(self.accept)
        layout.addWidget(btn_start)
        
        self.setLayout(layout)
    
    def get_selected_mode(self):
        return "local" if self.mode_local.isChecked() else "remote"


class WindowSelectorDialog(QDialog):
    """Step 2: Shown only for Remote mode - lists windows"""
    
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Select Call Window")
        self.setFixedSize(500, 250)
        
        layout = QVBoxLayout()
        layout.addWidget(QLabel("Select window to mirror:"))
        
        self.cb_windows = QComboBox()
        self.refresh_windows()
        layout.addWidget(self.cb_windows)
        
        btn_frame = QHBoxLayout()
        btn_refresh = QPushButton("Refresh")
        btn_refresh.clicked.connect(self.refresh_windows)
        btn_start = QPushButton("Start Analysis")
        btn_start.clicked.connect(self.start_analysis)
        
        btn_frame.addWidget(btn_refresh)
        btn_frame.addStretch()
        btn_frame.addWidget(btn_start)
        layout.addLayout(btn_frame)
        
        self.setLayout(layout)
    
    def refresh_windows(self):
        titles = []
        for w in gw.getAllWindows():
            title = w.title.strip()
            if title:
                titles.append(title)
        self.cb_windows.clear()
        self.cb_windows.addItems(sorted(set(titles)))
    
    def get_selected_window(self):
        return self.cb_windows.currentText()

    def start_analysis(self):
        window_title = self.cb_windows.currentText()
        if not window_title:
            QMessageBox.warning(self, "No Window", "Please select a window to mirror.")
            return 
        
        try:
            #Setup OBS mirroring (VIDEO + AUDIO)
            setup_remote_video_audio(window_title)
            
            #Launch your analysis script
            run_analysis(mode="remote", window_title=window_title)
            
            #Close dialog (analysis runs independently)
            self.accept()
            
        except Exception as e:
            QMessageBox.critical(self, "Error", f"Mirroring failed:\n{e}")


class Launcher:
    """Main launcher - orchestrates the widget trading"""
    
    def __init__(self):
        self.app = QApplication(sys.argv)
    
    def run(self):
        # Step 1: Mode selection (like StartupWindow)
        mode_dialog = ModeSelector()
        if mode_dialog.exec_() != QDialog.Accepted:
            return
        
        mode = mode_dialog.get_selected_mode()
        
        if mode == "local":
            # Direct to processor (no intermediate dialogs)
            run_analysis(mode="local")
            
        elif mode == "remote":
            # Step 2: Window selector (conditional widget)
            window_dialog = WindowSelectorDialog()
            window_dialog.exec_()
        
        print("Launcher complete")


if __name__ == "__main__":
    launcher = Launcher()
    launcher.run()
