import win32gui
import win32ui
import win32con
from ctypes import windll
import time

def window_capture(title):
    hwnd = win32gui.FindWindow(None, title)
    if not hwnd:
        return None
    
    win32gui.ShowWindow(hwnd, win32con.SW_RESTORE)
    left, top, right, bot = win32gui.GetClientRect(hwnd)
    w, h = right - left, bot - top
    
    hwndDC = win32gui.GetWindowDC(hwnd)
    mfcDC = win32ui.CreateDCFromHandle(hwndDC)
    saveDC = mfcDC.CreateCompatibleDC()
    saveBitMap = win32ui.CreateBitmap()
    saveBitMap.CreateCompatibleBitmap(mfcDC, w, h)
    saveDC.SelectObject(saveBitMap)
    
    result = windll.user32.PrintWindow(hwnd, saveDC.GetSafeHdc(), 2)
    
    # Cleanup (minimal)
    win32gui.DeleteObject(saveBitMap.GetHandle())
    saveDC.DeleteDC()
    mfcDC.DeleteDC()
    win32gui.ReleaseDC(hwnd, hwndDC)
    
    return result == 1, w, h

# Continuous test
title = 'Jami'  # Open first!
print(f"Testing continuous capture of '{title}'... Press Ctrl+C to stop.")

fps_counter = 0
start_time = time.time()
try:
    while True:
        success, w, h = window_capture(title)
        if success:
            fps_counter += 1
        else:
            print("Capture failed!")
        
        if time.time() - start_time >= 1.0:
            print(f"Live: Success={success}, Size={w}x{h}, FPS={fps_counter:.1f}")
            fps_counter = 0
            start_time = time.time()
        time.sleep(0.005)  # ~30 FPS target
except KeyboardInterrupt:
    print("Stopped.")
