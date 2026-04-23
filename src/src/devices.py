import cv2
from cv2_enumerate_cameras import enumerate_cameras
import pyaudio



print("=== Microphones (PyAudio) ===")
p = pyaudio.PyAudio()
num_devices = p.get_device_count()
for i in range(num_devices):
    info = p.get_device_info_by_index(i)
    if info['maxInputChannels'] > 0:
        print(f"Index {i}: {info['name']} (channels: {info['maxInputChannels']})")
p.terminate()


print("=== Cameras (using cv2-enumerate-cameras) ===")
for camera_info in enumerate_cameras():
    print(f"Index: {camera_info.index}, Name: {camera_info.name}, VID: {getattr(camera_info, 'vid', 'N/A')}, PID: {getattr(camera_info, 'pid', 'N/A')}")
print("")