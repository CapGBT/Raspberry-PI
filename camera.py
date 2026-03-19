"""
Camera module for capturing frames from a USB webcam via OpenCV.
"""

import cv2


class Camera:
    """Manages a USB webcam connection using OpenCV."""

    def __init__(self, device_index=0, width=640, height=480):
        """
        Args:
            device_index: USB camera device index (usually 0).
            width: Capture width in pixels.
            height: Capture height in pixels.
        """
        self.cap = cv2.VideoCapture(device_index)

        if not self.cap.isOpened():
            raise RuntimeError(f"[Camera] Failed to open camera at index {device_index}")

        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)

        actual_w = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        actual_h = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        print(f"[Camera] Opened camera {device_index} at {actual_w}x{actual_h}")

    def read(self):
        """Read a single frame from the camera. Returns numpy array or None."""
        ret, frame = self.cap.read()
        if not ret:
            print("[Camera] Failed to read frame")
            return None
        return frame

    def release(self):
        """Release the camera."""
        self.cap.release()
        print("[Camera] Released")