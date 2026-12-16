"""Open the selected USB camera on Raspberry Pi."""

import os
import sys
from pathlib import Path

if sys.platform.startswith("linux"):
    os.environ.setdefault("OPENCV_VIDEOIO_V4L_SELECT_TIMEOUT", "2")

import cv2
import numpy as np


RECORD_FPS = 15
READ_TIMEOUT_NS = 180_000_000


class PracticeError(Exception):
    pass


def bgr_frame(image):
    """Convert legitimate webcam formats to the form used by MoveNet and the preview."""
    if image is None or not image.size or image.dtype != np.uint8:
        return None
    if image.ndim == 2 or (image.ndim == 3 and image.shape[2] == 1):
        return cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    if image.ndim == 3 and image.shape[2] == 4:
        return cv2.cvtColor(image, cv2.COLOR_BGRA2BGR)
    if image.ndim == 3 and image.shape[2] == 3:
        return image
    return None


class CameraReader:
    def __init__(self, camera, wait_for_frame):
        self.camera = camera
        self.wait_for_frame = wait_for_frame
        self.started = False

    def read(self):
        # V4L2 waitAny initializes an unopened stream by grabbing its first buffer
        # before polling. With a one-buffer queue, return that buffer to the driver
        # first, otherwise the poll can wait forever for a second queued buffer.
        if not self.started:
            ok, image = self.camera.read()
            self.started = bool(ok)
            return ok, image
        if self.wait_for_frame is not None:
            try:
                ready, indexes = self.wait_for_frame([self.camera], READ_TIMEOUT_NS)
            except cv2.error as error:
                # A distro may expose the API without implementing it for this backend.
                if error.code != cv2.Error.StsNotImplemented:
                    raise
                self.wait_for_frame = None
            else:
                # waitAny already grabbed the frame. A second grab can block or skip it.
                return self.camera.retrieve() if ready and len(indexes) else (False, None)
        return self.camera.read()

    def release(self):
        self.camera.release()


def _windows_camera_names():
    """Windows에서 연결된 실제 카메라 장치 이름 목록을 조회합니다."""
    if not sys.platform.startswith("win"):
        return []
    try:
        import subprocess
        cmd = [
            "powershell", "-NoProfile", "-Command",
            "Get-PnpDevice -Class Camera,Image -Status OK | Select-Object -ExpandProperty FriendlyName"
        ]
        out = subprocess.check_output(cmd, timeout=3, text=True, stderr=subprocess.DEVNULL, creationflags=0x08000000)
        return [line.strip() for line in out.splitlines() if line.strip()]
    except Exception:
        return []


def enumerate_cameras(max_index=12):
    """연결된 실제 웹캠 목록([{id, label}])을 반환합니다."""
    found = []
    linux = sys.platform.startswith("linux")
    if linux:
        usb_devices = sorted(Path("/dev/v4l/by-id").glob("usb-*-video-index0"))
        for idx, dev in enumerate(usb_devices):
            found.append({"id": str(dev), "label": f"USB 카메라 {idx + 1} ({dev.name[:28]})"})
        if found:
            return found

    win = sys.platform.startswith("win")
    win_names = _windows_camera_names() if win else []
    backend = cv2.CAP_V4L2 if linux else (cv2.CAP_DSHOW if win and hasattr(cv2, "CAP_DSHOW") else cv2.CAP_ANY)

    for idx in range(max_index):
        if win and win_names and idx >= len(win_names):
            break
        cap = cv2.VideoCapture(idx, backend)
        if not cap.isOpened():
            cap.release()
            continue
        try:
            # 640x480 기본값 대신 지원 해상도 확인 (1080p -> 720p)
            cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1920)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 1080)
            ok, frame = cap.read()
            if not ok or frame is None or frame.size == 0:
                continue
            h, w = frame.shape[:2]
            friendly = win_names[idx] if idx < len(win_names) else ""
            base_name = friendly or f"카메라 {idx + 1}"
            res = f" · {w}x{h}" if w > 0 and h > 0 else ""
            role_hint = " (정면 권장)" if len(found) == 0 else " (보조)"
            found.append({"id": str(idx), "label": f"{base_name}{role_hint}{res}"})
        finally:
            cap.release()
    return found

def open_camera(native_format=False, device_override=None):
    linux = sys.platform.startswith("linux")
    device_name = (str(device_override).strip() if device_override not in (None, "", "auto") else None) or os.environ.get("BEATSYNC_CAMERA")
    if not device_name and linux:
        usb_devices = sorted(Path("/dev/v4l/by-id").glob("usb-*-video-index0"))
        if usb_devices:
            device_name = str(usb_devices[0])
    device_name = device_name or "0"
    device = int(device_name) if device_name.isdecimal() else device_name
    if linux:
        backends = [cv2.CAP_V4L2]
    elif sys.platform.startswith("win") and hasattr(cv2, "CAP_DSHOW"):
        backends = [cv2.CAP_DSHOW, cv2.CAP_ANY]
    else:
        backends = [cv2.CAP_ANY]

    camera = None
    for backend in backends:
        candidate = cv2.VideoCapture(device, backend)
        if candidate.isOpened():
            camera = candidate
            break
        candidate.release()

    if camera is None:
        raise PracticeError(
            f"USB 웹캠({device_name})을 열 수 없습니다. 연결, 권한과 카메라를 쓰는 다른 프로그램을 확인하세요."
        )
    try:
        if not native_format:
            target_w, target_h = (1280, 720) if (os.cpu_count() or 4) >= 6 else (640, 480)
            camera.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
            camera.set(cv2.CAP_PROP_FRAME_WIDTH, target_w)
            camera.set(cv2.CAP_PROP_FRAME_HEIGHT, target_h)
            camera.set(cv2.CAP_PROP_FPS, RECORD_FPS)
        if linux:
            # Drivers may decline this hint. Inference always consumes the latest slot.
            camera.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        wait_for_frame = getattr(cv2.VideoCapture, "waitAny", None) if linux else None
        return CameraReader(camera, wait_for_frame)
    except Exception:
        camera.release()
        raise
