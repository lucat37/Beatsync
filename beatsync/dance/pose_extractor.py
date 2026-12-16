#!/usr/bin/env python3
"""BeatSync: 저장된 동영상에서 MoveNet 관절 CSV를 추출합니다.

Raspberry Pi OS 64-bit, LiteRT CPU 추론. 기본값은 초당 약 10개 샘플.
시간은 원본 프레임 번호 / 원본 FPS입니다. 일정 FPS(CFR) 영상을 사용하세요.
"""

import argparse
import csv
import math
import os
import sys
import tempfile
import threading
import time
from pathlib import Path

try:
    import cv2
    import numpy as np
except ImportError as error:
    raise SystemExit("NumPy/OpenCV가 없습니다. start_win.bat 또는 bash start.sh로 가상환경을 실행하세요.") from error

from beatsync.paths import MODELS_DIR
DEFAULT_MODEL = MODELS_DIR / "movenet_lightning_int8.tflite"
THUNDER_MODEL = MODELS_DIR / "movenet_thunder_int8.tflite"
ANIMATION_SAMPLE_FPS = 15.0

_MODEL_DOWNLOAD_URLS = {
    "movenet_lightning_int8.tflite": "https://tfhub.dev/google/lite-model/movenet/singlepose/lightning/tflite/int8/4?lite-format=tflite",
    "movenet_thunder_int8.tflite": "https://tfhub.dev/google/lite-model/movenet/singlepose/thunder/tflite/int8/4?lite-format=tflite",
    "pose_landmarker_heavy.task": "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_heavy/float16/latest/pose_landmarker_heavy.task",
    "pose_landmarker_full.task": "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_full/float16/latest/pose_landmarker_full.task",
}
_DOWNLOAD_LOCK = threading.Lock()


def _ensure_model_file(path: Path) -> Path:
    path = Path(path).expanduser().resolve()
    if path.is_file() and path.stat().st_size > 1024:
        return path
    url = _MODEL_DOWNLOAD_URLS.get(path.name)
    if not url:
        return path
    import urllib.request
    with _DOWNLOAD_LOCK:
        if path.is_file() and path.stat().st_size > 1024:
            return path
        path.parent.mkdir(parents=True, exist_ok=True)
        print(f"포즈 모델 내려받는 중: {path.name} ...", flush=True)
        tmp = path.with_suffix(path.suffix + ".part")
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "BeatSync/1.0"})
            with urllib.request.urlopen(req, timeout=120) as resp, tmp.open("wb") as out:
                while True:
                    chunk = resp.read(65536)
                    if not chunk:
                        break
                    out.write(chunk)
            os.replace(tmp, path)
            print(f"포즈 모델 준비 완료: {path.name}", flush=True)
        finally:
            tmp.unlink(missing_ok=True)
    return path


def default_inference_threads(role="general"):
    """플랫폼과 코어 수에 맞춰 추론 스레드 수를 자동 선택합니다 (BEATSYNC_THREADS 우선)."""
    env_val = os.environ.get("BEATSYNC_THREADS", "").strip()
    if env_val:
        try:
            parsed = int(env_val)
            if parsed >= 1:
                return min(parsed, max(4, os.cpu_count() or 4))
        except ValueError:
            pass
    cores = os.cpu_count() or 4
    if cores <= 4:
        if role == "live":
            return 2
        if role == "background":
            return 1
        return min(4, cores)
    if role == "live":
        return min(4, max(2, cores // 4))
    if role == "background":
        return min(4, max(2, cores // 4))
    return min(8, max(4, cores // 2))
KEYPOINT_NAMES = [
    "nose", "left_eye", "right_eye", "left_ear", "right_ear",
    "left_shoulder", "right_shoulder", "left_elbow", "right_elbow",
    "left_wrist", "right_wrist", "left_hip", "right_hip",
    "left_knee", "right_knee", "left_ankle", "right_ankle",
]

EXTRA_MP_KEYPOINT_NAMES = [
    "left_eye_inner", "left_eye_outer", "right_eye_inner", "right_eye_outer",
    "mouth_left", "mouth_right",
    "left_pinky", "right_pinky", "left_index", "right_index", "left_thumb", "right_thumb",
    "left_heel", "right_heel", "left_foot_index", "right_foot_index",
]

ALL_MP_KEYPOINT_NAMES = KEYPOINT_NAMES + EXTRA_MP_KEYPOINT_NAMES
_MP_CANONICAL_INDICES = [
    0, 2, 5, 7, 8, 11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28,
    1, 3, 4, 6, 9, 10, 17, 18, 19, 20, 21, 22, 29, 30, 31, 32,
]


def _system_ram_gb() -> float:
    try:
        if os.name == "nt":
            import ctypes

            class MEMORYSTATUSEX(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong),
                    ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("sullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]

            stat = MEMORYSTATUSEX()
            stat.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat)):
                return stat.ullTotalPhys / (1024 ** 3)
        else:
            meminfo = Path("/proc/meminfo")
            if meminfo.is_file():
                for line in meminfo.read_text(encoding="utf-8", errors="ignore").splitlines():
                    if line.startswith("MemTotal:"):
                        kb = int(line.split()[1])
                        return kb / (1024 ** 2)
    except Exception:
        pass
    return 0.0


def is_high_spec_host() -> bool:
    """권장 사양(x86_64/AMD64, 6코어 이상, RAM 8GB 이상) 여부를 판별합니다."""
    import platform

    arch = platform.machine().lower()
    if arch not in {"amd64", "x86_64", "x64"}:
        return False
    cores = os.cpu_count() or 0
    ram_gb = _system_ram_gb()
    return cores >= 6 and (ram_gb == 0.0 or ram_gb >= 7.5)


_POSE_BACKEND_CACHE: str | None = None
_POSE_BACKEND_LOCK = threading.Lock()


def select_pose_backend() -> str:
    """하드웨어 사양과 MediaPipe 실행 가능 여부를 확인해 'mediapipe' 또는 'movenet'을 선택합니다."""
    global _POSE_BACKEND_CACHE
    forced = os.environ.get("BEATSYNC_POSE_BACKEND", "auto").strip().lower()
    if forced in {"movenet", "17"}:
        return "movenet"

    with _POSE_BACKEND_LOCK:
        if _POSE_BACKEND_CACHE is not None and forced != "mediapipe":
            return _POSE_BACKEND_CACHE
        if forced == "mediapipe" or is_high_spec_host():
            try:
                import mediapipe as mp  # type: ignore

                pose_mod = getattr(getattr(mp, "solutions", None), "pose", None)
                if pose_mod is not None:
                    test_pose = pose_mod.Pose(
                        static_image_mode=True,
                        model_complexity=1,
                        min_detection_confidence=0.4,
                    )
                    test_pose.close()
                    _POSE_BACKEND_CACHE = "mediapipe"
                    return "mediapipe"
            except Exception:
                pass
        _POSE_BACKEND_CACHE = "movenet"
        return "movenet"


class _OneEuroSmoother:
    """적응형 One-Euro 필터: 정지 시 울렁거림(지터)을 억제하고 빠른 동작 시 지연을 최소화합니다."""

    def __init__(self, min_cutoff=1.4, beta=0.04, d_cutoff=1.0):
        self.min_cutoff = float(min_cutoff)
        self.beta = float(beta)
        self.d_cutoff = float(d_cutoff)
        self._x_prev = None
        self._dx_prev = None
        self._t_prev = None

    def reset(self):
        self._x_prev = None
        self._dx_prev = None
        self._t_prev = None

    @staticmethod
    def _alpha(cutoff, dt):
        tau = 1.0 / (2.0 * math.pi * cutoff)
        return 1.0 / (1.0 + tau / max(dt, 1e-4))

    def smooth(self, points: np.ndarray) -> np.ndarray:
        now = time.monotonic()
        if self._x_prev is None or self._x_prev.shape != points.shape or self._t_prev is None:
            self._x_prev = points.copy()
            self._dx_prev = np.zeros_like(points[:, :2])
            self._t_prev = now
            return points

        dt = max(1e-3, min(0.25, now - self._t_prev))
        self._t_prev = now
        out = points.copy()
        valid = (points[:, 2] > 0.15) & (self._x_prev[:, 2] > 0.15)
        if np.any(valid):
            dx = (points[valid, :2] - self._x_prev[valid, :2]) / dt
            a_d = self._alpha(self.d_cutoff, dt)
            dx_hat = a_d * dx + (1.0 - a_d) * self._dx_prev[valid]
            cutoff = self.min_cutoff + self.beta * np.abs(dx_hat)
            a = 1.0 / (1.0 + (1.0 / (2.0 * math.pi * cutoff)) / dt)
            out[valid, :2] = a * points[valid, :2] + (1.0 - a) * self._x_prev[valid, :2]
            self._dx_prev[valid] = dx_hat
        self._x_prev = out.copy()
        return out


def positive_float(value):
    value = float(value)
    if not math.isfinite(value) or value <= 0:
        raise argparse.ArgumentTypeError("0보다 큰 유한한 수를 입력하세요.")
    return value


class MoveNet:
    def __init__(self, model_path=DEFAULT_MODEL, threads=None, interpreter_class=None):
        model_path = _ensure_model_file(Path(model_path))
        if not model_path.is_file():
            raise FileNotFoundError(
                f"모델이 없습니다: {model_path}\npython -m beatsync.tools.download_model 을 먼저 실행하세요."
            )
        if threads is None:
            threads = default_inference_threads("general")
        max_threads = max(4, os.cpu_count() or 4)
        if not 1 <= threads <= max_threads:
            raise ValueError(f"--threads는 1~{max_threads} 사이여야 합니다.")
        if interpreter_class is None:
            try:
                from ai_edge_litert.interpreter import Interpreter
            except ImportError as error:
                try:
                    import tensorflow as tf
                    Interpreter = tf.lite.Interpreter
                except ImportError as tf_error:
                    raise RuntimeError(
                        "LiteRT 또는 TensorFlow를 불러올 수 없습니다. start_win.bat 또는 bash start.sh로 환경을 다시 설치하세요.\n"
                        f"원래 오류: {error}"
                    ) from tf_error
            interpreter_class = Interpreter

        try:
            if sys.platform.startswith("win") and not str(model_path).isascii():
                self.interpreter = interpreter_class(model_content=model_path.read_bytes(), num_threads=threads)
            else:
                self.interpreter = interpreter_class(model_path=str(model_path), num_threads=threads)
        except Exception:
            self.interpreter = interpreter_class(model_content=model_path.read_bytes(), num_threads=threads)
        self.interpreter.allocate_tensors()
        inputs = self.interpreter.get_input_details()
        outputs = self.interpreter.get_output_details()
        if len(inputs) != 1 or len(outputs) != 1:
            raise ValueError("입출력이 하나씩인 MoveNet SinglePose 모델이 필요합니다.")
        self.input = inputs[0]
        self.output = outputs[0]
        shape = tuple(int(x) for x in self.input["shape"])
        if len(shape) != 4 or shape[0] != 1 or shape[3] != 3 or shape[1] != shape[2]:
            raise ValueError(f"지원하지 않는 모델 입력 크기: {shape}")
        if self.input["dtype"] not in (np.uint8, np.int32):
            raise ValueError("이 코드는 RGB 0~255의 uint8/int32 입력 MoveNet을 사용합니다.")
        if tuple(self.output["shape"]) != (1, 1, 17, 3):
            raise ValueError("모델 출력은 [1, 1, 17, 3]이어야 합니다.")
        if not np.issubdtype(self.output["dtype"], np.floating):
            raise ValueError("float 출력 MoveNet SinglePose 모델이 필요합니다.")
        self.size = shape[1]
        self._rgb = np.empty((self.size, self.size, 3), dtype=np.uint8)
        self._input_tensor = (self._rgb[None] if self.input["dtype"] == np.uint8
                              else np.empty(shape, dtype=self.input["dtype"]))

    def tracker(self):
        """Create independent crop state for one source video or camera."""
        return PoseTracker(self)

    def predict(self, frame):
        """BGR 영상 -> 종횡비 유지 패딩 -> RGB -> 원본 좌표 x,y,score."""
        height, width = frame.shape[:2]
        scale = min(self.size / width, self.size / height)
        resized_w = max(1, min(self.size, int(round(width * scale))))
        resized_h = max(1, min(self.size, int(round(height * scale))))
        left = (self.size - resized_w) // 2
        top = (self.size - resized_h) // 2
        small = cv2.resize(frame, (resized_w, resized_h), interpolation=cv2.INTER_LINEAR)
        if resized_h != self.size or resized_w != self.size:
            self._rgb.fill(0)
        cv2.cvtColor(small, cv2.COLOR_BGR2RGB,
                     dst=self._rgb[top:top + resized_h, left:left + resized_w])
        if self.input["dtype"] != np.uint8:
            self._input_tensor[0] = self._rgb
        self.interpreter.set_tensor(self.input["index"], self._input_tensor)
        self.interpreter.invoke()
        yxs = self.interpreter.get_tensor(self.output["index"])[0, 0]
        points = np.empty((17, 3), dtype=np.float32)
        points[:, 0] = (yxs[:, 1] * self.size - left) / resized_w
        points[:, 1] = (yxs[:, 0] * self.size - top) / resized_h
        points[:, 2] = np.clip(yxs[:, 2], 0.0, 1.0)
        # 패딩 안/화면 밖의 가상 관절을 채점에 사용하지 않습니다.
        invalid = (~np.isfinite(points).all(axis=1)
                   | (points[:, 0] < 0) | (points[:, 0] > 1)
                   | (points[:, 1] < 0) | (points[:, 1] > 1))
        points[invalid] = 0.0
        return points


_MOVENET_CACHE: dict[tuple[str, int], MoveNet] = {}
_MOVENET_CACHE_LOCK = threading.Lock()


def get_cached_movenet(model_path=DEFAULT_MODEL, threads=None) -> MoveNet:
    """동일 모델/스레드 설정의 MoveNet 인스턴스를 재사용해 로딩·텐서 할당 오버헤드를 줄입니다."""
    if threads is None:
        threads = default_inference_threads("general")
    key = (str(Path(model_path).expanduser().resolve()), int(threads))
    with _MOVENET_CACHE_LOCK:
        inst = _MOVENET_CACHE.get(key)
        if inst is None:
            inst = MoveNet(model_path=key[0], threads=key[1])
            _MOVENET_CACHE[key] = inst
        return inst


class MediaPipePose:
    """MediaPipe Pose(33관절) 추정기 (mp.solutions 및 최신 mp.tasks PoseLandmarker 모두 지원)."""

    keypoint_names = ALL_MP_KEYPOINT_NAMES

    def __init__(self, static_image_mode=True, model_complexity=None, variant=None):
        import mediapipe as mp  # type: ignore

        if variant in {"mediapipe-heavy", "heavy"}:
            model_complexity = 2
        elif variant in {"mediapipe-full", "full"}:
            model_complexity = 1
        elif model_complexity is None:
            try:
                model_complexity = int(os.environ.get("BEATSYNC_MP_COMPLEXITY", "1"))
            except ValueError:
                model_complexity = 1
        self._static = bool(static_image_mode)
        self._complexity = max(0, min(2, int(model_complexity)))
        self._variant = "mediapipe-heavy" if self._complexity >= 2 else "mediapipe-full"
        self._lock = threading.Lock()
        self._smoother = _OneEuroSmoother(min_cutoff=1.35, beta=0.045)
        self._pose = None
        self._landmarker = None

        pose_mod = getattr(getattr(mp, "solutions", None), "pose", None)
        if pose_mod is not None:
            self._pose = pose_mod.Pose(
                static_image_mode=self._static,
                model_complexity=self._complexity,
                smooth_landmarks=not self._static,
                min_detection_confidence=0.45,
                min_tracking_confidence=0.45,
            )
        else:
            task_name = "pose_landmarker_heavy.task" if self._complexity >= 2 else "pose_landmarker_full.task"
            task_path = _ensure_model_file(MODELS_DIR / task_name)
            base_options = mp.tasks.BaseOptions(model_asset_path=str(task_path))
            options = mp.tasks.vision.PoseLandmarkerOptions(
                base_options=base_options,
                running_mode=mp.tasks.vision.RunningMode.IMAGE,
                num_poses=1,
                min_pose_detection_confidence=0.45,
                min_pose_presence_confidence=0.45,
                min_tracking_confidence=0.45,
            )
            self._landmarker = mp.tasks.vision.PoseLandmarker.create_from_options(options)
            self._mp = mp

    def reset(self):
        self._smoother.reset()

    def predict(self, image_bgr):
        rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        points = np.zeros((33, 3), dtype=np.float32)
        if self._pose is not None:
            with self._lock:
                result = self._pose.process(rgb)
            if not result or not result.pose_landmarks:
                return points
            lms = result.pose_landmarks.landmark
        else:
            mp_img = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb))
            with self._lock:
                result = self._landmarker.detect(mp_img)
            if not result or not result.pose_landmarks:
                return points
            lms = result.pose_landmarks[0]

        for out_idx, mp_idx in enumerate(_MP_CANONICAL_INDICES):
            lm = lms[mp_idx]
            x = float(lm.x)
            y = float(lm.y)
            vis = float(getattr(lm, "visibility", getattr(lm, "presence", 0.0)) or 0.0)
            if math.isfinite(x) and math.isfinite(y) and 0.0 <= x <= 1.0 and 0.0 <= y <= 1.0:
                points[out_idx] = (x, y, max(0.0, min(1.0, vis)))
        return self._smoother.smooth(points)

    def tracker(self):
        if self._pose is not None:
            return MediaPipePose(static_image_mode=False, model_complexity=self._complexity, variant=self._variant)
        return self

    def close(self):
        with self._lock:
            try:
                if self._pose is not None:
                    self._pose.close()
                if self._landmarker is not None:
                    self._landmarker.close()
            except Exception:
                pass


class YOLO11Pose:
    """CUDA GPU/고정밀 YOLO11-Pose(17관절 COCO) 추정기."""

    keypoint_names = KEYPOINT_NAMES

    def __init__(self, variant="yolo11l-pose", device=None, imgsz=640):
        import torch  # type: ignore
        from ultralytics import YOLO  # type: ignore

        self._variant = variant if variant in {"yolo11l-pose", "yolo11s-pose"} else "yolo11l-pose"
        self._device = device or ("0" if torch.cuda.is_available() else "cpu")
        self._half = str(self._device) != "cpu"
        self._imgsz = int(imgsz)
        self._lock = threading.Lock()
        model_file = MODELS_DIR / f"{self._variant}.pt"
        model_file.parent.mkdir(parents=True, exist_ok=True)
        self._model = YOLO(str(model_file))

    def reset(self):
        return None

    def tracker(self):
        return self

    def predict(self, image_bgr):
        points = np.zeros((17, 3), dtype=np.float32)
        with self._lock:
            results = self._model.predict(
                image_bgr,
                device=self._device,
                half=self._half,
                imgsz=self._imgsz,
                conf=0.25,
                verbose=False,
            )
        if not results:
            return points
        res = results[0]
        kpts = getattr(res, "keypoints", None)
        if kpts is None or kpts.xyn is None or len(kpts.xyn) == 0:
            return points

        best_idx = 0
        boxes = getattr(res, "boxes", None)
        if boxes is not None and boxes.xyxy is not None and len(boxes.xyxy) > 1:
            xyxy = boxes.xyxy.detach().cpu().numpy()
            confs = boxes.conf.detach().cpu().numpy() if boxes.conf is not None else np.ones(len(xyxy))
            areas = np.maximum(0.0, xyxy[:, 2] - xyxy[:, 0]) * np.maximum(0.0, xyxy[:, 3] - xyxy[:, 1])
            best_idx = int(np.argmax(areas * confs))

        coords = kpts.xyn[best_idx].detach().cpu().numpy()
        confs = kpts.conf[best_idx].detach().cpu().numpy() if kpts.conf is not None else np.ones(len(coords))
        n = min(17, len(coords))
        for i in range(n):
            x, y = float(coords[i, 0]), float(coords[i, 1])
            c = float(confs[i]) if i < len(confs) else 0.0
            if (x == 0.0 and y == 0.0) or not (math.isfinite(x) and math.isfinite(y) and 0.0 <= x <= 1.0 and 0.0 <= y <= 1.0):
                continue
            points[i] = (x, y, max(0.0, min(1.0, c)))
        return points




_CUDA_DLL_REGISTERED = False


def register_cuda_dll_paths():
    """Windows에서 PyTorch/NVIDIA 패키지에 포함된 CUDA·cuDNN DLL 경로를 onnxruntime이 찾을 수 있게 등록합니다."""
    global _CUDA_DLL_REGISTERED
    if _CUDA_DLL_REGISTERED or os.name != "nt":
        return
    _CUDA_DLL_REGISTERED = True
    try:
        import site
        roots = []
        for sp in site.getsitepackages() + [site.getusersitepackages()]:
            p = Path(sp)
            if p.is_dir():
                roots.append(p)
        added = []
        for r in roots:
            torch_lib = r / "torch" / "lib"
            if torch_lib.is_dir():
                added.append(str(torch_lib))
            nvidia_dir = r / "nvidia"
            if nvidia_dir.is_dir():
                for bin_dir in nvidia_dir.glob("*/bin"):
                    if bin_dir.is_dir():
                        added.append(str(bin_dir))
        for d in added:
            try:
                os.add_dll_directory(d)
            except Exception:
                pass
        if added:
            os.environ["PATH"] = os.pathsep.join(added) + os.pathsep + os.environ.get("PATH", "")
        try:
            import onnxruntime as ort  # type: ignore
            preload = getattr(ort, "preload_dlls", None)
            if callable(preload):
                preload(cuda=True, cudnn=True, msvc=True)
        except Exception:
            pass
    except Exception:
        pass


class RTMLibPose:
    """CUDA GPU 기반 RTMPose-x (26관절) / RTMW-x (133관절 WholeBody) 추정기."""

    keypoint_names = ALL_MP_KEYPOINT_NAMES

    def __init__(self, variant="rtmw-133", device="cuda"):
        register_cuda_dll_paths()
        from rtmlib import BodyWithFeet, Wholebody  # type: ignore

        self._variant = variant if variant in {"rtmw-133", "rtmpose-x"} else "rtmw-133"
        self._lock = threading.Lock()
        self._prev_center = None
        if self._variant == "rtmw-133":
            self._model = Wholebody(
                to_openpose=False,
                mode="performance",
                backend="onnxruntime",
                device=device,
            )
        else:
            self._model = BodyWithFeet(
                to_openpose=False,
                mode="performance",
                backend="onnxruntime",
                device=device,
            )
        try:
            det_prov = self._model.det_model.session.get_providers()
            pose_prov = self._model.pose_model.session.get_providers()
            print(f"[RTMLibPose:{self._variant}] det={det_prov[0] if det_prov else '?'}, pose={pose_prov[0] if pose_prov else '?'}", flush=True)
        except Exception:
            pass

    def reset(self):
        self._prev_center = None

    def tracker(self):
        return self

    def predict(self, image_bgr):
        h, w = image_bgr.shape[:2]
        points = np.zeros((33, 3), dtype=np.float32)
        if h <= 0 or w <= 0:
            return points
        with self._lock:
            keypoints, scores = self._model(image_bgr)
        if keypoints is None or len(keypoints) == 0:
            return points

        best_idx = 0
        best_center = None
        if len(keypoints) > 1:
            best_score = -1.0
            for idx_cand in range(len(keypoints)):
                kp_c = np.asarray(keypoints[idx_cand], dtype=np.float32)
                sc_c = np.asarray(scores[idx_cand], dtype=np.float32) if scores is not None else np.ones(len(kp_c), dtype=np.float32)
                valid_c = (sc_c[:17] >= 0.25) & np.isfinite(kp_c[:17, 0]) & np.isfinite(kp_c[:17, 1])
                if np.count_nonzero(valid_c) < 3:
                    continue
                xs_c = kp_c[:17, 0][valid_c]
                ys_c = kp_c[:17, 1][valid_c]
                area = max(1.0, float((xs_c.max() - xs_c.min()) * (ys_c.max() - ys_c.min())))
                mean_conf = float(np.mean(np.clip(sc_c[:17], 0.0, 1.0)))
                # 분할 화면 상단 클로즈업 대신 전신(골반/무릎/발목)이 보이는 메인 댄서 우선
                lower_body_hits = int(np.count_nonzero(sc_c[[11, 12, 13, 14, 15, 16]] >= 0.25))
                full_body_bonus = 2.5 if lower_body_hits >= 4 else (1.4 if lower_body_hits >= 2 else 0.4)
                cx = float(xs_c.mean()) / w
                cy = float(ys_c.mean()) / h
                continuity = 1.0
                if self._prev_center is not None:
                    dist = math.hypot(cx - self._prev_center[0], cy - self._prev_center[1])
                    continuity = 1.0 / (1.0 + 3.5 * dist)
                cand_score = area * (mean_conf * mean_conf) * full_body_bonus * continuity
                if cand_score > best_score:
                    best_score = cand_score
                    best_idx = idx_cand
                    best_center = (cx, cy)
        else:
            kp_0 = np.asarray(keypoints[0], dtype=np.float32)
            sc_0 = np.asarray(scores[0], dtype=np.float32) if scores is not None else np.ones(len(kp_0), dtype=np.float32)
            v0 = (sc_0[:17] >= 0.25) & np.isfinite(kp_0[:17, 0]) & np.isfinite(kp_0[:17, 1])
            if np.count_nonzero(v0) >= 3:
                best_center = (float(kp_0[:17, 0][v0].mean()) / w, float(kp_0[:17, 1][v0].mean()) / h)

        if best_center is not None:
            self._prev_center = best_center

        kpts = np.asarray(keypoints[best_idx], dtype=np.float32)
        sc = np.asarray(scores[best_idx], dtype=np.float32) if scores is not None else np.ones(len(kpts), dtype=np.float32)

        def _set(out_i, src_i, min_conf=0.22):
            if src_i >= len(kpts):
                return
            x = float(kpts[src_i, 0]) / w
            y = float(kpts[src_i, 1]) / h
            c = float(sc[src_i]) if src_i < len(sc) else 0.0
            if (x == 0.0 and y == 0.0) or c < min_conf:
                return
            if math.isfinite(x) and math.isfinite(y) and 0.0 <= x <= 1.0 and 0.0 <= y <= 1.0:
                points[out_i] = (x, y, max(0.0, min(1.0, c)))

        # 0..16: COCO-17 core body keypoints
        for i in range(17):
            _set(i, i, min_conf=0.15)

        if self._variant == "rtmw-133" and len(kpts) >= 133:
            # COCO-WholeBody 133: 17=L_big_toe, 18=L_small_toe, 19=L_heel, 20=R_big_toe, 21=R_small_toe, 22=R_heel
            _set(29, 19)  # left_heel
            _set(30, 22)  # right_heel
            _set(31, 17)  # left_foot_index
            _set(32, 20)  # right_foot_index
            # Hands: left 91..111, right 112..132 (thumb=95/116, index=99/120, pinky=111/132)
            _set(23, 111)  # left_pinky
            _set(24, 132)  # right_pinky
            _set(25, 99)   # left_index
            _set(26, 120)  # right_index
            _set(27, 95)   # left_thumb
            _set(28, 116)  # right_thumb
        else:
            # Halpe-26: 20=L_big_toe, 21=R_big_toe, 24=L_heel, 25=R_heel
            _set(29, 24)  # left_heel
            _set(30, 25)  # right_heel
            _set(31, 20)  # left_foot_index
            _set(32, 21)  # right_foot_index

        return points


class YOLO11MediaPipeHybrid:
    """CUDA GPU YOLO11-Pose Large(17핵심관절) + MediaPipe Heavy(손/발끝 33관절) 하이브리드 추정기."""

    keypoint_names = ALL_MP_KEYPOINT_NAMES

    def __init__(self, static_image_mode=False, imgsz=640):
        self._yolo = YOLO11Pose(variant="yolo11l-pose", imgsz=imgsz)
        self._mp = MediaPipePose(static_image_mode=static_image_mode, variant="mediapipe-heavy")

    def reset(self):
        self._yolo.reset()
        self._mp.reset()

    def tracker(self):
        return self

    def predict(self, image_bgr):
        h, w = image_bgr.shape[:2]
        yolo_pts = self._yolo.predict(image_bgr)
        out = np.zeros((33, 3), dtype=np.float32)

        valid = yolo_pts[:, 2] >= 0.25
        if np.count_nonzero(valid) >= 4:
            xs = yolo_pts[valid, 0] * w
            ys = yolo_pts[valid, 1] * h
            bw = max(40.0, float(xs.max() - xs.min()))
            bh = max(60.0, float(ys.max() - ys.min()))
            pad_x = bw * 0.22
            pad_y = bh * 0.18
            x1 = max(0, int(math.floor(xs.min() - pad_x)))
            y1 = max(0, int(math.floor(ys.min() - pad_y)))
            x2 = min(w, int(math.ceil(xs.max() + pad_x)))
            y2 = min(h, int(math.ceil(ys.max() + pad_y)))
        else:
            x1, y1, x2, y2 = 0, 0, w, h

        crop = image_bgr[y1:y2, x1:x2] if (x2 - x1 >= 16 and y2 - y1 >= 16) else image_bgr
        cw = max(1, crop.shape[1])
        ch = max(1, crop.shape[0])
        mp_pts = self._mp.predict(crop)
        if crop is not image_bgr:
            obs = mp_pts[:, 2] > 0
            mp_pts[obs, 0] = np.clip((x1 + mp_pts[obs, 0] * cw) / w, 0.0, 1.0)
            mp_pts[obs, 1] = np.clip((y1 + mp_pts[obs, 1] * ch) / h, 0.0, 1.0)

        for i in range(17):
            if yolo_pts[i, 2] >= 0.25:
                out[i] = yolo_pts[i]
            elif mp_pts[i, 2] >= 0.45:
                out[i] = mp_pts[i]
            else:
                out[i] = yolo_pts[i] if yolo_pts[i, 2] >= mp_pts[i, 2] else mp_pts[i]
        out[17:33] = mp_pts[17:33]
        return out

    def close(self):
        self._mp.close()

_MP_CACHE: dict[str, MediaPipePose] = {}
_MP_CACHE_LOCK = threading.Lock()
_ESTIMATOR_CACHE: dict[tuple[str, str, int], object] = {}
_ESTIMATOR_CACHE_LOCK = threading.Lock()


def reset_pose_estimator_cache():
    """모델 설정 변경 시 캐시된 포즈 추정기를 비웁니다."""
    with _ESTIMATOR_CACHE_LOCK:
        for inst in _ESTIMATOR_CACHE.values():
            close_fn = getattr(inst, "close", None)
            if callable(close_fn):
                try:
                    close_fn()
                except Exception:
                    pass
        _ESTIMATOR_CACHE.clear()
    with _MP_CACHE_LOCK:
        for inst in _MP_CACHE.values():
            try:
                inst.close()
            except Exception:
                pass
        _MP_CACHE.clear()
    with _MOVENET_CACHE_LOCK:
        _MOVENET_CACHE.clear()


def _effective_model_id() -> str:
    try:
        from beatsync.dance.pose_config import resolve_effective_pose_model
        return resolve_effective_pose_model()
    except Exception:
        return "mediapipe-full" if select_pose_backend() == "mediapipe" else "movenet-lightning"


def create_pose_estimator(model_path=DEFAULT_MODEL, threads=None, *, static_image_mode=True, model_id=None):
    """설정 및 하드웨어에 맞는 포즈 추정기(YOLO11 / MediaPipe / MoveNet)를 생성합니다."""
    chosen = model_id or _effective_model_id()
    if chosen in {"rtmw-133", "rtmpose-x"}:
        try:
            return RTMLibPose(variant=chosen)
        except Exception:
            pass
    if chosen == "yolo11l-mp-hybrid":
        try:
            return YOLO11MediaPipeHybrid(static_image_mode=static_image_mode)
        except Exception:
            pass
    if chosen in {"rtmw-133", "rtmpose-x"}:
        try:
            inst = RTMLibPose(variant=chosen)
            with _ESTIMATOR_CACHE_LOCK:
                _ESTIMATOR_CACHE[cache_key] = inst
            return inst
        except Exception:
            pass
    if chosen == "yolo11l-mp-hybrid":
        try:
            inst = YOLO11MediaPipeHybrid(static_image_mode=(role != "live"))
            with _ESTIMATOR_CACHE_LOCK:
                _ESTIMATOR_CACHE[cache_key] = inst
            return inst
        except Exception:
            pass
    if chosen in {"yolo11l-pose", "yolo11s-pose"}:
        try:
            return YOLO11Pose(variant=chosen)
        except Exception:
            pass
    if chosen in {"mediapipe-heavy", "mediapipe-full"}:
        try:
            return MediaPipePose(static_image_mode=static_image_mode, variant=chosen)
        except Exception:
            pass
    if chosen == "movenet-thunder":
        try:
            return MoveNet(model_path=THUNDER_MODEL, threads=threads)
        except Exception:
            pass
    return MoveNet(model_path=model_path, threads=threads)


def get_cached_pose_estimator(model_path=DEFAULT_MODEL, threads=None, *, role="general", model_id=None):
    """캐시된 포즈 추정기를 반환합니다."""
    chosen = model_id or _effective_model_id()
    if threads is None:
        threads = default_inference_threads(role if role in {"live", "background"} else "general")
    cache_key = (chosen, role, int(threads))
    with _ESTIMATOR_CACHE_LOCK:
        inst = _ESTIMATOR_CACHE.get(cache_key)
        if inst is not None:
            return inst
    if chosen in {"yolo11l-pose", "yolo11s-pose"}:
        try:
            inst = YOLO11Pose(variant=chosen)
            with _ESTIMATOR_CACHE_LOCK:
                _ESTIMATOR_CACHE[cache_key] = inst
            return inst
        except Exception:
            pass
    if chosen in {"mediapipe-heavy", "mediapipe-full"}:
        try:
            inst = MediaPipePose(static_image_mode=(role != "live"), variant=chosen)
            with _ESTIMATOR_CACHE_LOCK:
                _ESTIMATOR_CACHE[cache_key] = inst
            return inst
        except Exception:
            pass
    if chosen == "movenet-thunder":
        try:
            return get_cached_movenet(model_path=THUNDER_MODEL, threads=threads)
        except Exception:
            pass
    return get_cached_movenet(model_path=model_path, threads=threads)

class PoseTracker:
    """Use the observed body to frame the next inference; return raw full-frame joints."""

    def __init__(self, model):
        self.model = model
        self._smoother = _OneEuroSmoother(min_cutoff=1.25, beta=0.04)
        self.reset()

    def reset(self):
        self.region = None
        self.image_shape = None
        if hasattr(self, '_smoother'):
            self._smoother.reset()

    def predict(self, frame):
        height, width = frame.shape[:2]
        full = (0, 0, width, height)
        if self.image_shape != (height, width):
            self.region = None
            self.image_shape = (height, width)
        region = self.region or full
        left, top, right, bottom = region
        points = self.model.predict(frame[top:bottom, left:right])
        if region != full:
            # Keep invalid rows exactly as the estimator reported them.
            observed = points[:, 2] > 0
            points[observed, 0] = (left + points[observed, 0] * (right - left)) / width
            points[observed, 1] = (top + points[observed, 1] * (bottom - top)) / height
            torso = points[[5, 6, 11, 12], 2]
            if np.count_nonzero(torso >= 0.35) < 3:
                # A fast step or a cut can move the dancer beyond the previous crop.
                # Search this same image once, so the CSV does not gain a false gap.
                wide_points = self.model.predict(frame)
                wide_torso = wide_points[[5, 6, 11, 12], 2]
                if np.count_nonzero(wide_torso >= 0.35) >= 3:
                    points = wide_points
                    region = full
                else:
                    # Resume full-frame search on the next image. Never combine or
                    # fill keypoints from the two observations.
                    self.region = None
                    return wide_points if wide_torso.sum() > torso.sum() else points
        self.region = self._next_region(points, width, height, region)
        return self._smoother.smooth(points)

    @staticmethod
    def _next_region(points, width, height, previous):
        # An unreliable torso may indicate a cut or a dancer leaving the crop.
        # The next inference then searches the entire image at normal cost.
        torso = points[[5, 6, 11, 12]]
        strong = torso[:, 2] >= 0.35
        if np.count_nonzero(strong) < 3:
            return None
        pixels = np.array([width, height])
        shoulders = torso[:2, :2][strong[:2]].mean(axis=0) * pixels
        hips = torso[2:, :2][strong[2:]].mean(axis=0) * pixels
        center = 0.25 * shoulders + 0.75 * hips
        reliable = points[points[:, 2] >= 0.25, :2] * pixels
        left, top, right, bottom = previous
        # If a limb hits an internal crop boundary, give it the whole next frame.
        inset_x = 0.06 * (right - left)
        inset_y = 0.06 * (bottom - top)
        if ((left > 0 and reliable[:, 0].min() < left + inset_x)
                or (right < width and reliable[:, 0].max() > right - inset_x)
                or (top > 0 and reliable[:, 1].min() < top + inset_y)
                or (bottom < height and reliable[:, 1].max() > bottom - inset_y)):
            return None

        # Include room beyond hands/feet and reserve leg space on partial views.
        torso_size = np.linalg.norm(hips - shoulders)
        half = max(1.33 * np.abs(reliable - center).max(), 2.3 * torso_size,
                   0.16 * min(width, height))
        side = max(2, math.ceil(2 * half))
        if previous != (0, 0, width, height):
            # Expand immediately for a fast gesture but ease in a tighter crop.
            side = max(side, round(0.9 * max(right - left, bottom - top)))
        crop_w, crop_h = min(side, width), min(side, height)
        x = min(max(round(center[0] - crop_w / 2), 0), width - crop_w)
        y = min(max(round(center[1] - crop_h / 2), 0), height - crop_h)
        return (x, y, x + crop_w, y + crop_h)


def extract_video(video_path, output_path=None, model_path=DEFAULT_MODEL,
                  sample_fps=10.0, threads=None, source_fps=None,
                  overwrite=False, estimator=None, *, start_time=0.0, on_pose=None,
                  on_progress=None, model_id=None):
    video_path = Path(video_path).expanduser().resolve()
    if not video_path.is_file():
        raise FileNotFoundError(f"영상 파일이 없습니다: {video_path}")
    chosen_model = model_id or _effective_model_id()
    output_path = (Path(output_path).expanduser().resolve() if output_path
                   else video_path.with_name(f"{video_path.stem}_{chosen_model}_keypoints.csv"))
    if output_path == video_path:
        raise ValueError("출력 CSV 경로는 원본 영상 경로와 달라야 합니다.")
    if output_path.suffix.lower() != ".csv":
        raise ValueError("출력 파일 확장자는 .csv여야 합니다.")
    if output_path.exists() and not overwrite:
        raise FileExistsError(f"출력 파일이 이미 있습니다: {output_path}\n덮어쓰려면 --overwrite를 추가하세요.")
    if not math.isfinite(sample_fps) or sample_fps < 0:
        raise ValueError("--fps는 0(전체 프레임) 또는 양수여야 합니다.")
    if source_fps is not None and (not math.isfinite(source_fps) or source_fps <= 0):
        raise ValueError("--source-fps는 0보다 큰 유한한 수여야 합니다.")
    if not math.isfinite(start_time) or start_time < 0:
        raise ValueError("영상 시작점은 0 이상의 시간이어야 합니다.")

    cap = cv2.VideoCapture(str(video_path))
    temporary_path = None
    start = time.perf_counter()
    try:
        if not cap.isOpened():
            raise RuntimeError("영상을 열 수 없습니다. 경로/권한/코덱을 확인하세요.")
        fps = float(source_fps if source_fps is not None else cap.get(cv2.CAP_PROP_FPS))
        if not math.isfinite(fps) or fps <= 0:
            raise ValueError("원본 FPS를 읽지 못했습니다. 실제 FPS를 --source-fps로 지정하세요.")
        total_raw = cap.get(cv2.CAP_PROP_FRAME_COUNT)
        total = int(total_raw) if math.isfinite(total_raw) and total_raw > 0 else 0
        if on_progress is not None:
            on_progress(0, total)
        first_frame_time = start_time * fps
        if not math.isfinite(first_frame_time):
            raise ValueError("영상 시작점이 잘못되었습니다.")
        first_frame = math.ceil(first_frame_time - 1e-9)
        if total and first_frame > 0 and first_frame >= total - 1:
            raise ValueError("영상 끝에 너무 가까운 시작점입니다. 앞쪽 장면을 선택하세요.")
        if threads is None:
            threads = default_inference_threads("general")
        if estimator is None:
            estimator = get_cached_pose_estimator(model_path, threads, role="background", model_id=chosen_model)
        if hasattr(estimator, "tracker"):
            estimator = estimator.tracker()
        cv2.setNumThreads(1)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        kp_names = getattr(estimator, "keypoint_names", KEYPOINT_NAMES)
        header = ["frame", "time_sec"]
        for name in kp_names:
            header.extend([name + "_x", name + "_y", name + "_score"])

        print(f"원본: {video_path.name}, FPS={fps:g}, 프레임={total or '알 수 없음'}")
        print(f"추출: {'전체 프레임' if sample_fps == 0 else str(sample_fps) + ' 샘플/초'}, CPU 스레드={threads}")
        print("일정 FPS(CFR) 영상 기준입니다. 추론 속도가 느려도 영상 시간은 바뀌지 않습니다.")
        count = 0
        decoded = 0
        last_written = -1
        next_sample = 0
        last_frame = None
        progress_time = start
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8-sig", newline="",
                                         dir=output_path.parent, prefix=".beatsync_",
                                         suffix=".tmp", delete=False) as file:
            temporary_path = Path(file.name)
            writer = csv.writer(file)
            writer.writerow(header)

            def write_frame(frame_idx, frame):
                points = estimator.predict(frame)
                elapsed_frames = frame_idx - first_frame
                row = [elapsed_frames, round(elapsed_frames / fps, 6)]
                row.extend(round(float(value), 6) for value in points.flat)
                writer.writerow(row)
                if on_pose is not None:
                    on_pose(row[1], points)

            while cap.grab():
                frame_idx = decoded
                if frame_idx < first_frame:
                    decoded += 1
                    continue
                timestamp = (frame_idx - first_frame) / fps
                due = sample_fps == 0 or timestamp + 1e-9 >= next_sample / sample_fps
                # Avoid converting unsampled frames to full-size BGR. Keep the
                # tail (or all frames when length is unknown) for the exact EOF row.
                if due or not total or frame_idx >= total - 3:
                    ok, frame = cap.retrieve()
                    if not ok:
                        break
                    last_frame = frame
                decoded += 1
                if due:
                    write_frame(frame_idx, last_frame)
                    count += 1
                    last_written = frame_idx
                    if on_progress is not None:
                        on_progress(decoded, total)
                    if sample_fps:
                        next_sample = math.floor(timestamp * sample_fps + 1e-7) + 1
                now = time.perf_counter()
                if now - progress_time >= 3:
                    print(f"진행: {decoded}/{total or '?'} 프레임, {timestamp:.1f}초, CSV {count}행", flush=True)
                    progress_time = now

            if decoded < 2:
                raise ValueError("읽을 수 있는 영상 프레임이 2개 미만입니다.")
            if decoded - first_frame < 2:
                raise ValueError("선택한 시작점 뒤에 채점할 영상이 너무 짧습니다.")
            if total and decoded < total - 2:
                raise RuntimeError(
                    f"영상 읽기가 예상보다 일찍 끝났습니다 ({decoded}/{total}). "
                    "ffmpeg로 영상을 변환한 뒤 다시 실행하세요."
                )
            # 마지막 프레임도 포함하여 샘플링 때문에 영상이 짧아지지 않게 합니다.
            if last_written != decoded - 1:
                write_frame(decoded - 1, last_frame)
                count += 1

        os.replace(temporary_path, output_path)
        temporary_path = None
        elapsed = time.perf_counter() - start
        print(f"완료: {output_path}\n추출 {count}행 / 처리 {elapsed:.2f}초 / {count / max(elapsed, 1e-9):.2f} 추론/초")
        height, width = last_frame.shape[:2]
        return {"csv": str(output_path), "rows": count, "source_frames": decoded,
                "aspect": width / height,
                "source_fps": fps, "elapsed_seconds": elapsed}
    finally:
        cap.release()
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", help="저장된 영상 경로 (카메라 번호가 아님)")
    parser.add_argument("-o", "--output", help="출력 CSV 경로; 기본은 영상명_keypoints.csv")
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL, help="MoveNet SinglePose .tflite 경로")
    parser.add_argument("--fps", type=float, default=10.0, help="초당 추출 샘플 수, 기본 10, 0이면 전체 프레임")
    parser.add_argument("--source-fps", type=positive_float, help="원본 FPS를 명시적으로 지정 (보통 생략)")
    parser.add_argument("--threads", type=int, default=None, help="CPU 스레드 수 (미지정 시 시스템 코어 수에 맞춰 자동 선택)")
    parser.add_argument("--overwrite", action="store_true", help="기존 출력 CSV 덮어쓰기")
    args = parser.parse_args()
    try:
        extract_video(args.video, args.output, args.model, args.fps,
                      args.threads, args.source_fps, args.overwrite)
        return 0
    except KeyboardInterrupt:
        print("\n사용자가 중단했습니다. 미완성 CSV는 결과로 저장하지 않았습니다.", file=sys.stderr)
        return 130
    except Exception as error:
        print(f"오류: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
