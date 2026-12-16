"""Manage Dance Room pose model, hardware capability checks, and 1-to-10 multi-camera settings."""

from __future__ import annotations

import importlib.util
import json
import os
import sys
import threading
from typing import Any

from beatsync.dance.pose_extractor import _system_ram_gb, register_cuda_dll_paths
from beatsync.dance.usb_camera import enumerate_cameras
from beatsync.paths import MODELS_DIR

POSE_SETTINGS_PATH = MODELS_DIR / "pose_settings.json"
_SETTINGS_LOCK = threading.Lock()
_CAPS_LOCK = threading.Lock()
_CAPS_CACHE: dict[str, Any] | None = None
MAX_CAMERAS = 10

POSE_MODELS = [
    {
        "id": "rtmw-133",
        "label": "RTMW-x 133관절 (WholeBody)",
        "desc": "CUDA GPU 최고정밀 133관절(전신+손가락+얼굴+발) · 떨림 최소화",
        "requires_cuda": True,
        "requires_pkg": "rtmlib",
    },
    {
        "id": "rtmpose-x",
        "label": "RTMPose-x 26관절 (Body+Feet)",
        "desc": "CUDA GPU 고정밀 26관절(전신+발끝) · 고속 안정 추적",
        "requires_cuda": True,
        "requires_pkg": "rtmlib",
    },
    {
        "id": "yolo11l-mp-hybrid",
        "label": "YOLO11-L + MediaPipe 하이브리드",
        "desc": "CUDA GPU 17관절 + MediaPipe 손/발끝 33관절 융합",
        "requires_cuda": True,
        "requires_pkg": "hybrid",
    },
    {
        "id": "yolo11l-pose",
        "label": "YOLO11-Pose Large",
        "desc": "CUDA GPU 고정밀 17관절 · 가려짐/빠른 동작 강함",
        "requires_cuda": True,
        "requires_pkg": "ultralytics",
    },
    {
        "id": "yolo11s-pose",
        "label": "YOLO11-Pose Small",
        "desc": "CUDA GPU 고속 17관절 · 60fps+ 경량",
        "requires_cuda": True,
        "requires_pkg": "ultralytics",
    },
    {
        "id": "mediapipe-heavy",
        "label": "MediaPipe Heavy",
        "desc": "33관절 고정밀 · 손/발끝 포함",
        "requires_cuda": False,
        "requires_pkg": "mediapipe",
    },
    {
        "id": "mediapipe-full",
        "label": "MediaPipe Full",
        "desc": "33관절 균형형 · 손/발끝 포함",
        "requires_cuda": False,
        "requires_pkg": "mediapipe",
    },
    {
        "id": "movenet-thunder",
        "label": "MoveNet Thunder",
        "desc": "17관절 256px · CPU 정밀형",
        "requires_cuda": False,
        "requires_pkg": "tflite",
    },
    {
        "id": "movenet-lightning",
        "label": "MoveNet Lightning",
        "desc": "17관절 192px · 초경량/저사양",
        "requires_cuda": False,
        "requires_pkg": "tflite",
    },
]


def _has_mediapipe_pose() -> bool:
    if importlib.util.find_spec("mediapipe") is None:
        return False
    try:
        import mediapipe as mp  # type: ignore

        if getattr(getattr(mp, "solutions", None), "pose", None) is not None:
            return True
        tasks_vision = getattr(getattr(mp, "tasks", None), "vision", None)
        return getattr(tasks_vision, "PoseLandmarker", None) is not None
    except Exception:
        return False


def _has_tflite() -> bool:
    return (
        importlib.util.find_spec("ai_edge_litert") is not None
        or importlib.util.find_spec("tensorflow") is not None
    )


def _has_rtmlib_cuda() -> bool:
    register_cuda_dll_paths()
    if importlib.util.find_spec("rtmlib") is None:
        return False
    if importlib.util.find_spec("onnxruntime") is None:
        return False
    try:
        import onnxruntime as ort  # type: ignore

        providers = ort.get_available_providers()
        if "CUDAExecutionProvider" not in providers and "TensorrtExecutionProvider" not in providers:
            return False
        if os.name == "nt" and "torch" not in sys.modules:
            preload = getattr(ort, "preload_dlls", None)
            if callable(preload):
                try:
                    preload(cuda=True, cudnn=True, msvc=True)
                except Exception:
                    pass
            import ctypes
            from pathlib import Path
            cuda_dll = Path(ort.__file__).resolve().parent / "capi" / "onnxruntime_providers_cuda.dll"
            if cuda_dll.is_file():
                ctypes.WinDLL(str(cuda_dll))
        return True
    except Exception:
        return False


def _detect_static_capabilities() -> dict[str, Any]:
    cpu_cores = os.cpu_count() or 2
    ram_gb = round(_system_ram_gb(), 1)
    has_cuda = False
    gpu_name = ""
    vram_gb = 0.0
    try:
        import torch

        if torch.cuda.is_available():
            has_cuda = True
            props = torch.cuda.get_device_properties(0)
            gpu_name = str(getattr(props, "name", "") or "CUDA GPU")
            vram_gb = round(float(getattr(props, "total_memory", 0)) / (1024 ** 3), 1)
    except Exception:
        pass

    has_ultralytics = importlib.util.find_spec("ultralytics") is not None
    has_mediapipe = _has_mediapipe_pose()
    has_tflite = _has_tflite()
    has_rtmlib = importlib.util.find_spec("rtmlib") is not None
    has_rtmlib_gpu = _has_rtmlib_cuda()

    if has_cuda and has_rtmlib_gpu and vram_gb >= 4.0:
        rec_model = "rtmw-133"
        rec_reason = f"{gpu_name} ({vram_gb:.1f}GB VRAM) · {cpu_cores}코어 사양 기준"
    elif has_cuda and has_ultralytics and vram_gb >= 4.0:
        rec_model = "yolo11l-pose"
        rec_reason = f"{gpu_name} ({vram_gb:.1f}GB VRAM) · {cpu_cores}코어 사양 기준"
    elif has_cuda and has_ultralytics:
        rec_model = "yolo11s-pose"
        rec_reason = f"{gpu_name} ({vram_gb:.1f}GB VRAM) · {cpu_cores}코어 사양 기준"
    elif has_mediapipe and cpu_cores >= 6 and (ram_gb == 0 or ram_gb >= 7.5):
        rec_model = "mediapipe-heavy" if cpu_cores >= 8 else "mediapipe-full"
        rec_reason = f"CPU {cpu_cores}코어 · {ram_gb:.0f}GB RAM 사양 기준"
    elif has_tflite:
        rec_model = "movenet-thunder" if cpu_cores >= 4 else "movenet-lightning"
        rec_reason = f"CPU {cpu_cores}코어 경량 환경 기준"
    else:
        rec_model = "movenet-lightning"
        rec_reason = "기본 호환 환경"

    models_out = []
    for m in POSE_MODELS:
        supported = True
        reason = ""
        if m["requires_cuda"] and not has_cuda:
            supported = False
            reason = "CUDA GPU 필요"
        elif m["requires_pkg"] == "rtmlib" and not has_rtmlib:
            supported = False
            reason = "rtmlib 미설치"
        elif m["requires_pkg"] == "rtmlib" and not has_rtmlib_gpu:
            supported = False
            reason = "onnxruntime-gpu 필요"
        elif m["requires_pkg"] == "hybrid" and not has_ultralytics:
            supported = False
            reason = "ultralytics 미설치"
        elif m["requires_pkg"] == "hybrid" and not has_mediapipe:
            supported = False
            reason = "mediapipe 미지원"
        elif m["requires_pkg"] == "ultralytics" and not has_ultralytics:
            supported = False
            reason = "ultralytics 미설치"
        elif m["requires_pkg"] == "mediapipe" and not has_mediapipe:
            supported = False
            reason = "mediapipe 미지원"
        elif m["requires_pkg"] == "tflite" and not has_tflite:
            supported = False
            reason = "TFLite 미설치"
        models_out.append({
            "id": m["id"],
            "label": m["label"],
            "desc": m["desc"],
            "supported": supported,
            "reason": reason,
            "recommended": supported and (m["id"] == rec_model),
        })

    return {
        "has_cuda": has_cuda,
        "gpu_name": gpu_name,
        "vram_gb": vram_gb,
        "cpu_cores": cpu_cores,
        "ram_gb": ram_gb,
        "max_cameras": MAX_CAMERAS,
        "recommended_model": rec_model,
        "recommended_reason": rec_reason,
        "models": models_out,
    }


def detect_pose_capabilities(*, probe_cameras: bool = False, refresh_caps: bool = False) -> dict[str, Any]:
    global _CAPS_CACHE
    with _CAPS_LOCK:
        if _CAPS_CACHE is None or refresh_caps:
            _CAPS_CACHE = _detect_static_capabilities()
        base = dict(_CAPS_CACHE)
    base["cameras"] = enumerate_cameras() if probe_cameras else []
    return base


def _default_pose_settings() -> dict[str, Any]:
    return {
        "model": "auto",
        "camera_count": 1,
        "camera_ids": ["auto"],
        "camera_mode": "single",
        "primary_camera": "auto",
        "secondary_camera": "",
    }


def _normalize_settings(cfg: dict[str, Any]) -> dict[str, Any]:
    valid_ids = {"auto"} | {m["id"] for m in POSE_MODELS}
    if cfg.get("model") not in valid_ids:
        cfg["model"] = "auto"

    try:
        cnt = int(cfg.get("camera_count", 1))
    except (TypeError, ValueError):
        cnt = 1
    if cnt <= 1 and cfg.get("camera_mode") == "dual":
        cnt = 2
    cnt = max(1, min(MAX_CAMERAS, cnt))
    cfg["camera_count"] = cnt
    cfg["camera_mode"] = "dual" if cnt >= 2 else "single"

    raw_ids = cfg.get("camera_ids")
    if isinstance(raw_ids, list):
        ids = [str(x).strip() for x in raw_ids if str(x).strip()][:MAX_CAMERAS]
    else:
        ids = []
    if not ids:
        p = str(cfg.get("primary_camera") or "auto").strip() or "auto"
        s = str(cfg.get("secondary_camera") or "").strip()
        ids = [p] + ([s] if s else [])
    cfg["camera_ids"] = ids
    cfg["primary_camera"] = ids[0] if ids else "auto"
    cfg["secondary_camera"] = ids[1] if len(ids) > 1 else ""
    return cfg


def load_pose_settings() -> dict[str, Any]:
    with _SETTINGS_LOCK:
        cfg = _default_pose_settings()
        if POSE_SETTINGS_PATH.is_file():
            try:
                raw = json.loads(POSE_SETTINGS_PATH.read_text(encoding="utf-8"))
                if isinstance(raw, dict):
                    cfg.update(raw)
            except Exception:
                pass
        return _normalize_settings(cfg)


def save_pose_settings(patch: dict[str, Any]) -> dict[str, Any]:
    with _SETTINGS_LOCK:
        cfg = _default_pose_settings()
        if POSE_SETTINGS_PATH.is_file():
            try:
                raw = json.loads(POSE_SETTINGS_PATH.read_text(encoding="utf-8"))
                if isinstance(raw, dict):
                    cfg.update(raw)
            except Exception:
                pass

        for k in ("model", "camera_mode", "primary_camera", "secondary_camera"):
            if k in patch and isinstance(patch[k], str):
                cfg[k] = patch[k].strip()
        if "camera_count" in patch:
            cfg["camera_count"] = patch["camera_count"]
        if "camera_ids" in patch and isinstance(patch["camera_ids"], list):
            cfg["camera_ids"] = patch["camera_ids"]

        cfg = _normalize_settings(cfg)
        POSE_SETTINGS_PATH.parent.mkdir(parents=True, exist_ok=True)
        POSE_SETTINGS_PATH.write_text(json.dumps(cfg, ensure_ascii=False, indent=2), encoding="utf-8")
        return cfg


def resolve_effective_pose_model() -> str:
    cfg = load_pose_settings()
    caps = detect_pose_capabilities(probe_cameras=False)
    supported_ids = {m["id"] for m in caps["models"] if m["supported"]}
    chosen = cfg.get("model", "auto")
    if chosen != "auto" and chosen in supported_ids:
        return chosen
    return caps["recommended_model"]


def public_pose_settings(*, probe_cameras: bool = False) -> dict[str, Any]:
    cfg = load_pose_settings()
    caps = detect_pose_capabilities(probe_cameras=probe_cameras)
    supported_ids = {m["id"] for m in caps["models"] if m["supported"]}
    chosen = cfg.get("model", "auto")
    effective = chosen if (chosen != "auto" and chosen in supported_ids) else caps["recommended_model"]
    return {
        **cfg,
        "effective_model": effective,
        **caps,
    }
