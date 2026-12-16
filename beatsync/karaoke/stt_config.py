"""Manage Karaoke speech-to-text (STT) provider, model, language, and API key settings."""

from __future__ import annotations

import base64
import ctypes
import io
import json
import os
import re
import threading
import urllib.error
import urllib.request
import uuid
import wave
from pathlib import Path
from typing import Any

import numpy as np

from beatsync.paths import MODELS_DIR

STT_SETTINGS_PATH = MODELS_DIR / "stt_settings.json"
_SETTINGS_LOCK = threading.Lock()

STT_PROVIDERS = {
    "local": {
        "label": "로컬 Faster-Whisper",
        "sub": "무료 · 오프라인",
        "models": [
            {"id": "large-v3-turbo", "label": "large-v3-turbo", "desc": "고속 고정밀 (~1.6GB)"},
            {"id": "medium", "label": "medium", "desc": "균형형 (~1.5GB)"},
            {"id": "small", "label": "small", "desc": "경량 (~500MB)"},
            {"id": "base", "label": "base", "desc": "초경량 (~140MB)"},
            {"id": "tiny", "label": "tiny", "desc": "최소 사양 (~75MB)"},
            {"id": "large-v3", "label": "large-v3", "desc": "최고 정밀 (~3.1GB)"},
        ],
    },
    "openai": {
        "label": "OpenAI API",
        "sub": "API 키 필요",
        "models": [
            {"id": "gpt-4o-transcribe", "label": "gpt-4o-transcribe", "desc": "최신 고정밀", "recommended": True},
            {"id": "gpt-4o-mini-transcribe", "label": "gpt-4o-mini-transcribe", "desc": "고속 · 저비용", "recommended": False},
            {"id": "whisper-1", "label": "whisper-1", "desc": "기본 Whisper API", "recommended": False},
        ],
    },
    "gemini": {
        "label": "Google AI Studio",
        "sub": "Gemini API 키 필요",
        "models": [
            {"id": "gemini-2.5-flash", "label": "gemini-2.5-flash", "desc": "고속 · 정확", "recommended": True},
            {"id": "gemini-2.5-pro", "label": "gemini-2.5-pro", "desc": "최고 정밀", "recommended": False},
        ],
    },
}

STT_LANGUAGES = [
    {"id": "auto", "label": "자동"},
    {"id": "ko", "label": "한국어"},
    {"id": "en", "label": "영어"},
    {"id": "ja", "label": "일본어"},
    {"id": "zh", "label": "중국어"},
]


def _system_ram_gb() -> float:
    if os.name == "nt":
        try:
            class _MEMORYSTATUSEX(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong),
                    ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]

            stat = _MEMORYSTATUSEX()
            stat.dwLength = ctypes.sizeof(stat)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat)):
                return round(stat.ullTotalPhys / (1024 ** 3), 1)
        except Exception:
            pass
    try:
        for line in Path("/proc/meminfo").read_text(encoding="utf-8").splitlines():
            if line.startswith("MemTotal:"):
                kb = int(line.split()[1])
                return round(kb / (1024 ** 2), 1)
    except Exception:
        pass
    return 0.0


def detect_hardware_profile() -> dict[str, Any]:
    cpu_cores = os.cpu_count() or 2
    ram_gb = _system_ram_gb()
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

    if has_cuda:
        if vram_gb >= 6.0:
            rec_model = "large-v3-turbo"
            rec_reason = f"{gpu_name} ({vram_gb:.1f}GB VRAM) · {cpu_cores}코어 사양 기준"
        elif vram_gb >= 3.0:
            rec_model = "medium"
            rec_reason = f"{gpu_name} ({vram_gb:.1f}GB VRAM) 사양 기준"
        else:
            rec_model = "small"
            rec_reason = f"{gpu_name} ({vram_gb:.1f}GB VRAM) 경량 권장"
    else:
        ram_part = f" · {ram_gb:.0f}GB RAM" if ram_gb > 0 else ""
        if cpu_cores >= 8 and (ram_gb == 0 or ram_gb >= 15.5):
            rec_model = "small"
        elif cpu_cores >= 4 and (ram_gb == 0 or ram_gb >= 7.5):
            rec_model = "base"
        else:
            rec_model = "tiny"
        rec_reason = f"CPU {cpu_cores}코어{ram_part} 환경 기준"

    return {
        "has_cuda": has_cuda,
        "gpu_name": gpu_name,
        "vram_gb": vram_gb,
        "cpu_cores": cpu_cores,
        "ram_gb": ram_gb,
        "recommended_local_model": rec_model,
        "recommended_reason": rec_reason,
    }


def _default_local_model() -> str:
    env_model = os.environ.get("BEATSYNC_WHISPER_MODEL", "").strip()
    if env_model:
        return env_model
    return detect_hardware_profile()["recommended_local_model"]


def _default_settings() -> dict[str, Any]:
    return {
        "provider": "local",
        "local_model": _default_local_model(),
        "openai_model": "gpt-4o-transcribe",
        "gemini_model": "gemini-2.5-flash",
        "language": "auto",
        "openai_api_key": "",
        "gemini_api_key": "",
    }


def load_stt_settings() -> dict[str, Any]:
    with _SETTINGS_LOCK:
        cfg = _default_settings()
        if STT_SETTINGS_PATH.is_file():
            try:
                raw = json.loads(STT_SETTINGS_PATH.read_text(encoding="utf-8"))
                if isinstance(raw, dict):
                    for key in cfg:
                        if key in raw and isinstance(raw[key], str):
                            cfg[key] = raw[key].strip()
            except Exception:
                pass
        if cfg["provider"] not in STT_PROVIDERS:
            cfg["provider"] = "local"
        if cfg["language"] not in {item["id"] for item in STT_LANGUAGES}:
            cfg["language"] = "auto"
        return cfg


def save_stt_settings(patch: dict[str, Any]) -> dict[str, Any]:
    with _SETTINGS_LOCK:
        cfg = _default_settings()
        if STT_SETTINGS_PATH.is_file():
            try:
                raw = json.loads(STT_SETTINGS_PATH.read_text(encoding="utf-8"))
                if isinstance(raw, dict):
                    for key in cfg:
                        if key in raw and isinstance(raw[key], str):
                            cfg[key] = raw[key].strip()
            except Exception:
                pass

        for key in ("provider", "local_model", "openai_model", "gemini_model", "language"):
            if key in patch and isinstance(patch[key], str) and patch[key].strip():
                cfg[key] = patch[key].strip()

        if patch.get("clear_openai_key"):
            cfg["openai_api_key"] = ""
        elif isinstance(patch.get("openai_api_key"), str) and patch["openai_api_key"].strip():
            cfg["openai_api_key"] = patch["openai_api_key"].strip()

        if patch.get("clear_gemini_key"):
            cfg["gemini_api_key"] = ""
        elif isinstance(patch.get("gemini_api_key"), str) and patch["gemini_api_key"].strip():
            cfg["gemini_api_key"] = patch["gemini_api_key"].strip()

        if cfg["provider"] not in STT_PROVIDERS:
            cfg["provider"] = "local"
        if cfg["language"] not in {item["id"] for item in STT_LANGUAGES}:
            cfg["language"] = "auto"

        STT_SETTINGS_PATH.parent.mkdir(parents=True, exist_ok=True)
        STT_SETTINGS_PATH.write_text(json.dumps(cfg, ensure_ascii=False, indent=2), encoding="utf-8")
        return cfg


def _mask_key(key: str) -> str:
    if not key:
        return ""
    if len(key) <= 8:
        return "*" * len(key)
    return f"{key[:4]}...{key[-4:]}"


def public_stt_settings() -> dict[str, Any]:
    cfg = load_stt_settings()
    hw = detect_hardware_profile()
    rec_local = hw["recommended_local_model"]

    providers_out = {}
    for pid, pinfo in STT_PROVIDERS.items():
        models_out = []
        for m in pinfo["models"]:
            item = dict(m)
            if pid == "local":
                item["recommended"] = (item["id"] == rec_local)
            models_out.append(item)
        providers_out[pid] = {
            "label": pinfo["label"],
            "sub": pinfo.get("sub", ""),
            "models": models_out,
        }

    return {
        "provider": cfg["provider"],
        "local_model": cfg["local_model"],
        "openai_model": cfg["openai_model"],
        "gemini_model": cfg["gemini_model"],
        "language": cfg["language"],
        "has_openai_key": bool(cfg["openai_api_key"]),
        "openai_key_masked": _mask_key(cfg["openai_api_key"]),
        "has_gemini_key": bool(cfg["gemini_api_key"]),
        "gemini_key_masked": _mask_key(cfg["gemini_api_key"]),
        "hardware": hw,
        "recommended_local_model": rec_local,
        "providers": providers_out,
        "languages": STT_LANGUAGES,
    }


def detect_lyrics_language(text: str) -> str | None:
    """Detect dominant language code ('ko', 'ja', 'zh', 'en') from lyrics text."""
    if not text:
        return None
    hangul = len(re.findall(r"[\uac00-\ud7a3\u3131-\u318e]", text))
    kana = len(re.findall(r"[\u3040-\u309f\u30a0-\u30ff]", text))
    cjk = len(re.findall(r"[\u4e00-\u9fff]", text))
    latin = len(re.findall(r"[A-Za-z]", text))

    if hangul >= 5:
        return "ko"
    if kana >= 3:
        return "ja"
    if cjk >= 5 and hangul == 0 and kana == 0:
        return "zh"
    if latin >= 10 and hangul == 0 and kana == 0 and cjk == 0:
        return "en"
    if hangul > 0:
        return "ko"
    if kana > 0:
        return "ja"
    if cjk > 0:
        return "zh"
    if latin > 0:
        return "en"
    return None


def resolve_stt_language(setting_lang: str, lyrics_text: str) -> str | None:
    if setting_lang in {"ko", "en", "ja", "zh"}:
        return setting_lang
    return detect_lyrics_language(lyrics_text)


def _float32_to_wav_bytes(audio: np.ndarray, sr: int = 16000) -> bytes:
    clipped = np.clip(np.asarray(audio, dtype=np.float32), -1.0, 1.0)
    pcm16 = (clipped * 32767.0).astype("<i2")
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(int(sr))
        wf.writeframes(pcm16.tobytes())
    return buf.getvalue()


def transcribe_with_openai(
    audio: np.ndarray,
    sr: int,
    *,
    api_key: str,
    model: str,
    language: str | None,
) -> str:
    if not api_key:
        raise ValueError("OpenAI API 키가 설정되지 않았습니다. '음성 인식 · AI 모델 설정'에서 키를 입력하세요.")
    wav_bytes = _float32_to_wav_bytes(audio, sr)
    boundary = f"----BeatSyncBoundary{uuid.uuid4().hex}"
    parts: list[bytes] = []

    def add_field(name: str, value: str):
        parts.append(
            f"--{boundary}\r\nContent-Disposition: form-data; name=\"{name}\"\r\n\r\n{value}\r\n".encode("utf-8")
        )

    add_field("model", model or "gpt-4o-transcribe")
    if language:
        add_field("language", language)
    parts.append(
        (
            f"--{boundary}\r\n"
            "Content-Disposition: form-data; name=\"file\"; filename=\"vocal.wav\"\r\n"
            "Content-Type: audio/wav\r\n\r\n"
        ).encode("utf-8")
        + wav_bytes
        + b"\r\n"
    )
    parts.append(f"--{boundary}--\r\n".encode("utf-8"))
    body = b"".join(parts)

    req = urllib.request.Request(
        "https://api.openai.com/v1/audio/transcriptions",
        data=body,
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": f"multipart/form-data; boundary={boundary}",
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=120) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
        return str(payload.get("text", "")).strip()
    except urllib.error.HTTPError as err:
        detail = err.read().decode("utf-8", errors="ignore")[:300]
        raise ValueError(f"OpenAI 음성 인식 API 오류 ({err.code}): {detail}") from err


def transcribe_with_gemini(
    audio: np.ndarray,
    sr: int,
    *,
    api_key: str,
    model: str,
    language: str | None,
) -> str:
    if not api_key:
        raise ValueError("Google AI Studio (Gemini) API 키가 설정되지 않았습니다. '음성 인식 · AI 모델 설정'에서 키를 입력하세요.")
    wav_bytes = _float32_to_wav_bytes(audio, sr)
    audio_b64 = base64.b64encode(wav_bytes).decode("ascii")
    lang_hint = f" Primary language hint: {language}." if language else ""
    prompt = (
        "Transcribe the sung vocals in this audio verbatim as plain lyrics text only. "
        "Do not translate, summarize, or add timestamps, speaker labels, or commentary."
        + lang_hint
    )
    model_id = model or "gemini-2.5-flash"
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model_id}:generateContent?key={api_key}"
    payload = {
        "contents": [
            {
                "parts": [
                    {"text": prompt},
                    {"inline_data": {"mime_type": "audio/wav", "data": audio_b64}},
                ]
            }
        ],
        "generationConfig": {"temperature": 0.0},
    }
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=120) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        candidates = data.get("candidates") or []
        if not candidates:
            return ""
        parts = candidates[0].get("content", {}).get("parts") or []
        return "".join(str(p.get("text", "")) for p in parts).strip()
    except urllib.error.HTTPError as err:
        detail = err.read().decode("utf-8", errors="ignore")[:300]
        raise ValueError(f"Google AI Studio API 오류 ({err.code}): {detail}") from err
