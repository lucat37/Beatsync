"""Flask blueprint for Karaoke library streaming, background track preparation, vocal guide, and scoring."""

import json
import math
import os
import platform
import shutil
import tempfile
import threading
import time
import zipfile
from pathlib import Path

import numpy as np
from flask import Blueprint, jsonify, request, send_file

from beatsync.library import AUDIO_EXTS, KARAOKE_LIB_DIR, list_karaoke_items, resolve_item_dir, safe_item_name

from beatsync.paths import BASE_DIR
MODELS_DIR = BASE_DIR / "models"
MODELS_DIR.mkdir(parents=True, exist_ok=True)

os.environ.setdefault("HF_HOME", str(MODELS_DIR / "hf_cache"))
os.environ.setdefault("TORCH_HOME", str(MODELS_DIR / "torch_cache"))
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

karaoke = Blueprint("karaoke", __name__, url_prefix="/api/karaoke")
_whisper_model = None
_whisper_model_name = None
_whisper_lock = threading.Lock()
_prepare_lock = threading.Lock()
_score_lock = threading.Lock()
_score_run_lock = threading.Lock()

MIN_ACTIVE_RMS = 0.008
MIN_VOICED_FRAMES = 10

_prepare_state = {
    "running": False,
    "song_name": "",
    "stage": "대기 중",
    "percent": 0,
    "elapsed": "00:00",
    "remaining": "",
    "started_at": 0.0,
    "error": None,
    "done": False,
}

_score_state = {
    "running": False,
    "current": 0,
    "total": 0,
    "percent": 0,
    "stage": "대기 중",
    "started_at": 0.0,
    "error": None,
    "done": False,
}


def _update_score_progress(current: int, total: int, stage: str) -> None:
    safe_total = max(1, int(total))
    safe_cur = max(0, min(safe_total, int(current)))
    with _score_lock:
        _score_state["current"] = safe_cur
        _score_state["total"] = safe_total
        _score_state["percent"] = min(99, int((safe_cur / safe_total) * 100))
        _score_state["stage"] = stage


def _is_low_power_host() -> bool:
    """라즈베리 파이 등 저전력 ARM/소형 코어 환경 여부를 판별합니다."""
    mach = platform.machine().lower()
    return mach.startswith(("arm", "aarch64")) or (os.cpu_count() or 4) <= 4


def _has_cuda_device() -> bool:
    """PyTorch 없이도 CTranslate2 기반으로 CUDA GPU 존재 여부를 확인합니다."""
    try:
        import ctranslate2
        if ctranslate2.get_cuda_device_count() > 0:
            return True
    except Exception:
        pass
    try:
        import torch
        return bool(torch.cuda.is_available())
    except Exception:
        return False


def _register_cuda_dll_dirs() -> None:
    """Windows에서 PyTorch/NVIDIA 패키지의 CUDA·cuDNN DLL 경로를 등록해 CTranslate2 GPU 가속을 우선 사용합니다."""
    if os.name != "nt":
        return
    try:
        import site
        roots = [Path(p) for p in site.getsitepackages()]
    except Exception:
        roots = []
    for root in roots:
        for rel in ("torch/lib", "nvidia/cublas/bin", "nvidia/cudnn/bin", "nvidia/cuda_runtime/bin"):
            dll_dir = root / rel
            if dll_dir.is_dir():
                try:
                    os.add_dll_directory(str(dll_dir))
                except Exception:
                    pass
                cur_path = os.environ.get("PATH", "")
                if str(dll_dir) not in cur_path:
                    os.environ["PATH"] = f"{dll_dir}{os.pathsep}{cur_path}"


def get_whisper_model(model_size_override: str | None = None):
    """프로젝트 내 models/ 폴더에 faster-whisper 모델을 저장하고 GPU(CUDA) 우선으로 로드합니다."""
    global _whisper_model, _whisper_model_name
    from beatsync.karaoke.stt_config import load_stt_settings

    use_cuda = _has_cuda_device()
    fallback_model = "large-v3-turbo" if use_cuda else ("tiny" if _is_low_power_host() else "small")
    target_model = (
        (model_size_override or "").strip()
        or os.environ.get("BEATSYNC_WHISPER_MODEL", "").strip()
        or load_stt_settings().get("local_model", "")
        or fallback_model
    )
    if _whisper_model is None or _whisper_model_name != target_model:
        with _whisper_lock:
            if _whisper_model is None or _whisper_model_name != target_model:
                _register_cuda_dll_dirs()
                from faster_whisper import WhisperModel
                from beatsync.dance.pose_extractor import default_inference_threads

                if use_cuda:
                    try:
                        _whisper_model = WhisperModel(
                            target_model,
                            device="cuda",
                            compute_type="float16",
                            download_root=str(MODELS_DIR),
                        )
                        _whisper_model_name = target_model
                        return _whisper_model
                    except Exception:
                        pass
                _whisper_model = WhisperModel(
                    target_model,
                    device="cpu",
                    compute_type="int8",
                    cpu_threads=default_inference_threads("general"),
                    download_root=str(MODELS_DIR),
                )
                _whisper_model_name = target_model
    return _whisper_model


def _find_song_dir(song_name: str) -> Path:
    song_dir = resolve_item_dir("karaoke", song_name)
    if not song_dir.is_dir():
        direct_dir = (KARAOKE_LIB_DIR / song_name).resolve()
        if KARAOKE_LIB_DIR.resolve() in direct_dir.parents and direct_dir.is_dir():
            song_dir = direct_dir
    return song_dir


def _find_stem_audio(song_dir: Path, stem_name: str) -> Path | None:
    for ext in (".ogg", ".flac", ".wav"):
        cand = song_dir / f"{stem_name}{ext}"
        if cand.is_file():
            return cand
    return None


class KaraokeScorer:
    """딜레이 보정, 원곡 피치/박자 캐싱, 무음 노이즈 차단 및 구간별 타임라인 채점 엔진"""

    HOP_LENGTH = 512

    @staticmethod
    def _load_or_build_ref_features(song_dir: Path, vocal_path: Path, sr: int = 16000):
        import librosa

        cache_path = song_dir / "ref_features_16k.npz"
        if cache_path.is_file() and cache_path.stat().st_mtime_ns >= vocal_path.stat().st_mtime_ns:
            try:
                with np.load(cache_path, allow_pickle=False) as data:
                    return data["ref_env"], data["f0_ref"], data["onset_ref"], float(data["duration"])
            except (OSError, ValueError, EOFError, KeyError, zipfile.BadZipFile):
                pass  # Rebuild an incomplete cache from the guide.

        ref_audio, _ = librosa.load(str(vocal_path), sr=sr, mono=True)
        duration = round(len(ref_audio) / sr, 3)
        ref_env = np.abs(ref_audio[: sr * 35])
        f0_ref = KaraokeScorer._extract_pitch(ref_audio, sr, KaraokeScorer.HOP_LENGTH)
        onset_ref = librosa.onset.onset_detect(
            y=ref_audio,
            sr=sr,
            hop_length=KaraokeScorer.HOP_LENGTH,
            units="time",
        )
        temp = None
        try:
            with tempfile.NamedTemporaryFile(dir=song_dir, suffix=".npz", delete=False) as handle:
                temp = Path(handle.name)
                np.savez_compressed(
                    handle,
                    ref_env=ref_env,
                    f0_ref=f0_ref,
                    onset_ref=onset_ref,
                    duration=np.array(duration),
                )
            os.replace(temp, cache_path)
        finally:
            if temp is not None:
                temp.unlink(missing_ok=True)
        return ref_env, f0_ref, onset_ref, duration

    @staticmethod
    def _extract_pitch(audio: np.ndarray, sr: int, hop_length: int) -> np.ndarray:
        import librosa

        fmin = float(librosa.note_to_hz("C2"))
        fmax = float(librosa.note_to_hz("C6"))
        method = os.environ.get("BEATSYNC_PITCH_METHOD", "yin" if _is_low_power_host() else "pyin").strip().lower()
        if method == "yin":
            f0 = librosa.yin(audio, fmin=fmin, fmax=fmax, sr=sr, hop_length=hop_length)
            invalid = (~np.isfinite(f0)) | (f0 <= fmin * 1.01) | (f0 >= fmax * 0.99)
            f0 = f0.astype(np.float64, copy=True)
            f0[invalid] = np.nan
            return f0
        f0, _, _ = librosa.pyin(audio, fmin=fmin, fmax=fmax, sr=sr, hop_length=hop_length)
        return f0

    @staticmethod
    def align_audio_delay(ref_env: np.ndarray, user_audio: np.ndarray, sr: int, max_delay_sec: float = 0.7):
        from scipy import signal

        sample_len = min(len(ref_env), len(user_audio), sr * 35)
        if sample_len <= 0:
            return user_audio, 0.0

        usr_env = np.abs(user_audio[:sample_len])
        if float(np.ptp(usr_env)) < 1e-6 or float(np.ptp(ref_env[:sample_len])) < 1e-6:
            return user_audio, 0.0

        # 16x 다운샘플링(1kHz, 1ms 정밀도) + FFT 상호상관으로 Pi 4 CPU 연산량 대폭 절감
        ds = 16 if sample_len >= 1600 else 1
        ref_ds = ref_env[:sample_len:ds]
        usr_ds = usr_env[:sample_len:ds]
        max_shift_ds = int((max_delay_sec * sr) / ds)

        corr = signal.correlate(usr_ds, ref_ds, mode="full", method="fft")
        lags = signal.correlation_lags(len(usr_ds), len(ref_ds), mode="full")

        valid_mask = (lags >= -max_shift_ds) & (lags <= max_shift_ds)
        best_lag = int(lags[valid_mask][np.argmax(corr[valid_mask])]) * ds

        if best_lag > 0:
            aligned_user = user_audio[best_lag:]
        elif best_lag < 0:
            aligned_user = np.pad(user_audio, (abs(best_lag), 0))
        else:
            aligned_user = user_audio

        return aligned_user, round(best_lag / sr, 3)

    @staticmethod
    def _has_valid_voice(audio: np.ndarray, hop_length: int) -> tuple[bool, np.ndarray]:
        import librosa

        rms = librosa.feature.rms(y=audio, hop_length=hop_length)[0]
        if rms.size == 0:
            return False, rms
        top_count = max(1, int(rms.size * 0.1))
        top_mean_rms = float(np.mean(np.sort(rms)[-top_count:]))
        return top_mean_rms >= MIN_ACTIVE_RMS, rms

    @staticmethod
    def _build_timeline(
        f0_r: np.ndarray,
        f0_u: np.ndarray,
        rms_usr: np.ndarray,
        onset_ref: np.ndarray,
        onset_usr: np.ndarray,
        target_lyrics: list,
        duration: float,
        sr: int,
        hop: int,
        total_units: int = 1,
        base_units: int = 0,
    ) -> list[dict]:
        """리플레이 차트 및 약점 구간 반복 연습을 위한 0.5초 단위 일치도 타임라인을 생성합니다."""
        import librosa

        total_dur = max(1.0, duration)
        step = 0.5
        times = np.arange(0.0, total_dur + 1e-6, step)
        timeline = []
        n_times = max(1, len(times))

        singable_ranges = [
            (float(line["start"]), float(line["end"]))
            for line in target_lyrics
            if str(line.get("score_text", "")).strip()
        ]

        valid_all = (~np.isnan(f0_r)) & (~np.isnan(f0_u)) & (rms_usr >= MIN_ACTIVE_RMS)
        midi_diff_all = np.zeros(len(f0_r), dtype=np.float64)
        if np.any(valid_all):
            midi_r_all = librosa.hz_to_midi(f0_r[valid_all])
            midi_u_all = librosa.hz_to_midi(f0_u[valid_all])
            midi_diff_all[valid_all] = np.clip(1.0 - (np.abs((midi_r_all - midi_u_all + 6) % 12 - 6) / 2.5), 0, 1)

        for idx, t in enumerate(times):
            if idx % 10 == 0 or idx + 1 == n_times:
                step_cur = base_units + int(((idx + 1) / n_times) * max(1, total_units - base_units))
                _update_score_progress(step_cur, total_units, "3. 음성 인식(STT) 발음 및 소절 타임라인 산출")

            in_singable = any(s <= t <= e for s, e in singable_ranges)
            if not in_singable:
                timeline.append({"time": round(float(t), 2), "score": None, "scored": False})
                continue

            win_start = max(0.0, t - 0.5)
            win_end = min(total_dur, t + 0.5)
            fr_start = int((win_start * sr) / hop)
            fr_end = min(len(f0_r), int((win_end * sr) / hop) + 1)

            if fr_end <= fr_start:
                timeline.append({"time": round(float(t), 2), "score": 0.0, "scored": True})
                continue

            seg_valid = valid_all[fr_start:fr_end]
            if np.any(seg_valid):
                p_acc = float(np.mean(midi_diff_all[fr_start:fr_end][seg_valid]))
            else:
                p_acc = 0.0

            ref_on = onset_ref[(onset_ref >= win_start) & (onset_ref <= win_end)]
            if len(ref_on) > 0 and len(onset_usr) > 0:
                matched = sum(1 for r_t in ref_on if np.min(np.abs(onset_usr - r_t)) <= 0.25)
                r_acc = matched / len(ref_on)
            elif len(ref_on) == 0:
                r_acc = p_acc
            else:
                r_acc = 0.0

            sec_score = round(min(100.0, max(0.0, (p_acc * 0.65 + r_acc * 0.35) * 100.0)), 1)
            timeline.append({"time": round(float(t), 2), "score": sec_score, "scored": True})

        return timeline

    @staticmethod
    def evaluate(
        vocal_path: Path,
        user_wav_path: Path,
        target_lyrics: list,
        pitch_shift: float = 0.0,
        tempo_rate: float = 1.0,
        client_total_units: int = 0,
    ) -> dict:
        import librosa
        from rapidfuzz import fuzz

        sr = 16000
        hop = KaraokeScorer.HOP_LENGTH
        song_dir = vocal_path.parent

        user_audio, _ = librosa.load(str(user_wav_path), sr=sr, mono=True)
        if len(user_audio) < sr * 2:
            raise ValueError("녹음된 음성 길이가 너무 짧습니다. 마이크 연결을 확인해주세요.")

        ref_env, f0_ref, onset_ref, ref_duration = KaraokeScorer._load_or_build_ref_features(song_dir, vocal_path, sr)
        usr_duration = round(len(user_audio) / sr * tempo_rate, 3)
        total_duration = max(ref_duration, usr_duration)

        tl_steps = max(1, int(np.ceil(max(1.0, total_duration) / 0.5)))
        total_units = max(client_total_units, tl_steps * 4)
        _update_score_progress(max(1, total_units // 10), total_units, "1. 녹음 파형 정리 및 원곡 보컬 딜레이 보정")

        has_voice, _ = KaraokeScorer._has_valid_voice(user_audio, hop)
        if not has_voice:
            empty_tl = [
                {
                    "time": round(float(t), 2),
                    "score": 0.0 if any(float(l["start"]) <= t <= float(l["end"]) and str(l.get("score_text", "")).strip() for l in target_lyrics) else None,
                    "scored": any(float(l["start"]) <= t <= float(l["end"]) and str(l.get("score_text", "")).strip() for l in target_lyrics),
                }
                for t in np.arange(0.0, max(1.0, total_duration) + 1e-6, 0.5)
            ]
            return {
                "total": 0.0,
                "pitch": 0.0,
                "rhythm": 0.0,
                "pronunciation": 0.0,
                "detected_delay_sec": 0.0,
                "recognized_text": "(감지된 목소리 없음 · 마이크 입력을 확인해 주세요)",
                "duration": total_duration,
                "timeline": empty_tl,
            }

        if tempo_rate != 1.0 and len(ref_env):
            ref_positions = np.arange(0, len(ref_env), tempo_rate)
            ref_env = np.interp(ref_positions, np.arange(len(ref_env)), ref_env)
        usr_aligned, detected_delay = KaraokeScorer.align_audio_delay(ref_env, user_audio, sr)
        _, rms_usr = KaraokeScorer._has_valid_voice(usr_aligned, hop)

        _update_score_progress(max(2, total_units // 4), total_units, "2. 피치(음정 40점) 및 온셋(박자 30점) 일치도 계산")

        f0_usr = KaraokeScorer._extract_pitch(usr_aligned, sr, hop)
        recording_indices = np.rint(np.arange(len(f0_ref)) / tempo_rate).astype(np.int64)
        recording_indices = recording_indices[recording_indices < min(len(f0_usr), len(rms_usr))]
        f0_r = f0_ref[:len(recording_indices)] * (2.0 ** (pitch_shift / 12.0))
        f0_u = f0_usr[recording_indices]
        song_rms = rms_usr[recording_indices]
        active_mask = song_rms >= MIN_ACTIVE_RMS

        valid = (~np.isnan(f0_r)) & (~np.isnan(f0_u)) & active_mask
        if int(np.sum(valid)) >= MIN_VOICED_FRAMES:
            midi_ref = librosa.hz_to_midi(f0_r[valid])
            midi_usr = librosa.hz_to_midi(f0_u[valid])
            diff = np.abs((midi_ref - midi_usr + 6) % 12 - 6)
            pitch_accuracy = float(np.mean(np.clip(1.0 - (diff / 2.5), 0, 1)))
        else:
            pitch_accuracy = 0.0
        pitch_score = pitch_accuracy * 40.0

        onset_frames = librosa.onset.onset_detect(y=usr_aligned, sr=sr, hop_length=hop, units="frames")
        valid_onset_frames = [
            fr for fr in onset_frames
            if fr < len(rms_usr) and rms_usr[fr] >= MIN_ACTIVE_RMS
        ]
        onset_usr = librosa.frames_to_time(valid_onset_frames, sr=sr, hop_length=hop) * tempo_rate

        if len(onset_ref) > 0 and len(onset_usr) > 0:
            matched = sum(1 for r_time in onset_ref if np.min(np.abs(onset_usr - r_time)) <= 0.25)
            rhythm_accuracy = matched / len(onset_ref)
        else:
            rhythm_accuracy = 0.0
        rhythm_score = rhythm_accuracy * 30.0

        from beatsync.karaoke.stt_config import (
            load_stt_settings,
            resolve_stt_language,
            transcribe_with_gemini,
            transcribe_with_openai,
        )

        stt_cfg = load_stt_settings()
        full_target_text = "".join(line.get("score_text", line["text"]) for line in target_lyrics).replace(" ", "")
        stt_lang = resolve_stt_language(stt_cfg.get("language", "auto"), full_target_text)
        provider = stt_cfg.get("provider", "local")

        stt_base = max(3, total_units // 2)
        provider_label = {
            "openai": f"OpenAI ({stt_cfg.get('openai_model', 'gpt-4o-transcribe')})",
            "gemini": f"Google AI ({stt_cfg.get('gemini_model', 'gemini-2.5-flash')})",
        }.get(provider, f"Faster-Whisper ({stt_cfg.get('local_model', 'large-v3-turbo')})")
        _update_score_progress(stt_base, total_units, f"3. {provider_label} 음성 인식으로 발음(30점) 분석 중")

        if provider == "openai":
            recognized_raw = transcribe_with_openai(
                usr_aligned,
                sr,
                api_key=stt_cfg.get("openai_api_key", ""),
                model=stt_cfg.get("openai_model", "gpt-4o-transcribe"),
                language=stt_lang,
            )
        elif provider == "gemini":
            recognized_raw = transcribe_with_gemini(
                usr_aligned,
                sr,
                api_key=stt_cfg.get("gemini_api_key", ""),
                model=stt_cfg.get("gemini_model", "gemini-2.5-flash"),
                language=stt_lang,
            )
        else:
            stt_model = get_whisper_model(stt_cfg.get("local_model"))
            segments, _ = stt_model.transcribe(
                usr_aligned,
                language=stt_lang,
                vad_filter=True,
                beam_size=1 if _is_low_power_host() else 5,
            )
            recognized_raw = "".join(seg.text for seg in segments)
        recognized_text = recognized_raw.replace(" ", "")

        tl_base = max(stt_base + 1, (total_units * 3) // 4)
        _update_score_progress(tl_base, total_units, "3. 음성 인식 발음 및 소절 타임라인 산출")

        if not recognized_text:
            pron_score = 0.0
        else:
            pron_score = (fuzz.ratio(full_target_text, recognized_text) / 100.0) * 30.0

        timeline = KaraokeScorer._build_timeline(
            f0_r,
            f0_u,
            song_rms,
            onset_ref,
            onset_usr,
            target_lyrics,
            total_duration,
            sr,
            hop,
            total_units=total_units,
            base_units=tl_base,
        )

        total_score = round(pitch_score + rhythm_score + pron_score, 1)
        _update_score_progress(total_units, total_units, "채점 완료")
        return {
            "total": min(100.0, total_score),
            "pitch": round(pitch_score, 1),
            "rhythm": round(rhythm_score, 1),
            "pronunciation": round(pron_score, 1),
            "detected_delay_sec": detected_delay,
            "recognized_text": recognized_text,
            "duration": total_duration,
            "timeline": timeline,
        }


@karaoke.get("/songs")
def list_songs():
    return jsonify({"songs": list_karaoke_items()})


@karaoke.get("/songs/<path:song_name>/lyrics")
def get_lyrics(song_name):
    try:
        lyrics_path = _find_song_dir(song_name) / "lyrics.json"
        if not lyrics_path.is_file():
            return jsonify(detail="가사를 찾을 수 없습니다."), 404
        return jsonify({"lyrics": json.loads(lyrics_path.read_text(encoding="utf-8"))})
    except ValueError as err:
        return jsonify(detail=str(err)), 400


@karaoke.put("/songs/<path:song_name>/lyrics")
def update_lyrics(song_name):
    try:
        song_dir = _find_song_dir(song_name)
    except ValueError as err:
        return jsonify(detail=str(err)), 400

    payload = request.get_json(silent=True)
    if not isinstance(payload, dict) or not isinstance(payload.get("lyrics"), list):
        return jsonify(detail="올바른 가사 목록(lyrics)을 전달해 주세요."), 400

    cleaned = []
    for item in payload["lyrics"]:
        if not isinstance(item, dict):
            continue
        try:
            start = round(max(0.0, float(item.get("start", 0.0))), 3)
            end = round(max(start, float(item.get("end", start + 3.0))), 3)
        except (TypeError, ValueError):
            continue
        text = str(item.get("text") or "").strip()
        score_text = str(item.get("score_text") if item.get("score_text") is not None else text).strip()
        if not text and not score_text:
            text = "간주 중"
        entry = {
            "start": start,
            "end": end,
            "text": text,
            "score_text": score_text,
        }
        raw_words = item.get("words")
        if isinstance(raw_words, list) and raw_words:
            valid_words = []
            for w in raw_words:
                if not isinstance(w, dict):
                    continue
                wt = str(w.get("word") or w.get("text") or "").strip()
                if not wt:
                    continue
                try:
                    ws = round(max(0.0, float(w.get("start", start))), 3)
                    we = round(max(ws, float(w.get("end", ws + 0.25))), 3)
                except (TypeError, ValueError):
                    continue
                valid_words.append({"word": wt, "start": ws, "end": we})
            if valid_words:
                entry["words"] = valid_words
        cleaned.append(entry)

    if not cleaned:
        return jsonify(detail="저장할 가사 항목이 비어 있습니다."), 400

    cleaned.sort(key=lambda x: (x["start"], x["end"]))
    lyrics_path = song_dir / "lyrics.json"
    lyrics_path.write_text(json.dumps(cleaned, ensure_ascii=False, indent=2), encoding="utf-8")
    return jsonify({"lyrics": cleaned})


@karaoke.get("/songs/<path:song_name>/inst")
def get_instrumental(song_name):
    try:
        inst_path = _find_stem_audio(_find_song_dir(song_name), "no_vocals")
        if not inst_path:
            return jsonify(detail="반주 파일을 찾을 수 없습니다."), 404
        return send_file(inst_path)
    except ValueError as err:
        return jsonify(detail=str(err)), 400


@karaoke.get("/songs/<path:song_name>/vocals")
def get_vocals(song_name):
    try:
        vocal_path = _find_stem_audio(_find_song_dir(song_name), "vocals")
        if not vocal_path:
            return jsonify(detail="원곡 보컬 파일을 찾을 수 없습니다."), 404
        return send_file(vocal_path)
    except ValueError as err:
        return jsonify(detail=str(err)), 400


@karaoke.get("/songs/<path:song_name>/cover")
def get_cover(song_name):
    try:
        song_dir = _find_song_dir(song_name)
        for name in ("cover.jpg", "cover.png"):
            cand = song_dir / name
            if cand.is_file():
                return send_file(cand)
        return jsonify(detail="앨범 아트가 없습니다."), 404
    except ValueError as err:
        return jsonify(detail=str(err)), 400

@karaoke.get("/songs/<path:song_name>/preview")
def get_preview_audio(song_name):
    try:
        song_dir = _find_song_dir(song_name)
        if not song_dir.is_dir():
            return jsonify(detail=f"곡 폴더를 찾을 수 없습니다: {song_name}"), 404

        orig_file = next(
            (f for f in song_dir.iterdir() if f.is_file() and f.stem == "original" and f.suffix.lower() in AUDIO_EXTS),
            None,
        )
        if orig_file and orig_file.is_file():
            return send_file(orig_file)

        inst_path = _find_stem_audio(song_dir, "no_vocals")
        if inst_path:
            return send_file(inst_path)

        return jsonify(detail="미리듣기 오디오 파일을 찾을 수 없습니다."), 404
    except ValueError as err:
        return jsonify(detail=str(err)), 400


@karaoke.get("/prepare/status")
def prepare_karaoke_status():
    data = dict(_prepare_state)
    if data["running"] and data["started_at"] > 0:
        sec = int(time.monotonic() - data["started_at"])
        data["wall_elapsed"] = f"{sec // 60:02d}:{sec % 60:02d}"
    else:
        data["wall_elapsed"] = data.get("elapsed", "00:00")
    return jsonify(data)


@karaoke.post("/prepare")
def prepare_karaoke_track():
    if _prepare_state["running"]:
        return jsonify(detail="이미 다른 노래를 전처리하는 중입니다. 완료 후 시도해 주세요."), 409

    audio_file = request.files.get("audio_file")
    lyric_file = request.files.get("lyric_file")
    custom_title = request.form.get("song_name", "").strip()

    if not audio_file or not audio_file.filename:
        return jsonify(detail="전처리할 음원 파일을 선택해 주세요."), 400

    orig_ext = Path(audio_file.filename).suffix.lower()
    if orig_ext not in AUDIO_EXTS:
        return jsonify(detail=f"지원하지 않는 오디오 형식입니다: {orig_ext}"), 400

    song_slug = safe_item_name(custom_title or Path(audio_file.filename).stem, fallback="song")
    tmp_dir = tempfile.mkdtemp(prefix="beatsync_karaoke_prep_")
    tmp_path = Path(tmp_dir)
    saved_audio = tmp_path / f"{song_slug}{orig_ext}"
    audio_file.save(saved_audio)

    precision_sync = str(request.form.get("precision_sync", "")).strip().lower() in {"1", "true", "on", "yes"}
    lyric_arg = ""
    if lyric_file and lyric_file.filename:
        lyric_ext = Path(lyric_file.filename).suffix.lower()
        if lyric_ext not in {".lrc", ".txt"}:
            shutil.rmtree(tmp_dir, ignore_errors=True)
            return jsonify(detail="가사 파일은 .lrc 또는 .txt만 지원합니다."), 400
        saved_lyric = tmp_path / f"{song_slug}{lyric_ext}"
        lyric_file.save(saved_lyric)
        lyric_arg = str(saved_lyric)

    _prepare_state.update({
        "running": True,
        "song_name": song_slug,
        "stage": "전처리 시작 중...",
        "percent": 0,
        "elapsed": "00:00",
        "remaining": "계산 중",
        "started_at": time.monotonic(),
        "error": None,
        "done": False,
    })

    def on_progress(percent=0, stage="", elapsed="", remaining=""):
        _prepare_state["percent"] = percent
        if stage:
            _prepare_state["stage"] = stage
        if elapsed:
            _prepare_state["elapsed"] = elapsed
        if remaining:
            _prepare_state["remaining"] = remaining

    def worker():
        try:
            from beatsync.karaoke.song_preparer import prepare_song

            with _prepare_lock:
                prepare_song(saved_audio, lyric_arg, precision_sync=precision_sync, progress_cb=on_progress)
            songs = list_karaoke_items()
            if not any(item["name"] == song_slug for item in songs):
                _prepare_state["error"] = "음원 분리는 완료되었으나 가사를 찾지 못했습니다. .lrc/.txt 파일을 함께 첨부해 주세요."
            else:
                _prepare_state["percent"] = 100
                _prepare_state["stage"] = "전처리 완료"
                _prepare_state["done"] = True
        except Exception as err:
            _prepare_state["error"] = f"노래 전처리 오류: {err}"
        finally:
            _prepare_state["running"] = False
            shutil.rmtree(tmp_dir, ignore_errors=True)

    threading.Thread(target=worker, daemon=True).start()
    return jsonify({"status": "started", "name": song_slug}), 202



@karaoke.get("/stt-settings")
def get_stt_settings_route():
    from beatsync.karaoke.stt_config import public_stt_settings
    return jsonify(public_stt_settings())


@karaoke.put("/stt-settings")
def update_stt_settings_route():
    global _whisper_model, _whisper_model_name
    from beatsync.karaoke.stt_config import public_stt_settings, save_stt_settings

    payload = request.get_json(silent=True) or {}
    if not isinstance(payload, dict):
        return jsonify(detail="잘못된 설정 요청 형식입니다."), 400
    prev_local = public_stt_settings().get("local_model")
    saved = save_stt_settings(payload)
    if saved.get("local_model") != prev_local:
        with _whisper_lock:
            _whisper_model = None
            _whisper_model_name = None
    return jsonify(public_stt_settings())


@karaoke.get("/score/status")
def get_score_status():
    with _score_lock:
        data = dict(_score_state)
    if data.get("running") and data.get("started_at", 0) > 0:
        sec = int(time.monotonic() - data["started_at"])
        data["elapsed"] = f"{sec // 60:02d}:{sec % 60:02d}"
    else:
        data["elapsed"] = "00:00"
    return jsonify(data)


@karaoke.post("/score")
def score_singing():
    song_name = request.form.get("song_name", "")
    audio_file = request.files.get("audio_file")
    if not song_name or not audio_file:
        return jsonify(detail="곡 이름과 녹음 파일이 필요합니다."), 400

    try:
        pitch_shift = float(request.form.get("pitch_shift", 0))
        tempo_rate = float(request.form.get("tempo_rate", 1))
        client_total_units = int(request.form.get("total_units", 0) or 0)
        if not (-6 <= pitch_shift <= 6 and .5 <= tempo_rate <= 2.0):
            raise ValueError
        if not (math.isclose(pitch_shift * 2, round(pitch_shift * 2), abs_tol=1e-6)
                and math.isclose(tempo_rate * 20, round(tempo_rate * 20), abs_tol=1e-6)):
            raise ValueError
    except ValueError:
        return jsonify(detail="키는 −6~+6 범위에서 0.5반음, 속도는 0.5~2.0 범위에서 0.05배씩 선택하세요."), 400

    try:
        song_dir = _find_song_dir(song_name)
    except ValueError as err:
        return jsonify(detail=str(err)), 400

    vocal_path = _find_stem_audio(song_dir, "vocals")
    lyrics_path = song_dir / "lyrics.json"
    if not vocal_path or not lyrics_path.is_file():
        return jsonify(detail="원곡 보컬 또는 가사 파일이 없습니다."), 404

    target_lyrics = json.loads(lyrics_path.read_text(encoding="utf-8"))

    if not _score_run_lock.acquire(blocking=False):
        return jsonify(detail="이미 다른 노래를 채점하는 중입니다. 완료 후 다시 시도해 주세요."), 409

    with _score_lock:
        _score_state.update({
            "running": True,
            "current": 0,
            "total": max(1, client_total_units),
            "percent": 0,
            "started_at": time.monotonic(),
            "stage": "녹음 파일 준비 중",
            "error": None,
            "done": False,
        })

    with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as tmp_wav:
        audio_file.save(tmp_wav)
        tmp_wav_path = Path(tmp_wav.name)

    try:
        result = KaraokeScorer.evaluate(
            vocal_path,
            tmp_wav_path,
            target_lyrics,
            pitch_shift,
            tempo_rate,
            client_total_units=client_total_units,
        )
        with _score_lock:
            _score_state["current"] = max(1, _score_state["total"])
            _score_state["percent"] = 100
            _score_state["stage"] = "채점 완료"
            _score_state["done"] = True
        return jsonify(result)
    except ImportError as err:
        err_msg = f"노래 채점에 필요한 패키지가 없습니다 ({err.name}). start_win.bat 또는 bash start.sh로 환경을 다시 설치하세요."
        with _score_lock:
            _score_state["error"] = err_msg
        return jsonify(detail=err_msg), 503
    except ValueError as err:
        with _score_lock:
            _score_state["error"] = str(err)
        return jsonify(detail=str(err)), 422
    except Exception as err:
        with _score_lock:
            _score_state["error"] = str(err)
        return jsonify(detail=str(err)), 500
    finally:
        with _score_lock:
            _score_state["running"] = False
        _score_run_lock.release()
        tmp_wav_path.unlink(missing_ok=True)