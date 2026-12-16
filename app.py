#!/usr/bin/env python3
"""Local SyncStage web UI, dance/karaoke library I/O, file analysis and avatar practice."""

import base64
import io
import math
import os
os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '2')
import shutil
import socket
import ssl
import struct
import subprocess
import sys
import tempfile
import threading
import time
import webbrowser
from contextlib import ExitStack
from pathlib import Path

from flask import Flask, jsonify, render_template, request, send_file
from werkzeug.utils import secure_filename

from beatsync.dance.avatar_backend import analysis_lock, avatar
from beatsync.dance.audio_alignment import read_audio, suggest_offset
from beatsync.karaoke.karaoke_backend import karaoke
from beatsync.paths import BASE_DIR
from beatsync.library import (
    VIDEO_EXTS,
    dance_video_source,
    invalidate_dance_catalog_cache,
    list_dance_items,
    safe_item_name,
    save_dance_reference,
)
from beatsync.dance.pose_comparator import compare_csv_files
from beatsync.dance.pose_config import detect_pose_capabilities, public_pose_settings, save_pose_settings
from beatsync.dance.pose_extractor import ANIMATION_SAMPLE_FPS, MoveNet, default_inference_threads, extract_video, get_cached_pose_estimator, reset_pose_estimator_cache
from beatsync.dance.usb_camera import enumerate_cameras


app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 500 * 1024 * 1024
app.register_blueprint(avatar)
app.register_blueprint(karaoke)

_dance_prepare_lock = threading.Lock()
_dance_prepare_state = {
    "running": False,
    "dance_name": "",
    "stage": "대기 중",
    "percent": 0,
    "wall_elapsed": "00:00",
    "started_at": 0.0,
    "error": None,
    "done": False,
}


def save_uploaded_file(upload, folder, prefix):
    name = secure_filename(upload.filename) or f"{prefix}.mp4"
    path = folder / f"{prefix}_{name}"
    upload.save(path)
    return path


def extract_upload(upload, folder, name, model, start, animation_tracks=None):
    # One timestamp and 17 (x, y, confidence) triples per row, little-endian float32.
    # Collect while decoding so that replay never runs a second pass over the video.
    packed = bytearray()

    def collect(timestamp, points):
        packed.extend(struct.pack("<f", timestamp))
        packed.extend(points.astype("<f4", copy=False).tobytes())

    try:
        result = extract_video(
            save_uploaded_file(upload, folder, name),
            folder / f"{name}.csv",
            estimator=model,
            start_time=start,
            sample_fps=ANIMATION_SAMPLE_FPS if animation_tracks is not None else 10,
            on_pose=collect if animation_tracks is not None else None,
        )
        if animation_tracks is not None:
            animation_tracks[name] = base64.b64encode(packed).decode("ascii")
        return result
    except (OSError, RuntimeError, ValueError) as error:
        raise ValueError(f"{upload.filename}: {error}") from error


def parse_start(name):
    try:
        start = float(request.form.get(name, "0"))
        if math.isfinite(start) and start >= 0:
            return start
    except (ValueError, TypeError):
        pass
    raise ValueError("시작점은 0초 이상이며 영상 길이 안에 있어야 합니다.")


@app.errorhandler(413)
def upload_too_large(_error):
    return jsonify(error="올린 영상이 업로드 한도(요청당 500MB)를 초과합니다."), 413


@app.get("/")
def index():
    return render_template("index.html")

_metrics_lock = threading.Lock()
_prev_cpu_sample = None


def _is_raspberry_pi() -> bool:
    if os.name != "posix":
        return False
    for model_path in (
        Path("/proc/device-tree/model"),
        Path("/sys/firmware/devicetree/base/model"),
    ):
        try:
            if model_path.is_file() and "raspberry pi" in model_path.read_text(errors="ignore").lower():
                return True
        except OSError:
            pass
    return False


def _read_rpi_temp_c():
    try:
        raw = Path("/sys/class/thermal/thermal_zone0/temp").read_text(encoding="utf-8").strip()
        return round(int(raw) / 1000.0, 1)
    except (OSError, ValueError):
        return None


def _read_cpu_percent():
    global _prev_cpu_sample
    try:
        line = Path("/proc/stat").read_text(encoding="utf-8").splitlines()[0]
        parts = [int(x) for x in line.split()[1:9]]
        idle = parts[3] + (parts[4] if len(parts) > 4 else 0)
        total = sum(parts)
    except (OSError, ValueError, IndexError):
        return None
    with _metrics_lock:
        prev = _prev_cpu_sample
        _prev_cpu_sample = (total, idle)
    if prev is None:
        return 0.0
    dt_total = total - prev[0]
    dt_idle = idle - prev[1]
    if dt_total <= 0:
        return 0.0
    return round(max(0.0, min(100.0, (1.0 - dt_idle / dt_total) * 100.0)), 1)


_shutdown_lock = threading.Lock()
_shutdown_timer = None


def _cancel_scheduled_shutdown():
    global _shutdown_timer
    with _shutdown_lock:
        if _shutdown_timer is not None:
            _shutdown_timer.cancel()
            _shutdown_timer = None


def _perform_shutdown():
    try:
        from beatsync.dance.avatar_backend import current_session, session_lock
        with session_lock:
            if current_session is not None:
                current_session.cancel("브라우저 창이 닫혀 서버를 종료합니다.")
    except Exception:
        pass
    print("\n브라우저 창이 닫혀 BeatSync 서버를 자동 종료합니다.", flush=True)
    os._exit(0)


@app.before_request
def _keep_alive_on_request():
    if request.path != "/api/system/bye":
        _cancel_scheduled_shutdown()


@app.post("/api/system/hello")
def system_hello():
    _cancel_scheduled_shutdown()
    return ("", 204)


@app.post("/api/system/bye")
def system_bye():
    global _shutdown_timer
    if os.environ.get("BEATSYNC_AUTO_EXIT", "1") == "0":
        return ("", 204)
    with _shutdown_lock:
        if _shutdown_timer is not None:
            _shutdown_timer.cancel()
        _shutdown_timer = threading.Timer(6.0, _perform_shutdown)
        _shutdown_timer.daemon = True
        _shutdown_timer.start()
    return ("", 204)


@app.get("/api/system/metrics")
def system_metrics():
    if not _is_raspberry_pi():
        resp = jsonify({"is_rpi": False})
        resp.headers["Cache-Control"] = "no-store"
        return resp
    resp = jsonify({
        "is_rpi": True,
        "cpu_percent": _read_cpu_percent(),
        "temp_c": _read_rpi_temp_c(),
    })
    resp.headers["Cache-Control"] = "no-store"
    return resp



@app.get("/api/dance/pose-settings")
def dance_pose_settings_get():
    """댄스방 포즈 추정 모델·하드웨어 사양·카메라 목록 및 현재 설정을 반환합니다."""
    probe = request.args.get("probe_cameras", "").strip().lower() in {"1", "true", "yes"}
    resp = jsonify(public_pose_settings(probe_cameras=probe))
    resp.headers["Cache-Control"] = "no-store"
    return resp


@app.put("/api/dance/pose-settings")
def dance_pose_settings_put():
    """댄스방 포즈 모델 및 1대/2대 카메라 설정을 저장하고 캐시를 초기화합니다."""
    data = request.get_json(silent=True) or {}
    if not isinstance(data, dict):
        return jsonify(error="설정 형식이 올바르지 않습니다."), 400
    save_pose_settings(data)
    reset_pose_estimator_cache()
    invalidate_dance_catalog_cache()
    resp = jsonify(public_pose_settings(probe_cameras=True))
    resp.headers["Cache-Control"] = "no-store"
    return resp


@app.get("/api/dance/cameras")
def dance_cameras_list():
    """현재 연결된 웹캠 목록을 다시 탐색해 반환합니다."""
    resp = jsonify({"cameras": enumerate_cameras()})
    resp.headers["Cache-Control"] = "no-store"
    return resp


@app.get("/api/dance/library")
def dance_library_list():
    """library/dance/ 에 저장된 안무 영상 및 전처리 CSV 목록을 반환합니다."""
    refresh = request.args.get("refresh", "").strip().lower() in {"1", "true", "yes"}
    return jsonify({"items": list_dance_items(force_refresh=refresh)})


@app.post("/api/dance/library")
def dance_library_save():
    """기준 안무 영상과 선택적 CSV를 library/dance/<이름>/ 폴더에 저장합니다. 영상만 올리면 관절 CSV를 자동 추출합니다."""
    video_upload = request.files.get("video")
    csv_upload = request.files.get("csv")
    custom_name = request.form.get("name", "").strip()

    if not video_upload and not csv_upload:
        return jsonify(error="저장할 영상 또는 CSV 파일을 선택하세요."), 400

    item_name = custom_name or (video_upload.filename if video_upload else csv_upload.filename)
    try:
        with tempfile.TemporaryDirectory(prefix="beatsync_lib_") as tmp_dir:
            tmp_folder = Path(tmp_dir)
            saved_vid = save_uploaded_file(video_upload, tmp_folder, "raw") if video_upload and video_upload.filename else None
            saved_csv = save_uploaded_file(csv_upload, tmp_folder, "raw") if csv_upload and csv_upload.filename else None
            if saved_vid and not saved_csv:
                from beatsync.dance.dance_preparer import prepare_dance
                with analysis_lock:
                    item_dir = prepare_dance(saved_vid, custom_name=item_name)
            else:
                from beatsync.library import extract_model_id_from_filename
                csv_model = extract_model_id_from_filename(csv_upload.filename) if csv_upload else None
                item_dir = save_dance_reference(item_name, source_video=saved_vid, source_csv=saved_csv, model_id=csv_model)
            return jsonify({"status": "ok", "name": item_dir.name, "items": list_dance_items()}), 201
    except (ValueError, RuntimeError, OSError) as err:
        return jsonify(error=str(err)), 400


@app.get("/api/dance/prepare/status")
def dance_prepare_status():
    with _dance_prepare_lock:
        data = dict(_dance_prepare_state)
    if data["running"] and data["started_at"] > 0:
        sec = int(time.monotonic() - data["started_at"])
        data["wall_elapsed"] = f"{sec // 60:02d}:{sec % 60:02d}"
    return jsonify(data)


@app.post("/api/dance/prepare")
def dance_prepare_track():
    """노래방과 동일하게 댄스 기준 영상을 백그라운드에서 단독 전처리해 library/dance/에 저장합니다."""
    with _dance_prepare_lock:
        if _dance_prepare_state["running"]:
            return jsonify(error="이미 다른 안무 영상을 전처리하는 중입니다. 완료 후 시도해 주세요."), 409

    video_file = request.files.get("video_file") or request.files.get("video")
    custom_name = request.form.get("dance_name", "").strip()
    if not video_file or not video_file.filename:
        return jsonify(error="전처리할 안무 영상을 선택해 주세요."), 400

    ext = Path(video_file.filename).suffix.lower() or ".mp4"
    if ext not in VIDEO_EXTS:
        return jsonify(error=f"지원하지 않는 영상 형식입니다: {ext}"), 400

    dance_slug = safe_item_name(custom_name, fallback="dance", strip_ext=False) if custom_name else safe_item_name(video_file.filename, fallback="dance")
    tmp_dir = tempfile.mkdtemp(prefix="beatsync_dance_prep_")
    saved_video = Path(tmp_dir) / f"{dance_slug}{ext}"
    video_file.save(saved_video)

    with _dance_prepare_lock:
        _dance_prepare_state.update({
            "running": True,
            "dance_name": dance_slug,
            "stage": "전처리 시작 중...",
            "percent": 0,
            "wall_elapsed": "00:00",
            "started_at": time.monotonic(),
            "error": None,
            "done": False,
        })

    def on_progress(percent=0, stage=""):
        with _dance_prepare_lock:
            _dance_prepare_state["percent"] = percent
            if stage:
                _dance_prepare_state["stage"] = stage

    def worker():
        try:
            from beatsync.dance.dance_preparer import prepare_dance
            with analysis_lock:
                prepare_dance(saved_video, custom_name=dance_slug, progress_cb=on_progress)
            invalidate_dance_catalog_cache()
            with _dance_prepare_lock:
                _dance_prepare_state["percent"] = 100
                _dance_prepare_state["stage"] = "전처리 완료"
                _dance_prepare_state["done"] = True
        except Exception as err:
            with _dance_prepare_lock:
                _dance_prepare_state["error"] = f"안무 전처리 오류: {err}"
        finally:
            with _dance_prepare_lock:
                _dance_prepare_state["running"] = False
            shutil.rmtree(tmp_dir, ignore_errors=True)

    threading.Thread(target=worker, daemon=True, name="beatsync-dance-prep").start()
    return jsonify({"status": "started", "name": dance_slug}), 202


@app.get("/api/dance/library/<item_name>/video")
def dance_library_video(item_name):
    """library/dance/<item_name>/ 의 기준 영상을 반환합니다."""
    try:
        return send_file(dance_video_source(item_name).video, conditional=True)
    except (ValueError, FileNotFoundError) as err:
        return jsonify(error=str(err)), 404


@app.get("/api/dance/library/<item_name>/csv")
def dance_library_csv(item_name):
    """library/dance/<item_name>/reference_keypoints_<model>.csv 파일을 반환합니다."""
    try:
        from beatsync.library import dance_item_files
        video, csv_path = dance_item_files(item_name)
        if video:
            csv_path = dance_video_source(item_name).csv
        if not csv_path:
            return jsonify(error="전처리된 관절 CSV가 없습니다."), 404
        return send_file(csv_path, mimetype="text/csv")
    except ValueError as err:
        return jsonify(error=str(err)), 400
    except FileNotFoundError as err:
        return jsonify(error=str(err)), 404


@app.post("/api/dance/align-audio")
def align_audio():
    reference, player = request.files.get("reference"), request.files.get("player")
    library_name = request.form.get("library_name", "").strip()
    if not (reference or library_name) or not player:
        return jsonify(error="기준 영상과 내 영상을 먼저 선택해 주세요."), 400
    try:
        with tempfile.TemporaryDirectory(prefix="beatsync_sync_") as temp:
            folder = Path(temp)
            if reference:
                reference_path = save_uploaded_file(reference, folder, "reference")
            else:
                reference_path = dance_video_source(library_name).video
            ref_audio = read_audio(reference_path)
            player_audio = read_audio(save_uploaded_file(player, folder, "player"))
            return jsonify(suggest_offset(ref_audio, player_audio))
    except FileNotFoundError as error:
        return jsonify(error=str(error)), 404
    except ValueError as error:
        return jsonify(error=str(error)), 422
    except (OSError, subprocess.TimeoutExpired):
        return jsonify(error="음악을 읽지 못했어요. 각 영상에서 같은 동작을 직접 선택해 주세요."), 422


@app.post("/api/dance/align-motion")
def align_motion():
    from beatsync.dance.pose_alignment import find_pose_candidates_from_csv
    from beatsync.dance.upload_store import STORE
    if not all(request.form.get(key) for key in ("reference_id", "player_id")):
        return jsonify(error="기준 영상과 내 영상을 먼저 선택해 주세요."), 400
    try:
        with STORE.hold(request.form.get("reference_id")) as ref, STORE.hold(request.form.get("player_id")) as player:
            aspects = []
            for key, track in (("reference_aspect", ref), ("player_aspect", player)):
                aspect = float(request.form.get(key, track.aspect))
                if not math.isfinite(aspect) or not .1 <= aspect <= 10:
                    raise ValueError("원본 화면 비율을 확인해 주세요.")
                aspects.append(aspect)
            candidates = find_pose_candidates_from_csv(ref.csv, player.csv, reference_aspect=aspects[0], player_aspect=aspects[1])
            if not candidates:
                return jsonify(error="충분히 비슷한 동작을 찾지 못했어요. 손이나 발이 움직이는 같은 순간을 직접 선택해 주세요."), 422
            with tempfile.TemporaryDirectory(prefix="beatsync_candidates_") as temp:
                for item in candidates:
                    scored, _ = compare_range(ref, player, (item["reference_start"], item["player_start"]),
                                              item["duration"], item["mirror"], Path(temp))
                    item["score"] = scored["score"]
            candidates.sort(key=lambda item: (item["score"] is not None, item["score"] or 0, item["duration"]), reverse=True)
            return jsonify(candidates=candidates)
    except KeyError as error:
        return expired(error)
    except (ValueError, RuntimeError, OSError) as error:
        return jsonify(error=f"동작을 비교하지 못했어요. {error}"), 422


def expired(error):
    return jsonify(expired_id=error.args[0], error="임시 관절 기록이 만료됐어요. 영상을 다시 준비합니다."), 410


@app.post("/api/dance/tracks")
def register_track():
    from beatsync.dance.upload_store import STORE
    video = request.files.get("video")
    library_name = request.form.get("library_name", "").strip()
    if not (video and video.filename) and not library_name:
        return jsonify(error="관절을 추출할 영상을 선택해 주세요."), 400
    try:
        if library_name and not (video and video.filename):
            with analysis_lock:
                track = STORE.create_library_track(dance_video_source(library_name))
        elif Path(video.filename).suffix.lower() == ".csv":
            track = STORE.create(video, None)
        else:
            with analysis_lock:
                track = STORE.create(video, get_cached_pose_estimator(threads=default_inference_threads("general"), role="general"))
        return jsonify(id=track.key, duration=track.frames / track.fps, aspect=track.aspect), 201
    except FileNotFoundError as error:
        return jsonify(error=str(error)), 404
    except (ValueError, RuntimeError, OSError) as error:
        return jsonify(error=f"관절 추출 오류: {error}"), 422


@app.post("/api/dance/export-csv")
def export_csv():
    from beatsync.dance.upload_store import STORE
    key = request.form.get("video_id")
    if not key:
        return jsonify(error="먼저 영상을 선택해 주세요."), 400
    try:
        with STORE.hold(key) as track:
            source = track.video if track.video.suffix == ".csv" else track.csv
            return send_file(io.BytesIO(source.read_bytes()), mimetype="text/csv",
                             as_attachment=True, download_name=f"{Path(track.name).stem}_{getattr(track, 'model_id', None) or 'pose'}_관절.csv")
    except KeyError as error:
        return expired(error)


def parse_duration(name):
    if not request.form.get(name):
        return None
    duration = parse_start(name)
    if duration <= 0:
        raise ValueError("비교 구간의 길이는 0초보다 길어야 합니다.")
    return duration


def compare_range(ref, player, starts, duration, mirror, folder, *, animation=False, label="p1"):
    from beatsync.dance.upload_store import cut_track
    reference_csv = folder / f"ref_{label}.csv"
    player_csv = folder / f"{label}.csv"
    cut_track(ref, starts[0], duration, reference_csv)
    player_animation = cut_track(player, starts[1], duration, player_csv, animation=animation)
    result = compare_csv_files(reference_csv, player_csv, folder, mirror, preserve_time_origin=True)
    return result, player_animation


@app.post("/api/dance/pose-preview")
def uploaded_pose_preview():
    from beatsync.dance.upload_store import STORE, cut_track
    try:
        with STORE.hold(request.form.get("video_id")) as track, tempfile.TemporaryDirectory() as tmp:
            packed = cut_track(track, 0., None, Path(tmp) / "preview.csv", animation=True)
            return jsonify(poses=packed, duration=track.frames / track.fps, aspect=track.aspect)
    except KeyError as error:
        return expired(error)
    except (ValueError, OSError) as error:
        return jsonify(error=str(error)), 422


@app.post("/api/dance/csv-result")
def uploaded_csv_result():
    from beatsync.dance.upload_store import STORE
    try:
        with STORE.hold(request.form.get("reference_id")) as ref, STORE.hold(request.form.get("player_id")) as player:
            with tempfile.TemporaryDirectory() as tmp:
                scored, _ = compare_range(ref, player, (parse_start("reference_start"), parse_start("player_start")),
                                          parse_duration("duration"), request.form.get("mirror") == "true", Path(tmp))
                return jsonify(score=scored["score"], timeline_csv=Path(scored["timeline_csv"]).read_text(encoding="utf-8-sig"))
    except KeyError as error:
        return expired(error)
    except (ValueError, OSError) as error:
        return jsonify(error=str(error)), 422


@app.post("/api/dance/try-range")
def try_range():
    from beatsync.dance.upload_store import STORE
    if not all(request.form.get(key) for key in ("reference_id", "player_id")):
        return jsonify(error="기준 영상과 내 영상을 먼저 선택해 주세요."), 400
    try:
        with STORE.hold(request.form.get("reference_id")) as ref, STORE.hold(request.form.get("player_id")) as player:
            with tempfile.TemporaryDirectory(prefix="beatsync_trial_") as temp:
                starts = (parse_start("reference_start"), parse_start("player_start"))
                duration = parse_duration("duration")
                mirror = request.form.get("mirror") == "true"
                on, _ = compare_range(ref, player, starts, duration, mirror, Path(temp))
                # Hold interval length and mirror constant so this comparison isolates the start setting.
                off, _ = compare_range(ref, player, (0., 0.), duration, mirror, Path(temp))
                return jsonify(on=on["score"], off=off["score"], duration=duration)
    except KeyError as error:
        return expired(error)
    except (OSError, ValueError, RuntimeError) as error:
        return jsonify(error=str(error)), 422


def analyze_tracks():
    from beatsync.dance.upload_store import STORE, cut_track
    try:
        with ExitStack() as stack:
            folder = Path(stack.enter_context(tempfile.TemporaryDirectory(prefix="beatsync_ranges_")))
            ref = stack.enter_context(STORE.hold(request.form["reference_id"]))
            players = ["player1"] + (["player2"] if request.form.get("player2_id") else [])
            starts = {key: parse_start(key + "_start") for key in ["reference", *players]}
            durations = {key: parse_duration(key + "_duration") for key in players}
            result = {"status": "ok", "p2_score": None, "p2_csv": None}
            animation = request.form.get("animation") == "true"
            if animation:
                length = None if None in durations.values() else max(durations.values())
                result["animation_tracks"] = {"reference": cut_track(ref, starts["reference"], length, folder / "animation.csv", animation=True)}
            for key in players:
                player = stack.enter_context(STORE.hold(request.form[key + "_id"]))
                label = "p" + key[-1]
                mirror = request.form.get(key + "_mirror", request.form.get("mirror", "false")) == "true"
                scored, packed = compare_range(ref, player, (starts["reference"], starts[key]), durations[key],
                                               mirror, folder, animation=animation, label=label)
                result[label + "_score"] = scored["score"]
                result[label + "_csv"] = Path(scored["timeline_csv"]).read_text(encoding="utf-8-sig")
                if animation:
                    result["animation_tracks"][label] = packed
            if not ref.library_name:
                save_dance_reference(ref.name, source_video=ref.video if ref.video.suffix != ".csv" else None, source_csv=ref.csv,
                                     meta={"fps": ref.fps, "duration": round(ref.frames / ref.fps, 3)})
            return jsonify(result)
    except KeyError as error:
        return expired(error)
    except (OSError, RuntimeError, ValueError) as error:
        return jsonify(error=str(error)), 422


@app.post("/api/analyze")
def analyze():
    if request.form.get("reference_id") and request.form.get("player1_id"):
        return analyze_tracks()
    reference = request.files.get("reference")
    player1 = request.files.get("player1")
    player2 = request.files.get("player2")
    mirror = request.form.get("mirror", "false").lower() == "true"
    if not reference or not player1:
        return jsonify(error="기준 안무 영상과 플레이어 1 영상을 선택하세요."), 400
    try:
        starts = {key: parse_start(f"{key}_start") for key in ("reference", "player1", "player2")}
    except ValueError as error:
        return jsonify(error=str(error)), 400

    try:
        with analysis_lock, tempfile.TemporaryDirectory(prefix="beatsync_upload_") as directory:
            folder = Path(directory)
            model = get_cached_pose_estimator(role="general")
            ref = extract_upload(reference, folder, "reference", model, starts["reference"], animation_tracks := {} if request.form.get("animation") == "true" else None)
            ref_raw_path = folder / f"reference_{secure_filename(reference.filename) or 'reference.mp4'}"
            save_dance_reference(
                reference.filename,
                source_video=ref_raw_path,
                source_csv=Path(ref["csv"]),
                meta={"fps": ref["source_fps"], "duration": round(ref["source_frames"] / ref["source_fps"], 3)},
            )
            result = {"status": "ok", "p2_score": None, "p2_csv": None}
            for asset, key, upload in (("player1", "p1", player1), ("player2", "p2", player2)):
                if upload:
                    player = extract_upload(upload, folder, key, model, starts[asset], animation_tracks)
                    comparison = compare_csv_files(ref["csv"], player["csv"], folder, mirror)
                    result[f"{key}_score"] = comparison["score"]
                    result[f"{key}_csv"] = Path(comparison["timeline_csv"]).read_text(encoding="utf-8-sig")
            if animation_tracks is not None:
                result["animation_tracks"] = animation_tracks
            return jsonify(result)
    except (OSError, RuntimeError, ValueError) as error:
        app.logger.warning("Video analysis failed: %s", error)
        return jsonify(error=f"영상 분석 오류: {error}"), 422


def _local_lan_ips():
    ips = []
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.connect(("8.8.8.8", 80))
            ip = s.getsockname()[0]
            if ip and not ip.startswith(("127.", "169.254.")):
                ips.append(ip)
    except OSError:
        pass
    try:
        for info in socket.getaddrinfo(socket.gethostname(), None, socket.AF_INET):
            ip = info[4][0]
            if ip and not ip.startswith(("127.", "169.254.")) and ip not in ips:
                ips.append(ip)
    except OSError:
        pass
    return ips


def _ensure_local_https_cert():
    """같은 네트워크 다른 기기에서 마이크/카메라(getUserMedia)를 쓸 수 있도록 로컬 자체 서명 HTTPS 인증서를 생성합니다."""
    import datetime
    import ipaddress

    cert_dir = BASE_DIR / "models" / "certs"
    cert_dir.mkdir(parents=True, exist_ok=True)
    cert_path = cert_dir / "beatsync.crt"
    key_path = cert_dir / "beatsync.key"
    lan_ips = _local_lan_ips()
    ip_marker = cert_dir / "ips.txt"
    expected_ips = "v2:" + ",".join(sorted(lan_ips))

    if cert_path.is_file() and key_path.is_file() and ip_marker.is_file():
        if ip_marker.read_text(encoding="utf-8").strip() == expected_ips:
            return str(cert_path), str(key_path)

    try:
        import cryptography  # noqa: F401
    except ImportError:
        try:
            print("HTTPS 인증서 생성을 위해 cryptography를 설치하는 중...", flush=True)
            subprocess.run([sys.executable, "-m", "pip", "install", "-q", "cryptography"], check=True, timeout=60)
        except Exception:
            pass

    try:
        from cryptography import x509
        from cryptography.hazmat.primitives import hashes, serialization
        from cryptography.hazmat.primitives.asymmetric import rsa
        from cryptography.x509.oid import NameOID

        key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
        subject = issuer = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, "BeatSync Local")])
        san_entries = [
            x509.DNSName("localhost"),
            x509.IPAddress(ipaddress.ip_address("127.0.0.1")),
        ]
        for ip in lan_ips:
            try:
                san_entries.append(x509.IPAddress(ipaddress.ip_address(ip)))
            except ValueError:
                pass
        now = datetime.datetime.now(datetime.timezone.utc)
        cert = (
            x509.CertificateBuilder()
            .subject_name(subject)
            .issuer_name(issuer)
            .public_key(key.public_key())
            .serial_number(x509.random_serial_number())
            .not_valid_before(now - datetime.timedelta(days=1))
            .not_valid_after(now + datetime.timedelta(days=825))
            .add_extension(x509.BasicConstraints(ca=False, path_length=None), critical=True)
            .add_extension(
                x509.KeyUsage(
                    digital_signature=True,
                    content_commitment=False,
                    key_encipherment=True,
                    data_encipherment=False,
                    key_agreement=False,
                    key_cert_sign=False,
                    crl_sign=False,
                    encipher_only=False,
                    decipher_only=False,
                ),
                critical=True,
            )
            .add_extension(x509.ExtendedKeyUsage([x509.oid.ExtendedKeyUsageOID.SERVER_AUTH]), critical=False)
            .add_extension(x509.SubjectAlternativeName(san_entries), critical=False)
            .sign(key, hashes.SHA256())
        )
        key_path.write_bytes(
            key.private_bytes(
                encoding=serialization.Encoding.PEM,
                format=serialization.PrivateFormat.TraditionalOpenSSL,
                encryption_algorithm=serialization.NoEncryption(),
            )
        )
        cert_path.write_bytes(cert.public_bytes(serialization.Encoding.PEM))
        ip_marker.write_text(expected_ips, encoding="utf-8")
        return str(cert_path), str(key_path)
    except Exception:
        san = ",".join(["DNS:localhost", "IP:127.0.0.1"] + [f"IP:{ip}" for ip in lan_ips])
        subprocess.run(
            [
                "openssl", "req", "-x509", "-newkey", "rsa:2048", "-nodes",
                "-keyout", str(key_path), "-out", str(cert_path), "-days", "825",
                "-subj", "/CN=BeatSync Local",
                "-addext", f"subjectAltName={san}",
            ],
            check=True,
        )
        ip_marker.write_text(expected_ips, encoding="utf-8")
        return str(cert_path), str(key_path)


def _print_access_urls(host, port, engine, scheme="http"):
    print("=" * 60, flush=True)
    print(f"BeatSync 서버 시작 ({engine})", flush=True)
    print(f"  - 이 기기(로컬): {scheme}://127.0.0.1:{port}", flush=True)
    if host in ("0.0.0.0", "::"):
        lan_ips = _local_lan_ips()
        if lan_ips:
            for ip in lan_ips:
                print(f"  - 같은 Wi-Fi 다른 기기: {scheme}://{ip}:{port}", flush=True)
        else:
            print(f"  - 같은 Wi-Fi 다른 기기: {scheme}://<서버_IP>:{port}", flush=True)
    if scheme == "https":
        print("  * 다른 기기 첫 접속 시 보안 경고에서 '고급 -> 계속 진행'을 한 번 허용하세요.", flush=True)
    print("=" * 60, flush=True)


def _open_browser_when_ready(port: int, scheme: str = "http"):
    if os.environ.get("BEATSYNC_NO_BROWSER", "").strip() == "1":
        return
    url = f"{scheme}://127.0.0.1:{port}"

    def _wait_and_open():
        if scheme == "https":
            time.sleep(0.8)
            webbrowser.open(url)
            return
        for _ in range(60):
            try:
                with socket.create_connection(("127.0.0.1", port), timeout=0.3):
                    webbrowser.open(url)
                    return
            except OSError:
                time.sleep(0.25)

    threading.Thread(target=_wait_and_open, daemon=True).start()


def _port_in_use(port: int) -> bool:
    for addr in ("127.0.0.1", "localhost"):
        try:
            with socket.create_connection((addr, port), timeout=0.4):
                return True
        except OSError:
            continue
    return False


def _prewarm_startup():
    try:
        detect_pose_capabilities(probe_cameras=False)
        list_dance_items()
    except Exception:
        pass


if __name__ == "__main__":
    _prewarm_startup()
    host = os.environ.get("BEATSYNC_HOST", "0.0.0.0")
    port = int(os.environ.get("BEATSYNC_PORT", "5000"))
    use_https = "--https" in sys.argv[1:] or os.environ.get("BEATSYNC_HTTPS", "").strip().lower() in {"1", "true", "yes", "on"}
    if _port_in_use(port):
        print(f"[오류] 이미 {port}번 포트에서 다른 BeatSync/서버 프로세스가 실행 중입니다.", flush=True)
        print("작업 관리자(Ctrl+Shift+Esc)에서 기존 Python 프로세스를 모두 종료한 뒤 다시 실행하세요.", flush=True)
        raise SystemExit(1)
    if use_https:
        cert_path, key_path = _ensure_local_https_cert()
        hypercorn_serve = None
        HypercornConfig = None
        WsgiToAsgi = None
        try:
            import asyncio
            from asgiref.wsgi import WsgiToAsgi
            from hypercorn.asyncio import serve as hypercorn_serve
            from hypercorn.config import Config as HypercornConfig
        except ImportError:
            hypercorn_serve = None

        if hypercorn_serve is not None and HypercornConfig is not None and WsgiToAsgi is not None:
            cfg = HypercornConfig()
            cfg.bind = [f"{host}:{port}"]
            cfg.certfile = cert_path
            cfg.keyfile = key_path
            cfg.alpn_protocols = ["http/1.1"]
            cfg.accesslog = None
            cfg.errorlog = "-"
            _print_access_urls(host, port, "Hypercorn HTTPS", scheme="https")
            _open_browser_when_ready(port, "https")
            try:
                import logging
                logging.getLogger("asyncio").setLevel(logging.CRITICAL)
                if os.name == "nt" and hasattr(asyncio, "WindowsSelectorEventLoopPolicy"):
                    asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())

                async def _serve_https():
                    loop = asyncio.get_running_loop()
                    loop.set_exception_handler(lambda _loop, ctx: None)
                    await hypercorn_serve(WsgiToAsgi(app), cfg)

                asyncio.run(_serve_https())
            except KeyboardInterrupt:
                pass
            raise SystemExit(0)

        from werkzeug.serving import ThreadedWSGIServer, WSGIRequestHandler

        ssl_ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
        ssl_ctx.minimum_version = ssl.TLSVersion.TLSv1_2
        ssl_ctx.options |= getattr(ssl, "OP_NO_TICKET", 0)
        ssl_ctx.load_cert_chain(certfile=cert_path, keyfile=key_path)

        class _HttpsRequestHandler(WSGIRequestHandler):
            protocol_version = "HTTP/1.0"

            def get_environ(self):
                env = super().get_environ()
                env["wsgi.url_scheme"] = "https"
                return env

        class _NonBlockingHttpsServer(ThreadedWSGIServer):
            request_queue_size = 128
            daemon_threads = True

            def __init__(self, server_address, app_obj, custom_ssl_ctx):
                self._custom_ssl_ctx = custom_ssl_ctx
                super().__init__(server_address[0], server_address[1], app_obj, handler=_HttpsRequestHandler)

            def process_request_thread(self, request, client_address):
                tls_sock = None
                try:
                    request.settimeout(5.0)
                    tls_sock = self._custom_ssl_ctx.wrap_socket(request, server_side=True)
                    tls_sock.settimeout(30.0)
                    self.finish_request(tls_sock, client_address)
                except Exception:
                    pass
                finally:
                    if tls_sock is not None:
                        try:
                            tls_sock.unwrap()
                        except Exception:
                            pass
                        try:
                            tls_sock.close()
                        except Exception:
                            pass
                    else:
                        self.shutdown_request(request)

        server = _NonBlockingHttpsServer((host, port), app, ssl_ctx)
        _print_access_urls(host, port, "Threaded HTTPS", scheme="https")
        _open_browser_when_ready(port, "https")
        server.serve_forever()
        raise SystemExit(0)
    if os.name == "nt" and os.environ.get("BEATSYNC_SERVER", "").lower() != "flask":
        try:
            from waitress import serve
        except ImportError:
            if os.environ.get("BEATSYNC_AUTO_WAITRESS", "1") != "0":
                try:
                    print("Windows 안정 실행을 위해 waitress를 설치하는 중...", flush=True)
                    subprocess.run(
                        [sys.executable, "-m", "pip", "install", "-q", "waitress"],
                        check=True,
                        timeout=45,
                    )
                    from waitress import serve
                except Exception:
                    serve = None
            else:
                serve = None
        if serve is not None:
            _print_access_urls(host, port, "Waitress")
            _open_browser_when_ready(port, "http")
            serve(app, host=host, port=port, threads=16, backlog=128, connection_limit=256)
            raise SystemExit(0)
    if os.name == "nt":
        print("[안내] Windows에서 연결 끊김 방지를 위해 'pip install waitress' 설치를 권장합니다.", flush=True)
        try:
            from werkzeug.serving import ThreadedWSGIServer, WSGIRequestHandler
            ThreadedWSGIServer.request_queue_size = 128
            WSGIRequestHandler.protocol_version = "HTTP/1.0"
        except Exception:
            pass
    _print_access_urls(host, port, "Flask")
    _open_browser_when_ready(port, "http")
    app.run(
        host=host,
        port=port,
        debug=False,
        threaded=True,
    )
