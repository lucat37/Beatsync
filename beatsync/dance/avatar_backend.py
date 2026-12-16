"""Live MoveNet joint stream and scoring for a single USB-camera session."""

import bisect
import csv
import json
import logging
import math
import shutil
import tempfile
import threading
import time
import uuid
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
from flask import Blueprint, Response, jsonify, request
from werkzeug.utils import secure_filename

from beatsync.dance.camera_quality import CameraObserver
from beatsync.dance.pose_comparator import TARGET_FPS, compare_csv_files
from beatsync.library import dance_video_info, dance_video_source, safe_item_name, save_dance_reference
from beatsync.dance.pose_comparator import load_csv
from beatsync.dance.pose_extractor import (
    ANIMATION_SAMPLE_FPS,
    KEYPOINT_NAMES,
    create_pose_estimator,
    default_inference_threads,
    get_cached_pose_estimator,
    extract_video,
)
from beatsync.dance.pose_config import load_pose_settings, resolve_effective_pose_model
from beatsync.dance.usb_camera import RECORD_FPS, PracticeError, bgr_frame, open_camera


avatar = Blueprint("avatar", __name__, url_prefix="/api/avatar")
analysis_lock = threading.Lock()
session_lock = threading.Lock()
camera_lock = threading.Lock()
current_session = None

LEASE_SECONDS = 25.0
MAX_SCORE_SAMPLE_DISTANCE = 0.16
CAMERA_REOPEN_DELAY = 0.65
CAMERA_STALL_SECONDS = 1.0
CAMERA_STARTUP_SECONDS = 3.0
TERMINAL = {"complete", "failed", "cancelled"}
REQUIRED_BODY_JOINTS = [0, 5, 6, 9, 10, 11, 12, 15, 16]
logger = logging.getLogger(__name__)


class SessionClosed(Exception):
    pass


def pose_payload(timestamp, points):
    return {"time": round(float(timestamp), 6), "points": np.round(points.astype(np.float64), 5).tolist()}


def visible_full_body(points, observed, aspect=1.0):
    if observed["tracking"] != "body":
        return False
    mask = observed["joint_mask"]
    # A high-confidence, detached wrist can be another object in the frame.
    # Accept wrists supported by the arm; a missing elbow alone is inconclusive.
    coords = points[:, :2] * [aspect, 1.0]
    span = np.linalg.norm(coords[5] - coords[6])
    for shoulder, elbow, wrist in ((5, 7, 9), (6, 8, 10)):
        if not mask[wrist] and (mask[elbow] or np.linalg.norm(coords[wrist] - coords[shoulder]) > 3.7 * span):
            return False
    body = points[REQUIRED_BODY_JOINTS]
    return bool(np.all(body[:, 2] >= 0.3) and np.all((body[:, :2] >= 0.025) & (body[:, :2] <= 0.975)))


def music_observations(samples, segments, end):
    """Keep real capture times within the intervals where music was playing."""
    sample_times = [sample[0] for sample in samples]
    mapped = []
    for segment, (start, stop, media_start) in enumerate(segments):
        begin_index = bisect.bisect_left(sample_times, start)
        end_index = bisect.bisect_right(sample_times, stop, lo=begin_index)
        for timestamp, points, aspect in samples[begin_index:end_index]:
            music_time = media_start + (timestamp - start)
            if 0 <= music_time <= end + 1e-6:
                mapped.append((min(music_time, end), points, aspect, segment))
    mapped.sort(key=lambda item: item[0])
    return mapped


def scoring_poses(mapped, end, segments):
    """Sample real observations on the existing scoring grid."""
    times = [sample[0] for sample in mapped]
    ranges = [(media_start, media_start + (stop - start)) for start, stop, media_start in segments]
    grid = [index / TARGET_FPS for index in range(math.ceil(end * TARGET_FPS))]
    if not grid or end - grid[-1] >= 0.000001:
        grid.append(end)

    missing = np.zeros((len(KEYPOINT_NAMES), 3), dtype=np.float32)
    for music_time in grid:
        left = bisect.bisect_left(times, music_time - MAX_SCORE_SAMPLE_DISTANCE)
        right = bisect.bisect_right(times, music_time + MAX_SCORE_SAMPLE_DISTANCE)
        # A nearby frame can sit just inside a recorded segment while the grid time
        # lies in a camera gap. Leave the grid time unscored in that case.
        points = missing
        for index in sorted(range(left, right), key=lambda i: abs(times[i] - music_time)):
            _, candidate, _, segment = mapped[index]
            begin, stop = ranges[segment]
            if begin - 1e-6 <= music_time <= stop + 1e-6:
                points = candidate
                break
        yield music_time, points


class AvatarSession:
    def __init__(self, mirror, has_reference, cached_reference_csv=None, library_source=None):
        self.id = uuid.uuid4().hex
        self.mirror = mirror
        self.has_reference = has_reference
        self.library_source = library_source
        self.cached_reference_csv = library_source.csv if library_source else cached_reference_csv
        self.temp = tempfile.TemporaryDirectory(prefix="beatsync_avatar_", ignore_cleanup_errors=True)
        self.folder = Path(self.temp.name)
        self.reference_video = library_source.video if library_source else None
        self.pose_model_id = resolve_effective_pose_model()
        self.reference_csv = self.folder / f"reference_keypoints_{self.pose_model_id}.csv"
        self.reference_poses = None
        self.reference_progress = None
        self.reference_duration = None
        self.reference_frame_period = None
        self.reference_last_pose = None
        self.changed = threading.Condition()
        self.stop = threading.Event()
        self.created_at = time.monotonic()
        self.lease_until = self.created_at + LEASE_SECONDS
        self.phase = "opening"
        self.message = "USB 웹캠을 여는 중입니다."
        self.revision = 0
        self.pose = None
        self.pose_frame = None
        self.full_body = False
        self.full_body_count = 0
        self.last_full_body = None
        self.frame_id = 0
        self.frame_epoch = 0
        self.frame = None
        self.last_frame_time = None
        self.reopen = False
        self.samples = []
        self.completion = None
        self.result = None
        self.score_current = 0
        self.score_total = 0
        self.score_stage = ""
        pose_cfg = load_pose_settings()
        self.camera_count = max(1, min(10, int(pose_cfg.get("camera_count", 1) or 1)))
        raw_ids = [str(c).strip() for c in (pose_cfg.get("camera_ids") or []) if str(c).strip()]
        if not raw_ids:
            raw_ids = [str(pose_cfg.get("primary_camera") or "auto").strip() or "auto"]
        self.primary_camera = raw_ids[0]
        seen = {self.primary_camera}
        self.aux_cameras = []
        for cid in raw_ids[1:self.camera_count]:
            if cid and cid not in seen:
                seen.add(cid)
                self.aux_cameras.append(cid)
        self.camera_mode = "multi" if self.aux_cameras else "single"
        self.aux_frames = {}
        self.aux_active = {}
        self.camera_thread = None
        self.aux_camera_threads = []
        self.worker = threading.Thread(target=self.run, daemon=True, name="beatsync-avatar")

    def _publish_locked(self):
        self.revision += 1
        self.changed.notify_all()

    def _phase_locked(self, phase, message):
        if (self.phase, self.message) != (phase, message):
            self.phase, self.message = phase, message
            self._publish_locked()

    def _snapshot_locked(self, include_result=False):
        data = {
            "id": self.id,
            "phase": self.phase,
            "message": self.message,
            "full_body": self.full_body,
            "has_reference": self.has_reference,
            "reference_ready": self.reference_poses is not None,
            "reference_progress": self.reference_progress,
            "reference_duration": self.reference_duration,
            "camera_mode": self.camera_mode,
            "camera_count": 1 + len(self.aux_cameras),
            "active_aux_cameras": sum(1 for v in self.aux_active.values() if v),
        }
        if self.pose is not None:
            data["pose"] = self.pose
            data["pose_age"] = round(max(0.0, time.monotonic() - self.pose["time"]), 6)
        if self.score_total > 0 or self.score_stage:
            data["score_current"] = self.score_current
            data["score_total"] = self.score_total
            data["score_stage"] = self.score_stage
        if include_result and self.result is not None:
            data["result"] = self.result
        return data

    def status(self):
        with self.changed:
            if self.phase not in TERMINAL:
                self.lease_until = time.monotonic() + LEASE_SECONDS
            return self._snapshot_locked(include_result=True)

    def events(self):
        revision = -1
        while True:
            with self.changed:
                self.changed.wait_for(lambda: revision != self.revision, timeout=4.0)
                self.lease_until = time.monotonic() + LEASE_SECONDS
                terminal = self.phase in TERMINAL
                payload = self._snapshot_locked() if revision != self.revision else None
                revision = self.revision
            if payload is None:
                yield ": keepalive\n\n"
            else:
                yield f"data: {json.dumps(payload, separators=(',', ':'))}\n\n"
            if terminal:
                return

    def cancel(self, message="연습을 종료했습니다."):
        with self.changed:
            if self.phase not in TERMINAL:
                self.stop.set()
                self._phase_locked("cancelled", message)

    def _active(self):
        if self.stop.is_set():
            return False
        with self.changed:
            if time.monotonic() <= self.lease_until:
                return True
            self.cancel("연습 화면 연결이 끊겨 카메라를 닫았습니다.")
            return False

    def occupies_camera(self):
        with self.changed:
            if self.phase in TERMINAL:
                return False
            if self.phase == "scoring":
                return True
            return self._active()

    def _recover_locked(self, message):
        if self.stop.is_set():
            return
        if self.phase != "recovering" or self.pose is not None or self.frame is not None:
            self.frame_epoch += 1
            self.frame = None
            self.pose = None
            self.pose_frame = None
            self.full_body = False
            self.full_body_count = 0
            self.last_full_body = None
        self._phase_locked("recovering", message)

    def _capture(self):
        while self._active():
            if camera_lock.acquire(timeout=0.2):
                break
        else:
            return
        try:
            self._read_camera()
        finally:
            camera_lock.release()

    def _read_camera(self):
        native_format = False
        while self._active():
            camera = None
            received_frame = False
            try:
                with self.changed:
                    self.reopen = False
                camera = open_camera(native_format=native_format, device_override=self.primary_camera)
                last_success = time.monotonic()
                while self._active():
                    ok, image = camera.read()
                    captured = time.monotonic()
                    image = bgr_frame(image) if ok else None
                    with self.changed:
                        if self.reopen or self.stop.is_set():
                            break
                        if image is not None:
                            received_frame = True
                            last_success = captured
                            self.frame_id += 1
                            self.last_frame_time = captured
                            self.frame = (self.frame_id, self.frame_epoch, captured, image)
                            self.changed.notify_all()
                            continue
                        timeout = CAMERA_STALL_SECONDS if received_frame else CAMERA_STARTUP_SECONDS
                        if captured - last_success >= timeout:
                            self._recover_locked("카메라 연결을 복구하는 중입니다. USB 웹캠을 확인하세요.")
                            break
                    self.stop.wait(0.06)
            except (PracticeError, OSError, cv2.error) as error:
                with self.changed:
                    detail = str(error) if isinstance(error, PracticeError) else "USB 웹캠에 다시 연결하는 중입니다. 연결 상태를 확인하세요."
                    self._recover_locked(detail)
            except Exception:
                logger.exception("Unexpected USB camera error")
                with self.changed:
                    self._recover_locked("USB 웹캠 오류가 발생했습니다. 다시 연결하는 중입니다.")
            finally:
                if camera is not None:
                    try:
                        camera.release()
                    except (OSError, cv2.error):
                        logger.warning("USB camera release failed after disconnect", exc_info=True)
            if not received_frame:
                # Some UVC devices open successfully in MJPG but never deliver a frame.
                # Retry using the driver's own pixel format, dimensions and frame rate.
                native_format = not native_format
            self.stop.wait(CAMERA_REOPEN_DELAY)

    def _read_aux_camera(self, slot_idx, device_id):
        native_format = False
        while self._active():
            camera = None
            received_frame = False
            try:
                camera = open_camera(native_format=native_format, device_override=device_id)
                last_success = time.monotonic()
                while self._active():
                    ok, image = camera.read()
                    captured = time.monotonic()
                    image = bgr_frame(image) if ok else None
                    with self.changed:
                        if self.stop.is_set():
                            break
                        if image is not None:
                            received_frame = True
                            last_success = captured
                            self.aux_frames[slot_idx] = (captured, image)
                            self.aux_active[slot_idx] = True
                            continue
                        if captured - last_success >= CAMERA_STARTUP_SECONDS:
                            self.aux_active[slot_idx] = False
                            break
                    self.stop.wait(0.06)
            except Exception:
                with self.changed:
                    self.aux_active[slot_idx] = False
            finally:
                if camera is not None:
                    try:
                        camera.release()
                    except Exception:
                        pass
            if not received_frame:
                native_format = not native_format
            self.stop.wait(CAMERA_REOPEN_DELAY * 2)

    def _update_readiness(self, captured, points, observed, aspect):
        confirmed = visible_full_body(points, observed, aspect)
        if confirmed:
            contiguous = self.last_full_body is not None and captured - self.last_full_body <= 0.35
            self.full_body_count = min(2, self.full_body_count + 1) if contiguous else 1
            self.last_full_body = captured
        else:
            # One borderline confidence frame should not restart a three-second count.
            # A lost person, a clipped limb or a sustained loss still cancels it.
            coords = points[REQUIRED_BODY_JOINTS, :2]
            inside = np.all((coords >= 0.025) & (coords <= 0.975))
            if (not self.full_body or observed["tracking"] != "body" or not inside
                    or self.last_full_body is None or captured - self.last_full_body > 0.18):
                self.full_body_count = 0
        self.full_body = self.full_body_count >= 2

    def _infer(self, model):
        frame_id = -1
        next_pose = 0.0
        track = model.tracker()
        aux_tracks = {idx: model.tracker() for idx in range(len(self.aux_cameras))}
        track_epoch = None
        observer = CameraObserver()
        while self._active():
            with self.changed:
                now = time.monotonic()
                if self.phase == "ready" and self.last_frame_time is not None:
                    if now - self.last_frame_time >= CAMERA_STALL_SECONDS:
                        self.reopen = True
                        self._recover_locked("카메라 입력이 지연되고 있습니다. 다시 연결하는 중입니다.")
                if self.frame is None or self.frame[0] == frame_id:
                    self.changed.wait(timeout=0.1)
                    continue
                if now < next_pose:
                    self.changed.wait(timeout=next_pose - now)
                    continue
                source_frame = self.frame
                aux_snapshot = dict(self.aux_frames) if aux_tracks else {}
                frame_id, epoch, captured, image = source_frame
                next_pose = now + 1.0 / RECORD_FPS
            if epoch != track_epoch:
                track.reset()
                for at in aux_tracks.values():
                    at.reset()
                observer.reset()
                track_epoch = epoch
            points = track.predict(image)
            if aux_tracks and aux_snapshot:
                best_aux_conf = np.zeros(len(points), dtype=np.float32)
                for slot_idx, aux_track in aux_tracks.items():
                    slot_frame = aux_snapshot.get(slot_idx)
                    if slot_frame is None:
                        continue
                    aux_captured, aux_image = slot_frame
                    if abs(captured - aux_captured) > 0.35:
                        continue
                    aux_points = aux_track.predict(aux_image)
                    n_kpts = min(len(points), len(aux_points))
                    for j in range(n_kpts):
                        c = float(aux_points[j, 2])
                        if c > best_aux_conf[j]:
                            best_aux_conf[j] = c
                for j in range(len(points)):
                    if points[j, 2] < 0.35 and best_aux_conf[j] >= 0.45 and (points[j, 0] > 0 or points[j, 1] > 0):
                        points[j, 2] = max(points[j, 2], min(0.75, float(best_aux_conf[j]) * 0.85))
            observed = observer.inspect(image, points, captured)
            if observed["tracking"] in {"searching", "face"}:
                track.reset()
            height, width = image.shape[:2]
            aspect = round(width / height, 6)
            with self.changed:
                if epoch != self.frame_epoch or time.monotonic() - captured >= CAMERA_STALL_SECONDS:
                    continue
                # finish() may arrive during the final inference. Its capture timestamp
                # still belongs to the music segment even though publication has stopped.
                if self.has_reference and (not self.stop.is_set() or self.phase == "scoring"):
                    self.samples.append((captured, points, aspect))
                if self.stop.is_set():
                    return
                self.pose = {**pose_payload(captured, points), "aspect": aspect, **observed}
                self.pose_frame = source_frame
                self._update_readiness(captured, points, observed, aspect)
                self.phase = "ready"
                self.message = "전신이 화면에 잡혔습니다." if self.full_body else "전신이 보이도록 한 걸음 물러서 주세요."
                self._publish_locked()

    def preview(self):
        """Only encode when requested. Overlay points belong to the returned image."""
        with self.changed:
            now = time.monotonic()
            if self.frame is None or self.stop.is_set() or now - self.frame[2] >= CAMERA_STALL_SECONDS:
                return None
            frame = self.frame
            pose = None
            if self.pose_frame is not None and now - self.pose_frame[2] <= 0.4:
                frame = self.pose_frame
                pose = self.pose
        _, epoch, _, image = frame
        height, width = image.shape[:2]
        scale = min(1, 960 / max(width, height))
        if scale < 1:
            image = cv2.resize(image, (max(1, round(width * scale)), max(1, round(height * scale))),
                               interpolation=cv2.INTER_AREA)
        success, jpeg = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 70])
        with self.changed:
            if not success or self.stop.is_set() or epoch != self.frame_epoch:
                return None
        return jpeg.tobytes(), pose

    def _prepare_reference(self):
        if self.cached_reference_csv and self.cached_reference_csv.is_file():
            shutil.copyfile(self.cached_reference_csv, self.reference_csv)
            times, xy, confidence = load_csv(self.reference_csv)
            points_all = np.dstack((xy, confidence))
            poses = [pose_payload(float(t), pts) for t, pts in zip(times, points_all)]
            info = dance_video_info(self.reference_video) if self.reference_video else None
            with self.changed:
                if not self._active():
                    raise SessionClosed
                self.reference_frame_period = 1 / info["source_fps"] if info else 1 / ANIMATION_SAMPLE_FPS
                self.reference_duration = info["source_frames"] / info["source_fps"] if info else float(times[-1])
                self.reference_last_pose = poses[-1]["time"] if poses else 0.0
                self.reference_poses = poses
                self.reference_progress = 100
                self._publish_locked()
            return

        poses = []

        def progress(decoded, total):
            if not self._active():
                raise SessionClosed
            if total:
                percent = min(99, 100 * decoded // total)
                with self.changed:
                    if percent != self.reference_progress:
                        self.reference_progress = percent
                        self._publish_locked()

        while self._active():
            if analysis_lock.acquire(timeout=0.3):
                break
        else:
            raise SessionClosed
        try:
            bg_threads = default_inference_threads("background")
            track = create_pose_estimator(threads=bg_threads, static_image_mode=False, model_id=self.pose_model_id).tracker()

            def predict(image):
                if not self._active():
                    raise SessionClosed
                return track.predict(image)

            extracted = extract_video(
                self.reference_video, self.reference_csv,
                sample_fps=ANIMATION_SAMPLE_FPS, threads=bg_threads, estimator=SimpleNamespace(predict=predict),
                on_pose=lambda timestamp, points: poses.append(pose_payload(timestamp, points)),
                on_progress=progress,
            )
        finally:
            analysis_lock.release()
        if self.library_source:
            if self._active():
                self.library_source.save_extraction(self.reference_csv)
        else:
            if self._active() and getattr(self, "upload_original_name", None):
                try:
                    save_dance_reference(
                        safe_item_name(self.upload_original_name, fallback="dance"),
                        source_video=self.reference_video,
                        source_csv=self.reference_csv,
                        model_id=self.pose_model_id,
                        meta={
                            "fps": extracted["source_fps"],
                            "duration": round(extracted["source_frames"] / extracted["source_fps"], 3),
                            "aspect": round(float(extracted.get("aspect", 1.0)), 6),
                        },
                    )
                except Exception:
                    pass
            self.reference_video.unlink(missing_ok=True)
        with self.changed:
            if not self._active():
                raise SessionClosed
            self.reference_frame_period = 1 / extracted["source_fps"]
            self.reference_duration = extracted["source_frames"] / extracted["source_fps"]
            self.reference_last_pose = poses[-1]["time"]
            self.reference_poses = poses
            self.reference_progress = 100
            self._publish_locked()

    def _reference_worker(self):
        try:
            self._prepare_reference()
        except SessionClosed:
            pass
        except Exception as error:
            self._fail(error)

    def _fail(self, error):
        logger.exception("Avatar session failed")
        with self.changed:
            if self.phase not in TERMINAL:
                self.stop.set()
                message = str(error) if isinstance(error, (ValueError, RuntimeError, FileNotFoundError)) else "아바타 처리 중 오류가 발생했습니다. 서버 터미널을 확인하세요."
                self._phase_locked("failed", message)

    def finish(self, segments, reference_end):
        with self.changed:
            if self.phase in {"scoring", "complete"}:
                return
            if self.phase not in {"ready", "recovering"} or not self.has_reference or self.reference_duration is None:
                raise ValueError("채점할 수 있는 아바타 연습이 없습니다.")
            if reference_end > self.reference_duration + self.reference_frame_period + 2.0:
                raise ValueError("요청한 종료 시각이 기준 영상의 길이를 벗어났습니다.")
            clamped_end = min(reference_end, self.reference_duration, self.reference_last_pose)
            self.completion = (segments, clamped_end)
            self.stop.set()
            self.frame = None
            self.pose = None
            self.pose_frame = None
            self.full_body = False
            self._phase_locked("scoring", "기록된 관절을 동작과 비교하고 있습니다.")

    def _score(self, segments, end):
        user_csv = self.folder / f"player_keypoints_{self.pose_model_id}.csv"
        header = ["frame", "time_sec"]
        for name in KEYPOINT_NAMES:
            header.extend([name + "_x", name + "_y", name + "_score"])
        observations = music_observations(self.samples, segments, end)
        grid_rows = list(scoring_poses(observations, end, segments))
        total_steps = max(1, len(grid_rows))
        with self.changed:
            self.score_current = 0
            self.score_total = total_steps
            self.score_stage = "1. 촬영 구간별 관절 샘플 정렬 및 CSV 생성"
            self._publish_locked()

        with user_csv.open("w", encoding="utf-8-sig", newline="") as file:
            writer = csv.writer(file)
            writer.writerow(header)
            for index, (timestamp, points) in enumerate(grid_rows):
                writer.writerow([index, round(timestamp, 6), *(round(float(value), 6) for value in points.flat)])
                if index % 10 == 0 or index + 1 == total_steps:
                    with self.changed:
                        self.score_current = index + 1
                        self.score_stage = "2. 기준 안무와 같은 시각 관절 비교 중"
                        self._publish_locked()

        with analysis_lock:
            if self.phase != "scoring":
                return
            with self.changed:
                self.score_stage = "3. 구간별 유사도 타임라인 집계 중"
                self._publish_locked()
            result = compare_csv_files(self.reference_csv, user_csv, self.folder, self.mirror, overlap_end=end)
        data = {
            "csv": Path(result["timeline_csv"]).read_text(encoding="utf-8-sig"),
            "score": result["score"],
            "comparison_start": result["comparison_start"],
            "comparison_end": result["comparison_end"],
            "scored_ratio": result["scored_ratio"],
            "user_poses": [
                {**pose_payload(timestamp, points), "segment": segment, "aspect": aspect}
                for timestamp, points, aspect, segment in observations
            ],
        }
        with self.changed:
            if self.phase == "scoring":
                self.result = data
                self._phase_locked("complete", "아바타 연습 채점을 마쳤습니다.")

    def run(self):
        reference_thread = None
        try:
            if not self._active():
                return
            cv2.setNumThreads(1)
            self.camera_thread = threading.Thread(target=self._capture, daemon=True, name="beatsync-camera")
            self.camera_thread.start()
            for slot_idx, dev_id in enumerate(self.aux_cameras):
                t = threading.Thread(
                    target=self._read_aux_camera,
                    args=(slot_idx, dev_id),
                    daemon=True,
                    name=f"beatsync-camera-{slot_idx + 2}",
                )
                self.aux_camera_threads.append(t)
                t.start()
            if self.has_reference:
                reference_thread = threading.Thread(target=self._reference_worker, daemon=True, name="beatsync-reference")
                reference_thread.start()
            if self._active():
                self._infer(get_cached_pose_estimator(threads=default_inference_threads("live"), role="live", model_id=self.pose_model_id))
            if self.completion is not None:
                self._score(*self.completion)
        except Exception as error:
            self._fail(error)
        finally:
            self.stop.set()
            with self.changed:
                self.frame = None
                self.pose = None
                self.pose_frame = None
                self.samples.clear()
                self.changed.notify_all()
            if reference_thread is not None and reference_thread.is_alive():
                reference_thread.join()
            self.temp.cleanup()


def _get_session(session_id):
    with session_lock:
        if current_session is not None and current_session.id == session_id:
            return current_session
    return None


def _missing():
    return jsonify(error="이 아바타 연습을 찾을 수 없습니다. 새 연습을 시작해 주세요."), 404


@avatar.post("/prepare")
def prepare():
    global current_session
    upload = request.files.get("reference")
    library_name = request.form.get("library_name", "").strip()
    mirror = request.form.get("mirror", "false").lower() == "true"
    source = None
    if library_name and not (upload and upload.filename):
        try:
            source = dance_video_source(library_name)
        except (OSError, ValueError) as error:
            return jsonify(error=str(error)), 404
    has_reference = bool((upload and upload.filename) or source)
    with session_lock:
        if current_session is not None and current_session.occupies_camera():
            if has_reference and request.form.get("guide_if_busy") == "true":
                return jsonify(camera_busy=True)
            return jsonify(error="카메라가 사용 중입니다. 다른 연습을 닫고 잠시 후 다시 시도하세요."), 409
        session = AvatarSession(mirror, has_reference, library_source=source)
        current_session = session
    try:
        if upload and upload.filename:
            safe_name = secure_filename(upload.filename) or "reference.mp4"
            session.upload_original_name = upload.filename
            session.reference_video = session.folder / f"uploaded_{safe_name}"
            upload.save(session.reference_video)
        initial_status = session.status()
        session.worker.start()
    except OSError:
        logger.exception("Unable to save avatar reference")
        session.cancel()
        session.temp.cleanup()
        return jsonify(error="기준 영상을 저장할 수 없습니다. 저장 공간을 확인해 주세요."), 422
    return jsonify(initial_status), 201


@avatar.get("/<session_id>")
def status(session_id):
    session = _get_session(session_id)
    if session is None:
        return _missing()
    response = jsonify(session.status())
    response.headers["Cache-Control"] = "no-store"
    return response


@avatar.get("/<session_id>/events")
def events(session_id):
    session = _get_session(session_id)
    if session is None:
        return _missing()
    return Response(session.events(), mimetype="text/event-stream", headers={
        "Cache-Control": "no-store", "X-Accel-Buffering": "no",
    })


@avatar.get("/<session_id>/reference")
def reference(session_id):
    session = _get_session(session_id)
    if session is None:
        return _missing()
    if session.reference_poses is None:
        return jsonify(error="기준 안무의 준비가 끝난 뒤 다시 시도해 주세요."), 409
    response = jsonify(poses=session.reference_poses, duration=session.reference_duration)
    response.headers["Cache-Control"] = "no-store"
    return response


@avatar.get("/<session_id>/preview.jpg")
def preview(session_id):
    session = _get_session(session_id)
    if session is None:
        return _missing()
    snapshot = session.preview()
    headers = {"Cache-Control": "no-store"}
    if snapshot is None:
        return Response(status=204, headers=headers)
    jpeg, pose = snapshot
    pose = pose or {}
    headers["X-BeatSync-Tracking"] = pose.get("tracking", "searching")
    headers["X-BeatSync-Points"] = json.dumps(pose.get("points", []), separators=(",", ":"))
    headers["X-BeatSync-Joint-Mask"] = json.dumps(pose.get("joint_mask", []), separators=(",", ":"))
    headers["X-BeatSync-Face"] = json.dumps(pose.get("face"), separators=(",", ":"))
    return Response(jpeg, mimetype="image/jpeg", headers=headers)


@avatar.post("/<session_id>/clock")
def clock(session_id):
    received = time.monotonic()
    session = _get_session(session_id)
    if session is None:
        return _missing()
    return jsonify(received=received, sent=time.monotonic())


@avatar.post("/<session_id>/finish")
def finish(session_id):
    session = _get_session(session_id)
    if session is None:
        return _missing()
    data = request.get_json(silent=True)
    try:
        limit = time.monotonic() + 2.0
        reference_end = float(data["reference_end"])
        if not math.isfinite(reference_end) or reference_end < 0.005:
            raise ValueError
        raw_segments = data["segments"]
        if not isinstance(raw_segments, list) or not raw_segments:
            raise ValueError
        segments = []
        last_end = session.created_at - 2
        for segment in raw_segments:
            start, end, media_start = (float(segment[key]) for key in ("start", "end", "mediaStart"))
            if not all(map(math.isfinite, (start, end, media_start))):
                raise ValueError
            if not ((last_end - 0.005) <= start < end <= limit and 0 <= media_start <= reference_end):
                raise ValueError
            segments.append((start, end, media_start))
            last_end = end
    except (KeyError, TypeError, ValueError, OverflowError):
        return jsonify(error="채점에 필요한 재생 시각을 확인하지 못했습니다. 잠시 연습한 뒤 다시 시도해 주세요."), 400
    try:
        session.finish(segments, reference_end)
    except ValueError as error:
        return jsonify(error=str(error)), 409
    return jsonify(status="accepted"), 202


@avatar.post("/<session_id>/cancel")
def cancel(session_id):
    session = _get_session(session_id)
    if session is None:
        return _missing()
    session.cancel()
    return "", 204
