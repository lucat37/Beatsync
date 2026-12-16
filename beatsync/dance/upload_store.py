"""Temporary, leased source videos and their once-extracted raw MoveNet samples."""

import base64
import csv
import math
import os
import shutil
import struct
import tempfile
import threading
import time
import uuid
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from beatsync.library import dance_video_info
from beatsync.dance.pose_comparator import load_csv
from beatsync.dance.pose_extractor import ANIMATION_SAMPLE_FPS, KEYPOINT_NAMES, extract_video


@dataclass(frozen=True)
class Track:
    key: str
    name: str
    video: Path
    csv: Path
    fps: float
    frames: int
    aspect: float = 1.0
    library_name: str | None = None
    model_id: str = "movenet-lightning"


@dataclass
class _Entry:
    track: Track
    directory: tempfile.TemporaryDirectory
    size: int
    last_used: float
    readers: int = 0


def _default_max_upload_bytes():
    env_mb = os.environ.get("BEATSYNC_MAX_UPLOAD_MB", "").strip()
    if env_mb:
        try:
            mb = int(env_mb)
            if mb > 0:
                return mb * 1024**2
        except ValueError:
            pass
    # Raspberry Pi 등 ARM/소형 환경은 /tmp(tmpfs/SD) 부담을 줄이고, 데스크톱은 여유 있게 허용
    if (os.cpu_count() or 4) <= 4:
        return 1024 * 1024**2
    return 2048 * 1024**2


class UploadStore:
    def __init__(self, *, idle_seconds=3600, max_tracks=9, max_bytes=None):
        if max_bytes is None:
            max_bytes = _default_max_upload_bytes()
        if min(idle_seconds, max_tracks, max_bytes) <= 0:
            raise ValueError("캐시 제한은 0보다 커야 합니다.")
        self.idle_seconds = idle_seconds
        self.max_tracks = max_tracks
        self.max_bytes = max_bytes
        self.entries = {}
        self.changed = threading.Condition()
        self.sweeper = None

    def _remove(self, entry):
        del self.entries[entry.track.key]
        entry.directory.cleanup()

    def _expire(self, now):
        for entry in list(self.entries.values()):
            if not entry.readers and now - entry.last_used >= self.idle_seconds:
                self._remove(entry)

    def _sweep(self):
        with self.changed:
            while self.entries:
                now = time.monotonic()
                self._expire(now)
                if not self.entries:
                    break
                deadlines = [e.last_used + self.idle_seconds for e in self.entries.values() if not e.readers]
                timeout = max(0.0, min(deadlines) - now) if deadlines else None
                self.changed.wait(timeout)
            self.sweeper = None

    def _admit(self, entry):
        with self.changed:
            self._expire(time.monotonic())
            held = [e for e in self.entries.values() if e.readers]
            if len(held) >= self.max_tracks or entry.size + sum(e.size for e in held) > self.max_bytes:
                raise ValueError("임시 영상 보관 공간이 부족해요. 사용 중인 분석이 끝난 뒤 다시 시도해 주세요.")
            total_size = sum(e.size for e in self.entries.values()) + entry.size
            idle = [e for e in self.entries.values() if not e.readers]
            for old in idle:
                if len(self.entries) < self.max_tracks and total_size <= self.max_bytes:
                    break
                self._remove(old)
                total_size -= old.size
            self.entries[entry.track.key] = entry
            if self.sweeper is None:
                self.sweeper = threading.Thread(target=self._sweep, name="beatsync-upload-expiry", daemon=True)
                self.sweeper.start()
            self.changed.notify_all()

    def create(self, upload, model):
        """Caller serializes model inference. Nothing is published until extraction succeeds."""
        name = str(upload.filename or "").replace("\\", "/").rsplit("/", 1)[-1] or "video.mp4"
        suffix = Path(name).suffix.lower()
        if not suffix[1:].isascii() or not suffix[1:].isalnum() or len(suffix) > 10:
            suffix = ".mp4"
        directory = tempfile.TemporaryDirectory(prefix="beatsync_track_", ignore_cleanup_errors=True)
        folder = Path(directory.name)
        video = folder / ("source" + suffix)
        from beatsync.dance.pose_config import resolve_effective_pose_model
        from beatsync.library import extract_model_id_from_filename
        model_id = extract_model_id_from_filename(name) or resolve_effective_pose_model()
        raw_csv = folder / f"raw_{model_id}.csv"
        try:
            upload.save(video)
            source_bytes = video.stat().st_size
            if not source_bytes or source_bytes >= self.max_bytes:
                raise ValueError("영상 파일이 비어 있거나 임시 저장 한도를 넘었어요.")
            if suffix == ".csv":
                if source_bytes > 24 * 1024**2:
                    raise ValueError("관절 CSV 한 개는 최대 24MB까지 읽을 수 있어요.")
                info = import_pose_csv(video, raw_csv)
            else:
                info = extract_video(video, raw_csv, sample_fps=ANIMATION_SAMPLE_FPS, estimator=model)
            aspect = info.get("aspect", 1.0)
            if not math.isfinite(aspect) or aspect <= 0:
                aspect = 1.0
            track = Track(uuid.uuid4().hex, name, video, raw_csv, info["source_fps"], info["source_frames"], aspect, model_id=model_id)
            self._admit(_Entry(track, directory, source_bytes + raw_csv.stat().st_size, time.monotonic()))
            return track
        except BaseException:
            directory.cleanup()
            raise

    def create_library_track(self, source):
        """Lease a private CSV snapshot while keeping the server's video in place."""
        directory = tempfile.TemporaryDirectory(prefix="beatsync_track_", ignore_cleanup_errors=True)
        csv_file = Path(directory.name) / f"raw_{source.model_id}.csv"
        try:
            if source.csv:
                shutil.copyfile(source.csv, csv_file)
                info = dance_video_info(source.video)
            else:
                info = extract_video(source.video, csv_file, sample_fps=ANIMATION_SAMPLE_FPS)
                source.save_extraction(csv_file)
            track = Track(uuid.uuid4().hex, source.name, source.video, csv_file, info["source_fps"],
                          info["source_frames"], info["aspect"], library_name=source.name, model_id=source.model_id)
            self._admit(_Entry(track, directory, csv_file.stat().st_size, time.monotonic()))
            return track
        except BaseException:
            directory.cleanup()
            raise

    @contextmanager
    def hold(self, track_id):
        with self.changed:
            self._expire(time.monotonic())
            entry = self.entries[track_id]
            entry.readers += 1
        try:
            yield entry.track
        finally:
            with self.changed:
                entry.readers -= 1
                entry.last_used = time.monotonic()
                # Explicit recency ordering also works when two uses share a clock tick.
                self.entries[track_id] = self.entries.pop(track_id)
                self.changed.notify_all()


STORE = UploadStore()
PACKED_POSE = struct.Struct("<52f")


def import_pose_csv(source, dest):
    # Keep the original file for export. Canonical rows are ordered, relative to the first observation.
    with source.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if not reader.fieldnames or not {"nose_x", "nose_y", "nose_score", "time_sec"}.issubset(reader.fieldnames):
            raise ValueError("17개 관절 좌표가 있는 CSV를 선택해 주세요. 점수 결과 CSV는 설정 화면의 결과 불러오기를 이용하세요.")
        frame_clock = {}
        for row in reader:
            try:
                ts, frame = float(row["time_sec"]), int(row["frame"])
                if math.isfinite(ts):
                    frame_clock.setdefault(ts, frame)
            except (TypeError, ValueError, KeyError):
                continue
    times, xy, confidence = load_csv(source)
    if times[-1] > 3600:
        raise ValueError("관절 CSV의 시간 단위는 초이며 한 파일에서 최대 한 시간을 비교할 수 있어요.")
    # Prefer the frame clock stored by BeatSync. For variable/unknown rate CSVs, keep their actual times.
    fps = 1_000_000.
    frames = np.rint(times * fps).astype(np.int64)
    if len(frame_clock) == len(times):
        recorded = np.array([frame_clock[t] for t in sorted(frame_clock)], dtype=np.int64)
        recorded -= recorded[0]
        rate = recorded[-1] / times[-1]
        if 1 <= rate <= 1000 and np.all(np.diff(recorded) > 0) and np.max(np.abs(recorded / rate - times)) < .001:
            fps = round(rate) if abs(rate - round(rate)) < .0001 else rate
            frames = recorded
    columns = [f"{joint}_{field}" for joint in KEYPOINT_NAMES for field in ("x", "y", "score")]
    with dest.open("w", encoding="utf-8-sig", newline="") as out:
        writer = csv.writer(out)
        writer.writerow(["frame", "time_sec", *columns])
        points = np.dstack((xy, confidence))
        for frame, t, pose in zip(frames, times, points):
            writer.writerow([frame, round(t, 6), *pose.ravel()])
    return {"source_fps": float(fps), "source_frames": int(frames[-1]) + 1, "aspect": 16 / 9}


def cut_track(track, start, duration, dest, animation=False):
    """Select existing samples on the source clock; do not rerun or interpolate MoveNet.

    Snap the origin up to the first source frame at/after start. At high source
    frame rates this frame can lie between 15-Hz observations, so the first saved
    pose can be slightly after zero. An optional duration is exclusive at its end.
    """
    if not math.isfinite(start) or start < 0 or start >= track.frames / track.fps:
        raise ValueError("시작점이 영상 길이를 벗어났어요.")
    if duration is not None and (not math.isfinite(duration) or duration <= 0):
        raise ValueError("구간 길이는 0초보다 큰 수여야 합니다.")
    first = math.ceil(start * track.fps - 1e-9)
    if first >= track.frames - 1:
        raise ValueError("시작점 뒤에 채점할 영상이 너무 짧아요.")

    dest = Path(dest)
    if dest.resolve() in (track.csv.resolve(), track.video.resolve()):
        raise ValueError("원본 이외의 경로를 선택해 주세요.")
    packed = bytearray() if animation else None
    written = 0
    tmp = None
    try:
        with track.csv.open(encoding="utf-8-sig", newline="") as source, tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8-sig", newline="", dir=dest.parent, delete=False,
        ) as output:
            tmp = Path(output.name)
            reader = csv.reader(source)
            writer = csv.writer(output)
            header = next(reader, [])
            if header[:2] != ["frame", "time_sec"] or len(header) != 2 + 3 * len(KEYPOINT_NAMES):
                raise ValueError("원본 관절 CSV를 읽을 수 없어요.")
            writer.writerow(header)
            for row in reader:
                frame = int(row[0])
                if frame < first:
                    continue
                if duration is not None and (frame - first) / track.fps + 1e-9 >= duration:
                    break
                timestamp = max(0., round(float(row[1]) - first / track.fps, 6))
                writer.writerow([frame - first, timestamp, *row[2:]])
                if packed is not None:
                    packed.extend(PACKED_POSE.pack(timestamp, *(float(p) for p in row[2:])))
                written += 1
        if written < 2:
            raise ValueError("구간에 관절 샘플이 두 개 미만이에요. 구간을 조금 늘려 주세요.")
        os.replace(tmp, dest)
    finally:
        if tmp is not None:
            tmp.unlink(missing_ok=True)
    return base64.b64encode(packed).decode("ascii") if packed is not None else None
