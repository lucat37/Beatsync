"""Manage persistent dance and karaoke assets under library/."""

import hashlib
import json
import logging
import math
import os
import re
import shutil
import tempfile
import threading
from dataclasses import dataclass
from pathlib import Path

from beatsync.paths import BASE_DIR
LIBRARY_DIR = BASE_DIR / "library"
DANCE_LIB_DIR = LIBRARY_DIR / "dance"
KARAOKE_LIB_DIR = LIBRARY_DIR / "karaoke"

DANCE_LIB_DIR.mkdir(parents=True, exist_ok=True)
KARAOKE_LIB_DIR.mkdir(parents=True, exist_ok=True)
DANCE_CATALOG_CACHE_PATH = DANCE_LIB_DIR / ".catalog_cache.json"
_DANCE_CACHE_LOCK = threading.Lock()
_DANCE_CATALOG_MEM: dict[str, dict] | None = None


def invalidate_dance_catalog_cache() -> None:
    global _DANCE_CATALOG_MEM
    with _DANCE_CACHE_LOCK:
        _DANCE_CATALOG_MEM = None
        try:
            DANCE_CATALOG_CACHE_PATH.unlink(missing_ok=True)
        except OSError:
            pass

VIDEO_EXTS = {".mp4", ".mov", ".avi", ".mkv", ".webm", ".m4v"}
AUDIO_EXTS = {".mp3", ".wav", ".flac", ".m4a", ".ogg"}


def safe_item_name(raw_name: str, fallback: str = "untitled", *, strip_ext: bool = True) -> str:
    """한글/영문/숫자/공백/하이픈을 유지하면서 경로 이탈 문자(../ 등)를 제거합니다."""
    raw = str(raw_name or "").strip()
    cleaned = Path(raw).stem.strip() if strip_ext else Path(raw).name.strip()
    cleaned = re.sub(r'[\\/:*?"<>|]+', "_", cleaned)
    cleaned = cleaned.strip(". ")
    return cleaned or fallback


def resolve_item_dir(category: str, item_name: str) -> Path:
    """category('dance' 또는 'karaoke') 내의 안전한 하위 폴더 경로를 반환합니다."""
    root = DANCE_LIB_DIR if category == "dance" else KARAOKE_LIB_DIR
    safe_name = safe_item_name(item_name)
    target = (root / safe_name).resolve()
    if root.resolve() not in target.parents:
        raise ValueError("잘못된 라이브러리 경로입니다.")
    return target


# ==============================================================================
# 1. Dance 라이브러리 읽기 / 쓰기
# ==============================================================================
def _active_model_id(model_id: str | None = None) -> str:
    if model_id and model_id.strip():
        return model_id.strip()
    try:
        from beatsync.dance.pose_config import resolve_effective_pose_model
        return resolve_effective_pose_model()
    except Exception:
        return "movenet-lightning"


def extract_model_id_from_filename(filename: str | None) -> str | None:
    if not filename:
        return None
    lower = filename.lower()
    for mid in (
        "rtmw-133",
        "rtmpose-x",
        "yolo11l-mp-hybrid",
        "yolo11l-pose",
        "yolo11s-pose",
        "mediapipe-heavy",
        "mediapipe-full",
        "movenet-thunder",
        "movenet-lightning",
    ):
        if mid in lower:
            return mid
    return None


def dance_item_files(item_name: str, model_id: str | None = None) -> tuple[Path | None, Path | None]:
    """Read an exact library folder ID and choose the same assets for every consumer."""
    if not item_name or item_name in {".", ".."} or any(c in item_name for c in "/\\:\x00"):
        raise ValueError("잘못된 안무 이름입니다.")
    folder = (DANCE_LIB_DIR / item_name).resolve()
    if folder.parent != DANCE_LIB_DIR.resolve() or not folder.is_dir():
        raise FileNotFoundError("저장된 안무 폴더를 찾을 수 없어요.")
    videos = sorted(
        (p for p in folder.iterdir() if p.suffix.lower() in VIDEO_EXTS and
         p.resolve().parent == folder and p.is_file()),
        key=lambda p: (p.name.lower() != "reference.mp4", p.stem.lower() != "reference", p.name),
    )
    mid = _active_model_id(model_id)
    csv_file = folder / f"reference_keypoints_{mid}.csv"
    csv_file = csv_file if csv_file.resolve().parent == folder and csv_file.is_file() else None
    return next(iter(videos), None), csv_file


def _fingerprint(path: Path) -> str:
    stat = path.stat()
    identity = (path.name, stat.st_size, stat.st_mtime_ns)
    return hashlib.sha256(repr(identity).encode()).hexdigest()[:32]


@dataclass(frozen=True)
class DanceSource:
    name: str
    video: Path
    csv: Path | None
    generation: str
    model_id: str = "movenet-lightning"

    @property
    def auto_csv(self):
        return self.video.parent / f".beatsync-{self.generation}-{self.model_id}.csv"

    def save_extraction(self, csv_path: Path):
        """Publish complete samples only under the captured source generation and pose model."""
        tmp = None
        try:
            if _fingerprint(self.video) != self.generation or self.auto_csv.exists():
                return
            with tempfile.NamedTemporaryFile(dir=self.video.parent, delete=False) as out:
                tmp = Path(out.name)
                with csv_path.open("rb") as src:
                    shutil.copyfileobj(src, out)
            if _fingerprint(self.video) == self.generation:
                os.replace(tmp, self.auto_csv)
                ref_csv = self.video.parent / f"reference_keypoints_{self.model_id}.csv"
                if not ref_csv.exists() or ref_csv.stat().st_size == 0:
                    shutil.copyfile(self.auto_csv, ref_csv)
        except OSError:
            logging.getLogger(__name__).warning("Could not persist dance pose cache", exc_info=True)
        finally:
            if tmp is not None:
                tmp.unlink(missing_ok=True)


def _source_for_files(item_name: str, video: Path, csv_file: Path | None, model_id: str | None = None) -> DanceSource:
    mid = _active_model_id(model_id)
    source = DanceSource(item_name, video, csv_file, _fingerprint(video), mid)
    if csv_file and csv_file.is_file() and csv_file.stat().st_size > 0:
        return source
    if source.auto_csv.is_file() and source.auto_csv.resolve().parent == video.parent and source.auto_csv.stat().st_size > 0:
        return DanceSource(item_name, video, source.auto_csv, source.generation, mid)
    return DanceSource(item_name, video, None, source.generation, mid)


def dance_video_source(item_name: str, model_id: str | None = None) -> DanceSource:
    mid = _active_model_id(model_id)
    video, csv_file = dance_item_files(item_name, model_id=mid)
    if video is None:
        raise FileNotFoundError("이 곡의 기준 영상이 아직 서버에 없어요.")
    return _source_for_files(item_name, video, csv_file, model_id=mid)


def dance_video_info(video: Path) -> dict:
    """Read the original video clock without performing pose inference."""
    import cv2

    cap = cv2.VideoCapture(str(video))
    try:
        fps = cap.get(cv2.CAP_PROP_FPS)
        frames = cap.get(cv2.CAP_PROP_FRAME_COUNT)
        if not math.isfinite(fps) or fps <= 0 or not math.isfinite(frames) or frames < 2:
            raise ValueError("기준 영상의 재생 시간을 읽을 수 없어요. 파일 형식을 확인해 주세요.")
        w, h = cap.get(cv2.CAP_PROP_FRAME_WIDTH), cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
        return {"source_fps": fps, "source_frames": int(frames), "aspect": w / h if w > 0 and h > 0 else 1.0}
    finally:
        cap.release()


def _load_dance_cache_map() -> dict[str, dict]:
    global _DANCE_CATALOG_MEM
    if _DANCE_CATALOG_MEM is not None:
        return dict(_DANCE_CATALOG_MEM)
    if DANCE_CATALOG_CACHE_PATH.is_file():
        try:
            raw = json.loads(DANCE_CATALOG_CACHE_PATH.read_text(encoding="utf-8"))
            if isinstance(raw, dict) and isinstance(raw.get("folders"), dict):
                _DANCE_CATALOG_MEM = raw["folders"]
                return dict(_DANCE_CATALOG_MEM)
        except (OSError, ValueError):
            pass
    _DANCE_CATALOG_MEM = {}
    return {}


def _save_dance_cache_map(folders_map: dict[str, dict]) -> None:
    global _DANCE_CATALOG_MEM
    _DANCE_CATALOG_MEM = folders_map
    tmp = None
    try:
        DANCE_LIB_DIR.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile("w", dir=DANCE_LIB_DIR, delete=False, encoding="utf-8") as out:
            tmp = Path(out.name)
            json.dump({"folders": folders_map}, out, ensure_ascii=False, indent=2)
        os.replace(tmp, DANCE_CATALOG_CACHE_PATH)
    except OSError:
        if tmp is not None:
            tmp.unlink(missing_ok=True)


def list_dance_items(*, force_refresh: bool = False) -> list[dict]:
    """library/dance/ 아래 저장된 기준 안무 영상 및 전처리 CSV 목록을 캐시를 활용해 빠르게 반환합니다."""
    items = []
    if not DANCE_LIB_DIR.exists():
        return items

    mid = _active_model_id()
    with _DANCE_CACHE_LOCK:
        cache_map = {} if force_refresh else _load_dance_cache_map()
        new_cache_map: dict[str, dict] = {}
        dirty = force_refresh

        for folder in sorted(DANCE_LIB_DIR.iterdir()):
            if not folder.is_dir():
                continue
            try:
                video_file, csv_file = dance_item_files(folder.name, model_id=mid)
                if video_file:
                    csv_file = _source_for_files(folder.name, video_file, csv_file, model_id=mid).csv
            except (OSError, ValueError):
                continue
            if not (video_file or csv_file):
                continue

            meta_file = folder / "meta.json"
            try:
                v_stat = video_file.stat() if video_file else None
                c_stat = csv_file.stat() if csv_file else None
                m_stat = meta_file.stat() if meta_file.is_file() else None
            except OSError:
                continue

            sig = [
                mid,
                video_file.name if video_file else None,
                v_stat.st_size if v_stat else None,
                v_stat.st_mtime_ns if v_stat else None,
                csv_file.name if csv_file else None,
                c_stat.st_mtime_ns if c_stat else None,
                m_stat.st_mtime_ns if m_stat else None,
            ]
            cached = cache_map.get(folder.name)
            if isinstance(cached, dict) and cached.get("sig") == sig and isinstance(cached.get("item"), dict):
                item = dict(cached["item"])
                items.append(item)
                new_cache_map[folder.name] = cached
                continue

            dirty = True
            meta = {}
            if meta_file.is_file() and meta_file.resolve().parent == folder.resolve():
                try:
                    data = json.loads(meta_file.read_text(encoding="utf-8-sig"))
                    if isinstance(data, dict):
                        meta.update(data)
                except (OSError, ValueError):
                    pass
            artist, separator, title = folder.name.partition(" - ")
            title = title.strip() if separator and title.strip() else folder.name
            artist = artist.strip() if separator else ""
            duration = meta.get("duration")
            fps = meta.get("fps")
            if duration is None and video_file:
                try:
                    vinfo = dance_video_info(video_file)
                    duration = round(vinfo["source_frames"] / vinfo["source_fps"], 3)
                    fps = fps or vinfo["source_fps"]
                except Exception:
                    pass
            item = {
                "name": folder.name,
                "title": (meta["title"].strip() if isinstance(meta.get("title"), str) else "") or title,
                "artist": (meta["artist"].strip() if isinstance(meta.get("artist"), str) else "") or artist or "가수 미상",
                "has_video": video_file is not None,
                "video_filename": video_file.name if video_file else None,
                "has_csv": csv_file is not None,
                "pose_model": mid,
                "csv_filename": csv_file.name if csv_file else None,
                "duration": duration,
                "fps": fps,
            }
            items.append(item)
            new_cache_map[folder.name] = {"sig": sig, "item": item}

        if len(new_cache_map) != len(cache_map):
            dirty = True
        if dirty:
            _save_dance_cache_map(new_cache_map)
    return items


def save_dance_reference(item_name: str, source_video: Path | None = None,
                         source_csv: Path | None = None, meta: dict | None = None,
                         model_id: str | None = None) -> Path:
    """기준 춤 영상과 추출된 keypoints CSV를 library/dance/<item_name>/에 저장합니다."""
    item_dir = resolve_item_dir("dance", item_name)
    item_dir.mkdir(parents=True, exist_ok=True)

    if source_video and Path(source_video).is_file():
        ext = Path(source_video).suffix.lower() or ".mp4"
        dest_video = item_dir / f"reference{ext}"
        if Path(source_video).resolve() != dest_video.resolve():
            shutil.copy2(source_video, dest_video)

    mid = _active_model_id(model_id)
    if source_csv and Path(source_csv).is_file():
        dest_csv = item_dir / f"reference_keypoints_{mid}.csv"
        if Path(source_csv).resolve() != dest_csv.resolve():
            shutil.copy2(source_csv, dest_csv)
        try:
            os.utime(dest_csv, None)
        except OSError:
            pass

    if meta:
        meta_path = item_dir / "meta.json"
        existing = {}
        if meta_path.is_file():
            try:
                existing = json.loads(meta_path.read_text(encoding="utf-8"))
            except Exception:
                pass
        existing.update(meta)
        existing["pose_model"] = mid
        meta_path.write_text(json.dumps(existing, ensure_ascii=False, indent=2), encoding="utf-8")

    invalidate_dance_catalog_cache()
    return item_dir


# ==============================================================================
# 2. Karaoke 라이브러리 읽기 / 쓰기
# ==============================================================================
def _find_stem_file(folder: Path, stem_name: str) -> Path | None:
    for ext in (".ogg", ".flac", ".wav"):
        cand = folder / f"{stem_name}{ext}"
        if cand.is_file():
            return cand
    return None

def list_karaoke_items() -> list[dict]:
    """library/karaoke/ 아래 전처리 완료된 노래 목록을 반환합니다."""
    songs = []
    if not KARAOKE_LIB_DIR.exists():
        return songs

    for folder in sorted(KARAOKE_LIB_DIR.iterdir()):
        if not folder.is_dir():
            continue
        inst_path = _find_stem_file(folder, "no_vocals")
        lyrics_path = folder / "lyrics.json"
        if inst_path and lyrics_path.is_file():
            try:
                lyrics = json.loads(lyrics_path.read_text(encoding="utf-8"))
                orig_file = next(
                    (f for f in folder.iterdir() if f.is_file() and f.stem == "original" and f.suffix.lower() in AUDIO_EXTS),
                    None,
                )
                duration = None
                try:
                    import mutagen
                    m = mutagen.File(str(inst_path))
                    if m and getattr(m, "info", None) and getattr(m.info, "length", 0) > 0:
                        duration = round(float(m.info.length), 3)
                except Exception:
                    pass
                if duration is None and lyrics:
                    try:
                        last_end = max(float(line.get("end", 0)) for line in lyrics)
                        if last_end > 0:
                            duration = round(last_end, 3)
                    except Exception:
                        pass
                songs.append({
                    "name": folder.name,
                    "line_count": len(lyrics),
                    "has_vocals": _find_stem_file(folder, "vocals") is not None,
                    "has_original": orig_file is not None,
                    "has_cover": (folder / "cover.jpg").is_file() or (folder / "cover.png").is_file(),
                    "duration": duration,
                    "added_at": folder.stat().st_mtime,
                })
            except Exception:
                continue
    return songs
