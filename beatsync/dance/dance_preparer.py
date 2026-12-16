"""library/dance/<안무명>/ 폴더에 기준 안무 영상과 관절 CSV(reference_keypoints.csv)를 전처리해 저장합니다."""

from __future__ import annotations

import argparse
import sys
import tempfile
from pathlib import Path

from beatsync.library import DANCE_LIB_DIR, VIDEO_EXTS, safe_item_name, save_dance_reference
from beatsync.dance.pose_extractor import ANIMATION_SAMPLE_FPS, default_inference_threads, extract_video


def prepare_dance(video_path: Path, custom_name: str = "", progress_cb=None) -> Path:
    """단일 안무 영상을 MoveNet으로 전처리해 library/dance/<안무명>/에 저장합니다."""
    video_path = Path(video_path).expanduser().resolve()
    if not video_path.is_file():
        raise FileNotFoundError(f"영상 파일을 찾을 수 없습니다: {video_path}")

    dance_slug = safe_item_name(custom_name, fallback="dance", strip_ext=False) if custom_name else safe_item_name(video_path.name, fallback="dance")
    print(f"\n▶ 안무 전처리: {dance_slug}", flush=True)

    if progress_cb:
        progress_cb(percent=0, stage="관절 추출 준비 중")

    def on_progress(decoded: int, total: int) -> None:
        if progress_cb and total:
            pct = min(95, int((decoded / total) * 95))
            progress_cb(percent=pct, stage=f"관절 좌표 추출 중 ({decoded}/{total} 프레임)")

    from beatsync.dance.pose_config import resolve_effective_pose_model
    model_id = resolve_effective_pose_model()
    with tempfile.TemporaryDirectory(prefix="beatsync_dance_prep_") as tmp_dir:
        tmp_csv = Path(tmp_dir) / f"reference_keypoints_{model_id}.csv"
        info = extract_video(
            video_path,
            tmp_csv,
            sample_fps=ANIMATION_SAMPLE_FPS,
            threads=default_inference_threads("general"),
            overwrite=True,
            on_progress=on_progress,
            model_id=model_id,
        )
        if progress_cb:
            progress_cb(percent=97, stage="라이브러리에 저장 중")
        item_dir = save_dance_reference(
            dance_slug,
            source_video=video_path,
            source_csv=tmp_csv,
            meta={
                "fps": info["source_fps"],
                "duration": round(info["source_frames"] / info["source_fps"], 3),
                "aspect": round(float(info.get("aspect", 1.0)), 6),
                "pose_model": model_id,
            },
            model_id=model_id,
        )

    if progress_cb:
        progress_cb(percent=100, stage="전처리 완료")
    print(f"  [완료] {item_dir} 저장됨", flush=True)
    return item_dir


def main() -> int:
    parser = argparse.ArgumentParser(description="댄스방 기준 안무 영상 단독 전처리 도구")
    parser.add_argument("target", help="안무 영상 파일 또는 영상 폴더 경로")
    parser.add_argument("--name", default="", help="단일 영상 저장 이름 (기본: 파일명)")
    args = parser.parse_args()

    DANCE_LIB_DIR.mkdir(parents=True, exist_ok=True)
    target_path = Path(args.target).expanduser()

    if target_path.is_dir():
        candidates = sorted(
            p for p in target_path.iterdir()
            if p.is_file() and p.suffix.lower() in VIDEO_EXTS
        )
        print(f"총 {len(candidates)}개 안무 영상 일괄 전처리")
        for item in candidates:
            prepare_dance(item)
        return 0

    if target_path.is_file():
        prepare_dance(target_path, args.name)
        return 0

    print("유효한 영상 파일 또는 폴더 경로가 아닙니다.", file=sys.stderr)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
