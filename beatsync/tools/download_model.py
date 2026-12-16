#!/usr/bin/env python3
"""MoveNet SinglePose Lightning INT8 v4 및 OpenCV 얼굴 검출 모델을 내려받습니다."""

import argparse
import hashlib
import os
import shutil
import sys
import tempfile
import urllib.request
from pathlib import Path

from beatsync.paths import MODELS_DIR

DEFAULT_MODEL = MODELS_DIR / "movenet_lightning_int8.tflite"
EXPECTED_SHA256 = "cd7cc22fa946e5d146a7b98d496853e1923e22828d3972d579973f27f91bb105"
MODEL_URLS = [
    "https://tfhub.dev/google/lite-model/movenet/singlepose/lightning/tflite/int8/4?lite-format=tflite",
    "https://storage.googleapis.com/tfhub-lite-models/google/lite-model/movenet/singlepose/lightning/tflite/int8/4.tflite",
]

DEFAULT_HAAR = MODELS_DIR / "haarcascade_frontalface_default.xml"
HAAR_URLS = [
    "https://raw.githubusercontent.com/opencv/opencv/4.x/data/haarcascades/haarcascade_frontalface_default.xml",
    "https://raw.githubusercontent.com/opencv/opencv/master/data/haarcascades/haarcascade_frontalface_default.xml",
]


def validate_model(path):
    path = Path(path)
    with path.open("rb") as file:
        header = file.read(8)
    if header[4:8] != b"TFL3" or path.stat().st_size < 100_000:
        raise ValueError("유효한 TFLite 모델이 아닙니다. HTML/로그인 페이지 또는 불완전한 다운로드일 수 있습니다.")
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest != EXPECTED_SHA256:
        raise ValueError("모델 SHA256이 지정된 MoveNet Lightning INT8 v4 파일과 다릅니다.")
    return digest


def download_model(destination=DEFAULT_MODEL):
    destination = Path(destination).expanduser().resolve()
    if destination.exists():
        try:
            digest = validate_model(destination)
            print(f"모델 확인 완료: {destination}\nSHA256: {digest}")
            return destination
        except ValueError:
            destination.unlink(missing_ok=True)
    destination.parent.mkdir(parents=True, exist_ok=True)
    failures = []
    for url in MODEL_URLS:
        temporary_path = None
        try:
            print(f"다운로드: {url}", flush=True)
            request = urllib.request.Request(url, headers={"User-Agent": "BeatSync/1.0"})
            with urllib.request.urlopen(request, timeout=60) as response:
                with tempfile.NamedTemporaryFile(dir=destination.parent, suffix=".tmp", delete=False) as file:
                    temporary_path = Path(file.name)
                    shutil.copyfileobj(response, file)
            digest = validate_model(temporary_path)
            os.replace(temporary_path, destination)
            temporary_path = None
            print(f"저장 완료: {destination}\nSHA256: {digest}")
            return destination
        except Exception as error:
            failures.append(f"{url}: {error}")
        finally:
            if temporary_path is not None:
                temporary_path.unlink(missing_ok=True)
    raise RuntimeError("모델 다운로드에 실패했습니다. 네트워크/시스템 날짜를 확인하세요.\n" + "\n".join(failures))


def download_haar_cascade(destination=DEFAULT_HAAR):
    destination = Path(destination).expanduser().resolve()
    if destination.exists() and destination.stat().st_size > 10_000:
        print(f"얼굴 검출 모델 확인 완료: {destination}")
        return destination
    destination.parent.mkdir(parents=True, exist_ok=True)

    # OpenCV 패키지에 내장된 파일이 있으면 네트워크 없이 즉시 복사
    try:
        import cv2
        haar_dir = getattr(getattr(cv2, "data", None), "haarcascades", None)
        if haar_dir:
            bundled = Path(haar_dir) / "haarcascade_frontalface_default.xml"
            if bundled.is_file() and bundled.stat().st_size > 10_000:
                shutil.copyfile(bundled, destination)
                print(f"OpenCV 내장 얼굴 검출 모델 복사 완료: {destination}")
                return destination
    except Exception:
        pass

    failures = []
    for url in HAAR_URLS:
        temporary_path = None
        try:
            print(f"다운로드: {url}", flush=True)
            request = urllib.request.Request(url, headers={"User-Agent": "BeatSync/1.0"})
            with urllib.request.urlopen(request, timeout=60) as response:
                with tempfile.NamedTemporaryFile(dir=destination.parent, suffix=".tmp", delete=False) as file:
                    temporary_path = Path(file.name)
                    shutil.copyfileobj(response, file)
            if temporary_path.stat().st_size < 10_000 or b"opencv_storage" not in temporary_path.read_bytes()[:512]:
                raise ValueError("유효한 OpenCV Haar Cascade XML 파일이 아닙니다.")
            os.replace(temporary_path, destination)
            temporary_path = None
            print(f"저장 완료: {destination}")
            return destination
        except Exception as error:
            failures.append(f"{url}: {error}")
        finally:
            if temporary_path is not None:
                temporary_path.unlink(missing_ok=True)
    raise RuntimeError("얼굴 검출 모델 다운로드에 실패했습니다.\n" + "\n".join(failures))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_MODEL)
    args = parser.parse_args()
    try:
        download_model(args.output)
        download_haar_cascade(args.output.parent / "haarcascade_frontalface_default.xml")
        return 0
    except Exception as error:
        print(f"오류: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
