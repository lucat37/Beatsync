#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"

APP_ARGS=()
for arg in "$@"; do
    case "$arg" in
        --karaoke|--song-tools)
            ;;
        *)
            APP_ARGS+=("$arg")
            ;;
    esac
done

NEED_SETUP=0
if [[ ! -x ".venv/bin/python" ]] || [[ ! -f "models/movenet_lightning_int8.tflite" ]] || [[ ! -f "models/haarcascade_frontalface_default.xml" ]]; then
    NEED_SETUP=1
elif ! .venv/bin/python -c 'import cv2, numpy, flask, tensorflow, mediapipe, librosa, rapidfuzz, scipy, soundfile, faster_whisper, mutagen, demucs, stable_whisper' 2>/dev/null; then
    NEED_SETUP=1
fi

if [[ "$NEED_SETUP" -eq 1 ]]; then
    echo "[BeatSync] 환경 점검 및 자동 설치/모델 다운로드를 진행합니다..."
    UV_BIN=""
    if command -v uv >/dev/null 2>&1; then
        UV_BIN="$(command -v uv)"
    elif [[ -x "$HOME/.local/bin/uv" ]]; then
        UV_BIN="$HOME/.local/bin/uv"
    else
        echo "[0/4] uv가 없어 자동 설치를 시도합니다..."
        curl -LsSf https://astral.sh/uv/install.sh | sh || true
        if command -v uv >/dev/null 2>&1; then
            UV_BIN="$(command -v uv)"
        elif [[ -x "$HOME/.local/bin/uv" ]]; then
            UV_BIN="$HOME/.local/bin/uv"
        fi
    fi

    if [[ ! -x ".venv/bin/python" ]]; then
        echo "[1/4] Python 3.12 가상환경(.venv) 생성 중..."
        if [[ -n "$UV_BIN" ]]; then
            "$UV_BIN" venv --python 3.12 .venv
        else
            python3 -m venv .venv
        fi
    fi

    install_pkgs() {
        if [[ -n "$UV_BIN" ]]; then
            "$UV_BIN" pip install --python .venv/bin/python "$@"
        else
            .venv/bin/python -m pip install "$@"
        fi
    }

    echo "[2/4] 기본 패키지 설치 중..."
    [[ -z "$UV_BIN" ]] && .venv/bin/python -m pip install --upgrade pip
    install_pkgs -r requirements.txt

    echo "[3/4] 모델 다운로드 및 환경 검사 중..."
    .venv/bin/python -m beatsync.tools.download_model
    .venv/bin/python -m beatsync.tools.check_environment

    echo "[4/4] 노래방 채점 및 음원 분리 패키지 설치 중..."
    if command -v nvidia-smi >/dev/null 2>&1; then
        install_pkgs --index-url https://download.pytorch.org/whl/cu124 torch torchaudio
    else
        install_pkgs torch torchaudio
    fi
    install_pkgs -r requirements-karaoke.txt
    install_pkgs demucs stable-ts
    .venv/bin/python -m beatsync.tools.prepare_karaoke
    mkdir -p library/dance library/karaoke videos results
fi

exec .venv/bin/python -B app.py "${APP_ARGS[@]}"
