"""Shared filesystem paths for BeatSync."""

from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[1]
MODELS_DIR = BASE_DIR / "models"
LIBRARY_DIR = BASE_DIR / "library"
DANCE_LIB_DIR = LIBRARY_DIR / "dance"
KARAOKE_LIB_DIR = LIBRARY_DIR / "karaoke"
