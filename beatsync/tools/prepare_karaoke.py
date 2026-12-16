"""Prepare scoring assets for already registered songs before the first performance."""
from beatsync.karaoke.karaoke_backend import KaraokeScorer, _find_stem_audio, get_whisper_model
from beatsync.library import KARAOKE_LIB_DIR, list_karaoke_items


def main():
    for item in list_karaoke_items():
        folder = KARAOKE_LIB_DIR / item["name"]
        voice = _find_stem_audio(folder, "vocals")
        if voice:
            print(f"기준 음정과 박자 준비 중 · {item['name']}", flush=True)
            KaraokeScorer._load_or_build_ref_features(folder, voice)
    print("음성 인식 모델 준비 중 · 처음에는 인터넷 연결이 필요합니다.", flush=True)
    get_whisper_model()
    print("수록곡 채점 준비 완료")


if __name__ == "__main__":
    main()
