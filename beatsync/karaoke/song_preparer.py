"""library/karaoke/<곡명>/ 폴더에 반주(MR), 보컬, 싱크된 가사(lyrics.json)를 준비합니다."""

from __future__ import annotations

import argparse
import base64
import json
import zlib
import os
import re
import shutil
import struct
import subprocess
import sys
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from pathlib import Path

from beatsync.paths import BASE_DIR
MODELS_DIR = BASE_DIR / "models"
MODELS_DIR.mkdir(parents=True, exist_ok=True)

# Demucs / Hugging Face / Whisper 모델이 전역 캐시 대신 프로젝트 내 models/ 경로에 저장되도록 지정
os.environ.setdefault("HF_HOME", str(MODELS_DIR / "hf_cache"))
os.environ.setdefault("TORCH_HOME", str(MODELS_DIR / "torch_cache"))
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

import librosa
import mutagen
import soundfile as sf

from beatsync.library import AUDIO_EXTS, KARAOKE_LIB_DIR, safe_item_name

SECTION_RE = re.compile(
    r"\[(intro|verse|pre-chorus|chorus|bridge|outro|hook|interlude|solo|break|inst|instrumental|refrain|rap|narration)[^\]]*\]",
    re.IGNORECASE,
)
META_RE = re.compile(r"^\[(ar|ti|al|by|offset|re|ve):[^\]]*\]$", re.IGNORECASE)
LRC_LINE_RE = re.compile(r"^\[(\d+):(\d+(?:\.\d+)?)\](.*)$")
ENHANCED_WORD_RE = re.compile(r"<(\d+):(\d+(?:\.\d+)?)>")
CHORUS_RE = re.compile(r"\([^)]*\)|（[^）]*）|<[^>]*>")
NON_LYRIC_MARKER_RE = re.compile(
    r"^(?:코러스|간주(?:\s*중)?|전주|후주|연주|반주|인스트|chorus|interlude|intro|outro|solo|break|inst|instrumental|\d+)$",
    re.IGNORECASE,
)
DEMUCS_PROGRESS_RE = re.compile(
    r"(\d+)%\|[^|]*\|\s*[\d.]+/[\d.]+\s*\[([0-9:]+)<([0-9:?]+)"
)
TEMP_STEM_ROOT = BASE_DIR / "separated_output"


def _detect_torch_device() -> str:
    """사용 가능한 GPU(CUDA / MPS)가 있으면 반환하고, 없으면 cpu를 반환합니다."""
    try:
        import torch

        if torch.cuda.is_available():
            return "cuda"
        if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
            return "mps"
    except Exception:
        pass
    return "cpu"


@dataclass
class LyricLine:
    start: float
    end: float
    text: str
    score_text: str
    words: list[dict] | None = None

    def to_dict(self) -> dict:
        data = {
            "start": self.start,
            "end": self.end,
            "text": self.text,
            "score_text": self.score_text,
        }
        if self.words:
            data["words"] = self.words
        return data


def _display_text(raw: str) -> str:
    """화면에 보여줄 가사 문자열(코러스 표기는 유지, 섹션·Enhanced LRC 태그만 제거)."""
    no_enh = ENHANCED_WORD_RE.sub("", raw)
    return re.sub(r"\s+", " ", SECTION_RE.sub("", no_enh)).strip()


def _scoring_text(raw: str) -> str:
    """채점에 사용할 가사 문자열(섹션·Enhanced LRC 태그 및 보조 괄호 코러스 제거, 전체가 괄호인 가사는 유지)."""
    cleaned = SECTION_RE.sub("", ENHANCED_WORD_RE.sub("", raw))
    stripped = re.sub(r"\s+", " ", CHORUS_RE.sub("", cleaned)).strip()
    if stripped:
        return "" if NON_LYRIC_MARKER_RE.match(stripped) else stripped
    unwrapped = re.sub(r"[()（）<>]", "", cleaned)
    unwrapped = re.sub(r"\s+", " ", unwrapped).strip()
    if unwrapped and not NON_LYRIC_MARKER_RE.match(unwrapped):
        return unwrapped
    return ""


def _attach_end_times(lines: list[LyricLine], fallback_sec: float = 5.0) -> list[LyricLine]:
    """각 소절의 종료 시각을 다음 소절 시작 시각(또는 기본값)으로 채웁니다."""
    for idx, item in enumerate(lines):
        if idx + 1 < len(lines):
            item.end = lines[idx + 1].start
        elif item.end <= item.start:
            item.end = round(item.start + fallback_sec, 3)
        if item.words:
            last_w = item.words[-1]
            if last_w["end"] <= last_w["start"] or last_w["end"] > item.end:
                last_w["end"] = round(max(last_w["start"], item.end), 3)
    return lines


def _parse_enhanced_lrc_words(body: str, line_start: float) -> list[dict] | None:
    """Enhanced LRC(<mm:ss.xx>단어) 형식에서 단어/음절별 타임스탬프를 추출합니다."""
    matches = list(ENHANCED_WORD_RE.finditer(body))
    if not matches:
        return None

    events: list[tuple[float, str]] = []
    prefix = body[: matches[0].start()]
    if prefix.strip():
        events.append((line_start, prefix))

    for idx, m in enumerate(matches):
        w_ts = round(int(m.group(1)) * 60.0 + float(m.group(2)), 3)
        seg_start = m.end()
        seg_end = matches[idx + 1].start() if idx + 1 < len(matches) else len(body)
        events.append((w_ts, body[seg_start:seg_end]))

    words: list[dict] = []
    for idx, (w_ts, raw_seg) in enumerate(events):
        w_txt = re.sub(r"\s+", " ", SECTION_RE.sub("", raw_seg)).strip()
        if not w_txt:
            continue
        if idx + 1 < len(events):
            next_ts = events[idx + 1][0]
            w_end = max(w_ts, next_ts)
        else:
            w_end = round(w_ts + 0.35, 3)
        words.append({"word": w_txt, "start": w_ts, "end": round(w_end, 3)})
    return words or None


def parse_lrc(raw_text: str) -> list[LyricLine]:
    """LRC 및 Enhanced LRC(<mm:ss.xx>) 타임스탬프 가사를 파싱합니다. 간주 구간도 유지합니다."""
    parsed: list[LyricLine] = []
    for raw_line in raw_text.splitlines():
        line = raw_line.strip()
        if not line or META_RE.match(line):
            continue
        matched = LRC_LINE_RE.match(line)
        if not matched:
            continue
        mins = int(matched.group(1))
        secs = float(matched.group(2))
        body = matched.group(3)
        disp_txt = _display_text(body)
        score_txt = _scoring_text(body)
        ts = round(mins * 60.0 + secs, 3)
        words = _parse_enhanced_lrc_words(body, ts) if (disp_txt or score_txt) else None
        if disp_txt or score_txt:
            if not score_txt and any(k in disp_txt for k in ("코러스", "간주", "전주", "후주")):
                disp_txt = "간주 중"
            parsed.append(
                LyricLine(
                    start=ts,
                    end=0.0,
                    text=disp_txt,
                    score_text=score_txt,
                    words=words,
                )
            )
        elif parsed and parsed[-1].text != "간주 중":
            parsed.append(LyricLine(start=ts, end=0.0, text="간주 중", score_text=""))
    return _attach_end_times(parsed)


def extract_plain_lines(raw_text: str) -> list[tuple[str, str]]:
    """일반 텍스트 가사에서 (표시용 가사, 채점용 가사) 쌍 목록을 추출합니다."""
    pairs: list[tuple[str, str]] = []
    for raw_line in raw_text.splitlines():
        line = raw_line.strip()
        if not line or META_RE.match(line):
            continue
        score_txt = _scoring_text(line)
        if score_txt:
            pairs.append((_display_text(line), score_txt))
    return pairs


def _parse_raw_id3_sylt(audio_path: Path) -> list[tuple[str, int]]:
    """BOM이 없는 UTF-16-LE 등 mutagen이 건너뛴 ID3v2 SYLT 프레임을 직접 파싱합니다."""
    try:
        data = audio_path.read_bytes()
    except OSError:
        return []
    if data[:3] != b"ID3" or len(data) < 10:
        return []
    major = data[3]
    tag_size = ((data[6] & 0x7F) << 21) | ((data[7] & 0x7F) << 14) | ((data[8] & 0x7F) << 7) | (data[9] & 0x7F)
    pos = 10
    if (data[5] & 0x40) and pos + 4 <= len(data):
        ext_size = struct.unpack(">I", data[pos:pos + 4])[0]
        pos += ext_size
    end = min(len(data), 10 + tag_size)
    while pos + 10 <= end:
        fid = data[pos:pos + 4]
        if fid == b"\x00\x00\x00\x00":
            break
        if major == 4:
            fsize = ((data[pos + 4] & 0x7F) << 21) | ((data[pos + 5] & 0x7F) << 14) | ((data[pos + 6] & 0x7F) << 7) | (data[pos + 7] & 0x7F)
        else:
            fsize = struct.unpack(">I", data[pos + 4:pos + 8])[0]
        pos += 10
        if fsize <= 0 or pos + fsize > end:
            break
        if fid == b"SYLT":
            body = data[pos:pos + fsize]
            if len(body) >= 6 and body[4] == 2:
                enc = body[0]
                idx = 6
                if enc in (1, 2):
                    while idx + 1 < len(body) and body[idx:idx + 2] != b"\x00\x00":
                        idx += 2
                    idx += 2
                    codec = "utf-16-be" if enc == 2 else "utf-16-le"
                    items: list[tuple[str, int]] = []
                    while idx < len(body):
                        start_t = idx
                        while idx + 1 < len(body) and body[idx:idx + 2] != b"\x00\x00":
                            idx += 2
                        raw_txt = body[start_t:idx]
                        idx += 2
                        if idx + 4 > len(body):
                            break
                        ms = struct.unpack(">I", body[idx:idx + 4])[0]
                        idx += 4
                        if raw_txt[:2] in (b"\xff\xfe", b"\xfe\xff"):
                            txt = raw_txt.decode("utf-16", errors="replace")
                        else:
                            txt = raw_txt.decode(codec, errors="replace")
                        items.append((txt, ms))
                    if items:
                        return items
                else:
                    nul = body.find(b"\x00", idx)
                    if nul != -1:
                        idx = nul + 1
                    codec = "utf-8" if enc == 3 else "cp949"
                    items = []
                    while idx < len(body):
                        nul = body.find(b"\x00", idx)
                        if nul == -1 or nul + 5 > len(body):
                            break
                        txt = body[idx:nul].decode(codec, errors="replace")
                        ms = struct.unpack(">I", body[nul + 1:nul + 5])[0]
                        idx = nul + 5
                        items.append((txt, ms))
                    if items:
                        return items
        pos += fsize
    return []


def _sylt_pairs_to_lines(pairs: list[tuple[str, int]]) -> list[LyricLine]:
    items: list[LyricLine] = []
    for txt, ms in pairs:
        ts = round(ms / 1000.0, 3)
        disp_txt = _display_text(txt)
        score_txt = _scoring_text(txt)
        if score_txt in {"3", "2", "1"}:
            score_txt = ""
        if disp_txt or score_txt:
            if not score_txt and any(k in disp_txt for k in ("코러스", "간주", "전주", "후주")):
                disp_txt = "간주 중"
            items.append(LyricLine(start=ts, end=0.0, text=disp_txt, score_text=score_txt))
        elif items and items[-1].text != "간주 중":
            items.append(LyricLine(start=ts, end=0.0, text="간주 중", score_text=""))
    return _attach_end_times(items) if items else []


def extract_embedded_lyrics(audio_path: Path) -> tuple[str | None, object]:
    """오디오 메타데이터(SYLT / USLT / ©lyr)에서 가사를 추출합니다."""
    tag_obj = mutagen.File(str(audio_path))
    if not tag_obj or not tag_obj.tags:
        return None, None

    for key in tag_obj.tags.keys():
        if key.startswith("SYLT"):
            frame = tag_obj.tags[key]
            items = _sylt_pairs_to_lines(list(frame.text))
            if items:
                return "synced", items

    raw_sylt = _parse_raw_id3_sylt(audio_path)
    if raw_sylt:
        items = _sylt_pairs_to_lines(raw_sylt)
        if items:
            return "synced", items

    raw_lyrics = ""
    for key in tag_obj.tags.keys():
        if key.startswith("USLT") or key in ("\xa9lyr", "LYRICS", "UNSYNCEDLYRICS"):
            val = tag_obj.tags[key]
            if hasattr(val, "text"):
                raw_lyrics = val.text
            elif isinstance(val, list):
                raw_lyrics = val[0] if val else ""
            else:
                raw_lyrics = str(val)
            if raw_lyrics:
                break

    if not raw_lyrics:
        return None, None
    if any(LRC_LINE_RE.match(ln.strip()) for ln in raw_lyrics.splitlines()):
        synced = parse_lrc(raw_lyrics)
        if synced:
            return "synced", synced
    plain = extract_plain_lines(raw_lyrics)
    return ("unsynced", plain) if plain else (None, None)


def _map_words_to_lines(words: list, pairs: list[tuple[str, str]]) -> list[LyricLine]:
    """단어 단위 정렬 결과를 원래 가사 소절(pairs)에 1:1로 매핑해 text/score_text 어긋남을 방지합니다."""
    result: list[LyricLine] = []
    w_idx = 0
    n_words = len(words)
    last_end = 0.0

    for disp_txt, score_txt in pairs:
        target_len = len(re.sub(r"\s+", "", score_txt))
        if target_len == 0:
            continue
        matched_start: float | None = None
        matched_end: float | None = None
        line_words: list[dict] = []
        consumed = 0
        while w_idx < n_words and consumed < target_len:
            w = words[w_idx]
            w_text = str(getattr(w, "word", "") or "").strip()
            w_len = len(re.sub(r"\s+", "", w_text))
            w_start = float(getattr(w, "start", last_end))
            w_end = max(w_start, float(getattr(w, "end", w_start)))
            if matched_start is None:
                matched_start = w_start
            matched_end = w_end
            if w_text:
                line_words.append({"word": w_text, "start": round(w_start, 3), "end": round(w_end, 3)})
            consumed += max(1, w_len)
            w_idx += 1

        if matched_start is None:
            matched_start = last_end
            matched_end = last_end + 2.0
        assert matched_end is not None
        if result and matched_start - result[-1].end >= 6.0:
            result.append(LyricLine(start=round(result[-1].end, 3), end=round(matched_start, 3), text="간주 중", score_text=""))
        result.append(
            LyricLine(
                start=round(matched_start, 3),
                end=round(max(matched_start, matched_end), 3),
                text=disp_txt,
                score_text=score_txt,
                words=line_words or None,
            )
        )
        last_end = max(last_end, matched_end)
    return result


def forced_align_lyrics(vocal_audio: Path, pairs: list[tuple[str, str]]) -> list[LyricLine]:
    """무싱크 가사를 보컬 오디오와 강제 정렬합니다. GPU가 있으면 자동으로 사용합니다."""
    _ensure_ffmpeg_on_path()
    import stable_whisper  # type: ignore

    device = _detect_torch_device()
    joined_score = "\n".join(score_txt for _, score_txt in pairs)
    wave_16k, _ = librosa.load(str(vocal_audio), sr=16000, mono=True)
    align_model = stable_whisper.load_model("base", device=device, download_root=str(MODELS_DIR))
    from beatsync.karaoke.stt_config import detect_lyrics_language
    align_lang = detect_lyrics_language(joined_score) or "ko"
    aligned = align_model.align(wave_16k, joined_score, language=align_lang)  # type: ignore
    words = aligned.all_words() if hasattr(aligned, "all_words") else []
    if words:
        return _map_words_to_lines(words, pairs)

    result: list[LyricLine] = []
    for idx, seg in enumerate(aligned.segments):
        disp_txt = pairs[idx][0] if idx < len(pairs) else seg.text.strip()
        score_txt = pairs[idx][1] if idx < len(pairs) else seg.text.strip()
        if not score_txt:
            continue
        result.append(
            LyricLine(
                start=round(float(seg.start), 3),
                end=round(float(seg.end), 3),
                text=disp_txt,
                score_text=score_txt,
            )
        )
    return result



LRCLIB_BASE_URL = "https://lrclib.net"
LRCLIB_USER_AGENT = "BeatSync/1.0 (https://github.com/beatsync)"


def _lrclib_request_json(endpoint: str, params: dict[str, object]) -> object | None:
    query = urllib.parse.urlencode({k: v for k, v in params.items() if v not in (None, "")})
    url = f"{LRCLIB_BASE_URL}{endpoint}?{query}" if query else f"{LRCLIB_BASE_URL}{endpoint}"
    req = urllib.request.Request(url, headers={"User-Agent": LRCLIB_USER_AGENT, "Accept": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=8) as resp:
            if resp.status != 200:
                return None
            return json.loads(resp.read().decode("utf-8", errors="replace"))
    except (urllib.error.URLError, TimeoutError, ValueError, OSError):
        return None


def _extract_audio_meta(audio_path: Path) -> tuple[str, str, str, int | None]:
    artist = ""
    title = ""
    album = ""
    duration: int | None = None
    try:
        tag_obj = mutagen.File(str(audio_path))
    except Exception:
        tag_obj = None

    if tag_obj:
        length = getattr(getattr(tag_obj, "info", None), "length", None)
        if isinstance(length, (int, float)) and length > 0:
            duration = int(round(length))
        tags = getattr(tag_obj, "tags", None)
        if tags:
            def _pick(*keys: str) -> str:
                for k in keys:
                    val = tags.get(k)
                    if not val:
                        continue
                    if hasattr(val, "text") and val.text:
                        return str(val.text[0]).strip()
                    if isinstance(val, (list, tuple)) and val:
                        return str(val[0]).strip()
                    s = str(val).strip()
                    if s:
                        return s
                return ""

            artist = _pick("TPE1", "©ART", "ARTIST", "artist")
            title = _pick("TIT2", "©nam", "TITLE", "title")
            album = _pick("TALB", "©alb", "ALBUM", "album")

    if not title:
        stem = audio_path.stem
        if " - " in stem:
            a_part, t_part = stem.split(" - ", 1)
            artist = artist or a_part.strip()
            title = t_part.strip()
        else:
            title = stem.strip()
    return artist, title, album, duration


def _parse_lrclib_lyricsfile_words(lyricsfile_text: str) -> list[LyricLine]:
    """LRCLIB Lyricsfile YAML의 단어별 타임스탬프(lines[].words)를 파싱합니다."""
    if not lyricsfile_text or "words:" not in lyricsfile_text:
        return []
    try:
        import yaml  # type: ignore

        doc = yaml.safe_load(lyricsfile_text)
    except Exception:
        return []
    if not isinstance(doc, dict):
        return []
    raw_lines = doc.get("lines")
    if not isinstance(raw_lines, list):
        return []

    parsed: list[LyricLine] = []
    for entry in raw_lines:
        if not isinstance(entry, dict):
            continue
        raw_words = entry.get("words")
        line_text = str(entry.get("text") or "").strip()
        words: list[dict] = []
        if isinstance(raw_words, list):
            for w in raw_words:
                if not isinstance(w, dict):
                    continue
                w_txt = str(w.get("text") or w.get("word") or "").strip()
                w_start = w.get("start") if w.get("start") is not None else w.get("time")
                w_end = w.get("end")
                if not w_txt or w_start is None:
                    continue
                ws = round(float(w_start) / 1000.0 if float(w_start) > 10000 else float(w_start), 3)
                we = round(float(w_end) / 1000.0 if (w_end is not None and float(w_end) > 10000) else (float(w_end) if w_end is not None else ws + 0.3), 3)
                words.append({"word": w_txt, "start": ws, "end": max(ws, we)})
        if not line_text and words:
            line_text = " ".join(w["word"] for w in words)
        start_val = entry.get("start") if entry.get("start") is not None else entry.get("time")
        if start_val is None and words:
            start_val = words[0]["start"]
        if start_val is None:
            continue
        st = round(float(start_val) / 1000.0 if float(start_val) > 10000 else float(start_val), 3)
        en = entry.get("end")
        end_t = round(float(en) / 1000.0 if (en is not None and float(en) > 10000) else (float(en) if en is not None else (words[-1]["end"] if words else 0.0)), 3)
        disp_txt = _display_text(line_text)
        score_txt = _scoring_text(line_text)
        if disp_txt or score_txt:
            parsed.append(LyricLine(start=st, end=end_t, text=disp_txt, score_text=score_txt, words=words or None))
        elif parsed and parsed[-1].text != "간주 중":
            parsed.append(LyricLine(start=st, end=0.0, text="간주 중", score_text=""))
    return _attach_end_times(parsed) if parsed else []


def fetch_lrclib_record(audio_path: Path) -> dict | None:
    """LRCLIB API에서 곡 메타데이터와 일치하는 가사 레코드를 조회합니다."""
    artist, title, album, duration = _extract_audio_meta(audio_path)
    if not title:
        return None
    if artist:
        rec = _lrclib_request_json(
            "/api/get",
            {
                "artist_name": artist,
                "track_name": title,
                "album_name": album,
                "duration": duration,
            },
        )
        if isinstance(rec, dict) and (rec.get("syncedLyrics") or rec.get("plainLyrics") or rec.get("hasWordSync")):
            return rec

    results = _lrclib_request_json(
        "/api/search",
        {"track_name": title, "artist_name": artist} if artist else {"q": title},
    )
    if not isinstance(results, list) or not results:
        if artist:
            results = _lrclib_request_json("/api/search", {"q": f"{artist} {title}"})
    if not isinstance(results, list) or not results:
        return None

    def _score_candidate(item: dict) -> tuple[int, int, float]:
        has_word = 1 if item.get("hasWordSync") else 0
        has_sync = 1 if item.get("syncedLyrics") else 0
        dur_diff = abs(float(item.get("duration") or 0) - float(duration)) if duration else 0.0
        return (has_word, has_sync, -dur_diff)

    valid = [r for r in results if isinstance(r, dict) and not r.get("instrumental") and (r.get("syncedLyrics") or r.get("plainLyrics"))]
    if not valid:
        return None
    if duration:
        close = [r for r in valid if abs(float(r.get("duration") or 0) - float(duration)) <= 4.0]
        if close:
            valid = close
    return max(valid, key=_score_candidate)



_KRC_XOR_KEY = bytes([64, 71, 97, 119, 94, 50, 116, 71, 81, 54, 49, 45, 206, 210, 110, 105])
_KRC_LINE_RE = re.compile(r"^\[(\d+),(\d+)\](.*)$")
_KRC_WORD_RE = re.compile(r"<(\d+),(\d+),\d+>([^<]*)")


def _decode_krc(raw_b64: str) -> str:
    """KuGou KRC(base64 + XOR + zlib) 문자열을 디코딩합니다."""
    raw = base64.b64decode(raw_b64)
    if raw[:4] != b"krc1":
        return ""
    payload = bytes(b ^ _KRC_XOR_KEY[i % 16] for i, b in enumerate(raw[4:]))
    return zlib.decompress(payload).decode("utf-8", errors="replace")


def _parse_krc_lines(krc_text: str) -> list[LyricLine]:
    """디코딩된 KRC 텍스트에서 줄 및 단어별 타임스탬프를 추출합니다."""
    parsed: list[LyricLine] = []
    for raw_line in krc_text.splitlines():
        line = raw_line.strip()
        m = _KRC_LINE_RE.match(line)
        if not m:
            continue
        line_start_ms = int(m.group(1))
        line_dur_ms = int(m.group(2))
        body = m.group(3)
        line_start = round(line_start_ms / 1000.0, 3)
        line_end = round((line_start_ms + max(0, line_dur_ms)) / 1000.0, 3)

        words: list[dict] = []
        raw_chars: list[str] = []
        for wm in _KRC_WORD_RE.finditer(body):
            w_off_ms = int(wm.group(1))
            w_dur_ms = int(wm.group(2))
            w_txt = wm.group(3)
            raw_chars.append(w_txt)
            if w_txt.strip():
                ws = round((line_start_ms + w_off_ms) / 1000.0, 3)
                we = round((line_start_ms + w_off_ms + max(1, w_dur_ms)) / 1000.0, 3)
                words.append({"word": w_txt, "start": ws, "end": max(ws, we)})

        full_text = "".join(raw_chars) if raw_chars else body
        if _CREDIT_LINE_RE.match(full_text.strip()):
            continue
        disp_txt = _display_text(full_text)
        score_txt = _scoring_text(full_text)
        if disp_txt or score_txt:
            parsed.append(
                LyricLine(
                    start=line_start,
                    end=line_end,
                    text=disp_txt,
                    score_text=score_txt,
                    words=words or None,
                )
            )
        elif parsed and parsed[-1].text != "간주 중":
            parsed.append(LyricLine(start=line_start, end=0.0, text="간주 중", score_text=""))
    return _attach_end_times(parsed) if parsed else []


def fetch_kugou_krc_lines(audio_path: Path) -> list[LyricLine]:
    """KuGou 가사 API에서 단어별 타임스탬프가 포함된 KRC 가사를 조회합니다."""
    artist, title, _album, duration = _extract_audio_meta(audio_path)
    keyword = f"{artist} {title}".strip() if artist else title
    if not keyword:
        return []
    try:
        search_params = urllib.parse.urlencode({"keyword": keyword, "duration": (duration or 0) * 1000})
        search_url = f"https://lyrics.kugou.com/search?ver=1&man=yes&client=pc&{search_params}"
        req = urllib.request.Request(search_url, headers={"User-Agent": LRCLIB_USER_AGENT})
        with urllib.request.urlopen(req, timeout=8) as resp:
            search_data = json.loads(resp.read().decode("utf-8", errors="replace"))
        candidates = search_data.get("candidates") or []
        if not candidates:
            return []
        if duration:
            close = [c for c in candidates if abs((c.get("duration", 0) / 1000.0) - duration) <= 4.0]
            if close:
                candidates = close
        best = candidates[0]
        dl_params = urllib.parse.urlencode({
            "ver": 1,
            "client": "pc",
            "id": best["id"],
            "accesskey": best["accesskey"],
            "fmt": "krc",
            "charset": "utf8",
        })
        dl_url = f"https://lyrics.kugou.com/download?{dl_params}"
        dl_req = urllib.request.Request(dl_url, headers={"User-Agent": LRCLIB_USER_AGENT})
        with urllib.request.urlopen(dl_req, timeout=8) as resp:
            dl_data = json.loads(resp.read().decode("utf-8", errors="replace"))
        content = dl_data.get("content") or ""
        if not content:
            return []
        decoded = _decode_krc(content)
        return _parse_krc_lines(decoded) if decoded else []
    except Exception:
        return []



_CREDIT_LINE_RE = re.compile(
    r"^(?:詞|曲|編曲|作[词詞]|作[曲]|編[曲]|작사|작곡|편곡|제작|출처|lyri[cs]|music|composed|arranged|vocal|mix)\s*[:：]",
    re.IGNORECASE,
)
_YRC_LINE_RE = re.compile(r"^\[(\d+),(\d+)\](.*)$")
_YRC_WORD_RE = re.compile(r"\((\d+),(\d+),\d+\)([^\(]*)")


def _parse_yrc_lines(yrc_text: str) -> list[LyricLine]:
    """NetEase YRC([start,dur](wStart,wDur,0)word) 텍스트를 파싱합니다."""
    parsed: list[LyricLine] = []
    for raw_line in yrc_text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("{"):
            continue
        m = _YRC_LINE_RE.match(line)
        if not m:
            continue
        line_start_ms = int(m.group(1))
        line_dur_ms = int(m.group(2))
        body = m.group(3)
        line_start = round(line_start_ms / 1000.0, 3)
        line_end = round((line_start_ms + max(0, line_dur_ms)) / 1000.0, 3)

        words: list[dict] = []
        raw_chars: list[str] = []
        for wm in _YRC_WORD_RE.finditer(body):
            ws_ms = int(wm.group(1))
            wd_ms = int(wm.group(2))
            w_txt = wm.group(3)
            raw_chars.append(w_txt)
            if w_txt.strip():
                ws = round(ws_ms / 1000.0, 3)
                we = round((ws_ms + max(1, wd_ms)) / 1000.0, 3)
                words.append({"word": w_txt, "start": ws, "end": max(ws, we)})

        full_text = "".join(raw_chars) if raw_chars else body
        if _CREDIT_LINE_RE.match(full_text.strip()):
            continue
        disp_txt = _display_text(full_text)
        score_txt = _scoring_text(full_text)
        if disp_txt or score_txt:
            parsed.append(
                LyricLine(
                    start=line_start,
                    end=line_end,
                    text=disp_txt,
                    score_text=score_txt,
                    words=words or None,
                )
            )
        elif parsed and parsed[-1].text != "간주 중":
            parsed.append(LyricLine(start=line_start, end=0.0, text="간주 중", score_text=""))
    return _attach_end_times(parsed) if parsed else []


def fetch_netease_lyrics(audio_path: Path) -> list[LyricLine]:
    """NetEase Cloud Music API에서 YRC(단어별) 또는 LRC 가사를 조회합니다."""
    artist, title, _album, duration = _extract_audio_meta(audio_path)
    keyword = f"{artist} {title}".strip() if artist else title
    if not keyword:
        return []
    try:
        search_params = urllib.parse.urlencode({"s": keyword, "type": 1, "limit": 6, "offset": 0})
        req = urllib.request.Request(
            f"https://music.163.com/api/search/get?{search_params}",
            headers={"User-Agent": LRCLIB_USER_AGENT, "Referer": "https://music.163.com/"},
        )
        with urllib.request.urlopen(req, timeout=8) as resp:
            data = json.loads(resp.read().decode("utf-8", errors="replace"))
        songs = ((data.get("result") or {}).get("songs")) or []
        if not songs:
            return []
        if duration:
            close = [s for s in songs if abs((s.get("duration", 0) / 1000.0) - duration) <= 4.0]
            if close:
                songs = close
        song_id = songs[0].get("id")
        if not song_id:
            return []
        lyr_req = urllib.request.Request(
            f"https://music.163.com/api/song/lyric?id={song_id}&lv=1&yv=1&tv=-1",
            headers={"User-Agent": LRCLIB_USER_AGENT, "Referer": "https://music.163.com/"},
        )
        with urllib.request.urlopen(lyr_req, timeout=8) as resp:
            lyr_data = json.loads(resp.read().decode("utf-8", errors="replace"))
        yrc = ((lyr_data.get("yrc") or {}).get("lyric")) or ""
        if yrc:
            lines = _parse_yrc_lines(yrc)
            if lines:
                return lines
        lrc = ((lyr_data.get("lrc") or {}).get("lyric")) or ""
        return parse_lrc(lrc) if lrc else []
    except Exception:
        return []


def fetch_qq_lyrics(audio_path: Path) -> list[LyricLine]:
    """QQ Music API에서 싱크 가사(LRC)를 조회합니다."""
    artist, title, _album, duration = _extract_audio_meta(audio_path)
    keyword = f"{artist} {title}".strip() if artist else title
    if not keyword:
        return []
    try:
        search_params = urllib.parse.urlencode({"w": keyword, "format": "json", "n": 6, "p": 1})
        req = urllib.request.Request(
            f"https://c.y.qq.com/soso/fcgi-bin/client_search_cp?{search_params}",
            headers={"User-Agent": LRCLIB_USER_AGENT, "Referer": "https://y.qq.com/"},
        )
        with urllib.request.urlopen(req, timeout=8) as resp:
            data = json.loads(resp.read().decode("utf-8", errors="replace"))
        songs = (((data.get("data") or {}).get("song")) or {}).get("list") or []
        if not songs:
            return []
        if duration:
            close = [s for s in songs if abs(float(s.get("interval", 0)) - duration) <= 4.0]
            if close:
                songs = close
        songmid = songs[0].get("songmid")
        if not songmid:
            return []
        lyr_params = urllib.parse.urlencode({"songmid": songmid, "format": "json", "nobase64": 0})
        lyr_req = urllib.request.Request(
            f"https://c.y.qq.com/lyric/fcgi-bin/fcg_query_lyric_new.fcg?{lyr_params}",
            headers={"User-Agent": LRCLIB_USER_AGENT, "Referer": "https://y.qq.com/"},
        )
        with urllib.request.urlopen(lyr_req, timeout=8) as resp:
            lyr_data = json.loads(resp.read().decode("utf-8", errors="replace"))
        b64_lrc = lyr_data.get("lyric") or ""
        if not b64_lrc:
            return []
        raw_lrc = base64.b64decode(b64_lrc).decode("utf-8", errors="replace")
        return parse_lrc(raw_lrc)
    except Exception:
        return []


def _enrich_lines_with_word_sync(
    audio_path: Path,
    vocals_audio: Path,
    lines: list[LyricLine],
    lrclib_rec: dict | None = None,
) -> list[LyricLine]:
    """정밀 동기화: LRCLIB word-sync · KuGou KRC 또는 보컬 강제 정렬로 각 줄의 단어별 타임스탬프를 채웁니다."""
    if not lines:
        return lines

    def _apply_word_source(word_lines: list[LyricLine]) -> bool:
        if not word_lines or not any(l.words for l in word_lines):
            return False
        singable_orig = [l for l in lines if l.score_text]
        singable_word = [l for l in word_lines if l.score_text]
        if len(singable_orig) == len(singable_word):
            for orig, wl in zip(singable_orig, singable_word):
                if wl.words:
                    orig.words = wl.words
            return True
        return False

    if lrclib_rec and lrclib_rec.get("hasWordSync") and lrclib_rec.get("lyricsfile"):
        if _apply_word_source(_parse_lrclib_lyricsfile_words(str(lrclib_rec["lyricsfile"]))):
            return lines

    kugou_lines = fetch_kugou_krc_lines(audio_path)
    if kugou_lines and _apply_word_source(kugou_lines):
        return lines

    netease_lines = fetch_netease_lyrics(audio_path)
    if netease_lines and _apply_word_source(netease_lines):
        return lines

    singable_indices = [i for i, l in enumerate(lines) if l.score_text]
    if not singable_indices:
        return lines
    try:
        pairs = [(lines[i].text, lines[i].score_text) for i in singable_indices]
        aligned = forced_align_lyrics(vocals_audio, pairs)
        aligned_singable = [a for a in aligned if a.score_text]
        if len(aligned_singable) == len(singable_indices):
            for idx, a in zip(singable_indices, aligned_singable):
                if a.words:
                    lines[idx].words = a.words
    except Exception as err:
        print(f"  [경고] 정밀 단어 동기화 실패(기존 줄 싱크 유지): {err}")
    return lines


def read_text_flexible(path: Path) -> str:
    """UTF-8(BOM 포함) 또는 CP949 인코딩의 텍스트/LRC 파일을 읽습니다."""
    try:
        return path.read_text(encoding="utf-8-sig")
    except UnicodeDecodeError:
        return path.read_text(encoding="cp949")

_FFMPEG_SHIM_DIR = MODELS_DIR / "ffmpeg_bin"


def _find_ffmpeg() -> str | None:
    """시스템 PATH 또는 imageio-ffmpeg 패키지에서 ffmpeg 실행 파일 경로를 찾습니다."""
    sys_ffmpeg = shutil.which("ffmpeg")
    if sys_ffmpeg:
        return sys_ffmpeg
    try:
        import imageio_ffmpeg

        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        return None


def _ensure_ffmpeg_on_path(env: dict[str, str] | None = None) -> str | None:
    """Demucs·Whisper가 PATH에서 ffmpeg를 찾을 수 있도록 imageio-ffmpeg 실행 파일을 연결합니다."""
    if shutil.which("ffmpeg"):
        return shutil.which("ffmpeg")
    ffmpeg_bin = _find_ffmpeg()
    if not ffmpeg_bin:
        return None
    _FFMPEG_SHIM_DIR.mkdir(parents=True, exist_ok=True)
    shim_name = "ffmpeg.exe" if os.name == "nt" else "ffmpeg"
    shim_path = _FFMPEG_SHIM_DIR / shim_name
    if not shim_path.is_file():
        shutil.copy2(ffmpeg_bin, shim_path)
        if os.name != "nt":
            shim_path.chmod(0o755)
    path_sep = os.pathsep
    shim_dir_str = str(_FFMPEG_SHIM_DIR)
    target_env = env if env is not None else os.environ
    cur_path = target_env.get("PATH", "")
    if shim_dir_str not in cur_path.split(path_sep):
        target_env["PATH"] = f"{shim_dir_str}{path_sep}{cur_path}" if cur_path else shim_dir_str
    if env is not None and shim_dir_str not in os.environ.get("PATH", "").split(path_sep):
        os.environ["PATH"] = f"{shim_dir_str}{path_sep}{os.environ.get('PATH', '')}"
    return str(shim_path)


def _convert_to_high_quality_ogg(src_audio: Path, dst_ogg: Path) -> None:
    """무손실 음원을 고음질 OGG Vorbis(Q8, ~256kbps)로 변환하고 원본을 정리합니다."""
    if not src_audio.is_file():
        raise FileNotFoundError(f"분리된 음원 파일을 찾을 수 없습니다: {src_audio}")

    print(f"  [인코딩] {src_audio.name} -> {dst_ogg.name} 변환 중...", flush=True)
    ffmpeg_bin = _find_ffmpeg()
    if ffmpeg_bin:
        res = subprocess.run(
            [ffmpeg_bin, "-y", "-i", str(src_audio), "-c:a", "libvorbis", "-q:a", "8", str(dst_ogg)],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        if res.returncode == 0 and dst_ogg.is_file():
            src_audio.unlink(missing_ok=True)
            return
        raise RuntimeError(f"FFmpeg OGG 인코딩 실패: {res.stderr[-300:]}")

    data, sr = sf.read(str(src_audio), dtype="float32", always_2d=True)
    sf.write(str(dst_ogg), data, sr, format="OGG", subtype="VORBIS")
    src_audio.unlink(missing_ok=True)


def _prepare_demucs_input(source_audio: Path, work_dir: Path) -> tuple[Path, Path | None]:
    """MP3 스트림 오류(sphn) 및 ffmpeg 미설치 환경을 우회하기 위해 표준 PCM WAV로 변환합니다."""
    if source_audio.suffix.lower() == ".wav":
        return source_audio, None
    work_dir.mkdir(parents=True, exist_ok=True)
    wav_path = work_dir / f"{source_audio.stem}_input.wav"
    ffmpeg_bin = _find_ffmpeg()
    if ffmpeg_bin:
        res = subprocess.run(
            [ffmpeg_bin, "-y", "-i", str(source_audio), "-ac", "2", "-ar", "44100", "-c:a", "pcm_s16le", str(wav_path)],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        if res.returncode == 0 and wav_path.is_file():
            return wav_path, wav_path
    # ffmpeg가 없거나 실패하면 librosa + soundfile로 디코딩해 표준 WAV 생성
    audio_data, sr = librosa.load(str(source_audio), sr=44100, mono=False)
    if audio_data.ndim == 1:
        audio_data = audio_data[None, :]
    sf.write(str(wav_path), audio_data.T, int(sr), format="WAV", subtype="PCM_16")
    return wav_path, wav_path


def separate_stems(source_audio: Path, dest_dir: Path, progress_cb=None) -> tuple[Path, Path]:
    """Demucs로 보컬(vocals.ogg)과 반주(no_vocals.ogg)를 분리해 고음질 OGG로 저장합니다."""
    vocals_out = dest_dir / "vocals.ogg"
    inst_out = dest_dir / "no_vocals.ogg"

    legacy_vocals = dest_dir / "vocals.wav"
    legacy_inst = dest_dir / "no_vocals.wav"
    if vocals_out.is_file() and inst_out.is_file():
        print("  [분리] 기존 분리 음원(OGG) 재사용")
        if progress_cb:
            progress_cb(percent=100, stage="기존 분리 음원 재사용", elapsed="00:00", remaining="00:00")
        return vocals_out, inst_out
    if legacy_vocals.is_file() and legacy_inst.is_file():
        print("  [변환] 기존 WAV 음원을 고음질 OGG로 압축 변환 중...")
        _convert_to_high_quality_ogg(legacy_vocals, vocals_out)
        _convert_to_high_quality_ogg(legacy_inst, inst_out)
        if progress_cb:
            progress_cb(percent=100, stage="고음질 OGG 변환 완료", elapsed="00:00", remaining="00:00")
        return vocals_out, inst_out

    device = _detect_torch_device()
    print(f"  [분리] Demucs 보컬/반주 분리 실행 중... (장치: {device.upper()})")
    if progress_cb:
        progress_cb(
            percent=0,
            stage=f"보컬/반주 분리 준비 중 ({device.upper()})",
            elapsed="00:00",
            remaining="계산 중",
        )

    demucs_input, temp_wav = _prepare_demucs_input(source_audio, TEMP_STEM_ROOT)
    cmd = [
        sys.executable,
        "-m",
        "demucs",
        "--two-stems=vocals",
        "-d",
        device,
        "-o",
        str(TEMP_STEM_ROOT),
        str(demucs_input),
    ]
    env = os.environ.copy()
    _ensure_ffmpeg_on_path(env)
    env.setdefault("PYTHONUTF8", "1")
    env.setdefault("PYTHONIOENCODING", "utf-8")
    env.setdefault("HF_HOME", str(MODELS_DIR / "hf_cache"))
    env.setdefault("TORCH_HOME", str(MODELS_DIR / "torch_cache"))
    env.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
        bufsize=1,
        env=env,
    )

    recent_lines: list[str] = []
    buf = ""
    while True:
        ch = proc.stdout.read(1) if proc.stdout else ""
        if not ch and proc.poll() is not None:
            break
        if ch in ("\r", "\n"):
            line = buf.strip()
            buf = ""
            if line:
                print(line, flush=True)
                recent_lines.append(line)
                if len(recent_lines) > 12:
                    recent_lines.pop(0)
                m = DEMUCS_PROGRESS_RE.search(line)
                if m and progress_cb:
                    progress_cb(
                        percent=min(92, int(m.group(1))),
                        stage=f"보컬/반주 분리 중 ({device.upper()})",
                        elapsed=m.group(2),
                        remaining=m.group(3),
                    )
        else:
            buf += ch

    if proc.returncode != 0:
        detail = " | ".join(recent_lines[-4:]) if recent_lines else f"exit code {proc.returncode}"
        raise RuntimeError(f"Demucs 실행 실패: {detail}")

    if progress_cb:
        progress_cb(percent=93, stage="고음질 OGG 오디오 인코딩 중", elapsed="", remaining="")

    if temp_wav is not None:
        temp_wav.unlink(missing_ok=True)
    stem_folder = TEMP_STEM_ROOT / "htdemucs" / demucs_input.stem
    _convert_to_high_quality_ogg(stem_folder / "vocals.wav", vocals_out)
    _convert_to_high_quality_ogg(stem_folder / "no_vocals.wav", inst_out)
    shutil.rmtree(stem_folder, ignore_errors=True)
    return vocals_out, inst_out


def extract_album_art(audio_path: Path, dest_dir: Path) -> Path | None:
    """음원 파일 태그에서 앨범 아트를 추출해 cover.jpg 또는 cover.png로 저장합니다."""
    try:
        tag_obj = mutagen.File(str(audio_path))
    except Exception:
        return None
    if not tag_obj:
        return None

    art_bytes: bytes | None = None
    ext = ".jpg"

    # 1. FLAC / OGG pictures
    pics = getattr(tag_obj, "pictures", None)
    if pics:
        pic = pics[0]
        art_bytes = getattr(pic, "data", None)
        mime = (getattr(pic, "mime", "") or "").lower()
        if "png" in mime:
            ext = ".png"

    tags = getattr(tag_obj, "tags", None)
    if art_bytes is None and tags:
        # 2. ID3 APIC (MP3)
        for key in tags.keys():
            if key.startswith("APIC"): 
                frame = tags[key]
                data = getattr(frame, "data", None)
                if data:
                    art_bytes = bytes(data)
                    mime = (getattr(frame, "mime", "") or "").lower()
                    if "png" in mime:
                        ext = ".png"
                    break
        # 3. MP4/M4A covr
        if art_bytes is None and "covr" in tags:
            covr = tags["covr"]
            if covr:
                raw = bytes(covr[0])
                art_bytes = raw
                if raw.startswith(b"\x89PNG"):
                    ext = ".png"
        # 4. OGG/Vorbis metadata_block_picture
        if art_bytes is None and "metadata_block_picture" in tags:
            import base64
            from mutagen.flac import Picture
            try:
                raw_b64 = tags["metadata_block_picture"][0]
                pic = Picture(base64.b64decode(raw_b64))
                art_bytes = pic.data
                if "png" in (pic.mime or "").lower():
                    ext = ".png"
            except Exception:
                pass

    if not art_bytes:
        return None
    if art_bytes.startswith(b"\x89PNG"):
        ext = ".png"
    for old_cov in (dest_dir / "cover.jpg", dest_dir / "cover.png"):
        old_cov.unlink(missing_ok=True)
    out_path = dest_dir / f"cover{ext}"
    out_path.write_bytes(art_bytes)
    return out_path

def prepare_song(
    audio_path: Path,
    lyric_override: str = "",
    precision_sync: bool = False,
    progress_cb=None,
) -> None:
    """단일 음원을 전처리해 library/karaoke/<곡명>/에 저장합니다."""
    audio_path = audio_path.expanduser().resolve()
    song_slug = safe_item_name(audio_path.stem, fallback="song")
    target_dir = (KARAOKE_LIB_DIR / song_slug).resolve()
    target_dir.mkdir(parents=True, exist_ok=True)

    raw_backup = target_dir / f"original{audio_path.suffix.lower()}"
    if not raw_backup.exists() and audio_path != raw_backup.resolve():
        shutil.copy2(audio_path, raw_backup)

    print(f"\n▶ 노래 준비: {song_slug}")
    extract_album_art(audio_path, target_dir)
    vocals_audio, _ = separate_stems(audio_path, target_dir, progress_cb=progress_cb)

    if progress_cb:
        progress_cb(percent=96, stage="가사 싱크 추출 중", elapsed="", remaining="")

    lyric_file: Path | None = None
    if lyric_override:
        candidate = Path(lyric_override).expanduser().resolve()
        if candidate.is_file():
            lyric_file = candidate
    else:
        for ext in (".lrc", ".txt"):
            cand = audio_path.with_suffix(ext)
            if cand.is_file():
                lyric_file = cand
                break

    lines: list[LyricLine] = []
    lrclib_rec: dict | None = None
    if lyric_file:
        print(f"  [가사] 파일 읽기: {lyric_file.name}")
        raw_text = read_text_flexible(lyric_file)
        has_time = lyric_file.suffix.lower() == ".lrc" or any(
            LRC_LINE_RE.match(ln.strip()) for ln in raw_text.splitlines()
        )
        if has_time:
            lines = parse_lrc(raw_text)
        else:
            lines = forced_align_lyrics(vocals_audio, extract_plain_lines(raw_text))
    else:
        print("  [가사] 음원 태그에서 가사 확인 중...")
        mode, payload = extract_embedded_lyrics(audio_path)
        if mode == "synced":
            lines = payload  # type: ignore[assignment]
        elif mode == "unsynced":
            lines = forced_align_lyrics(vocals_audio, payload)  # type: ignore[arg-type]

    if not any(line.score_text for line in lines):
        print("  [가사] 로컬/내장 가사 없음 -> LRCLIB API에서 조회 중...")
        lrclib_rec = fetch_lrclib_record(audio_path)
        if lrclib_rec:
            if lrclib_rec.get("hasWordSync") and lrclib_rec.get("lyricsfile"):
                lines = _parse_lrclib_lyricsfile_words(str(lrclib_rec["lyricsfile"]))
            if not any(line.score_text for line in lines) and lrclib_rec.get("syncedLyrics"):
                lines = parse_lrc(str(lrclib_rec["syncedLyrics"]))
            elif not any(line.score_text for line in lines) and lrclib_rec.get("plainLyrics"):
                plain = extract_plain_lines(str(lrclib_rec["plainLyrics"]))
                if plain:
                    lines = forced_align_lyrics(vocals_audio, plain)
        if not any(line.score_text for line in lines):
            lines = fetch_kugou_krc_lines(audio_path)
        if not any(line.score_text for line in lines):
            lines = fetch_netease_lyrics(audio_path)
        if not any(line.score_text for line in lines):
            lines = fetch_qq_lyrics(audio_path)

    if precision_sync and any(line.score_text for line in lines) and not any(line.words for line in lines):
        if progress_cb:
            progress_cb(percent=98, stage="단어별 정밀 동기화 중", elapsed="", remaining="")
        if lrclib_rec is None and not lyric_file:
            lrclib_rec = fetch_lrclib_record(audio_path)
        lines = _enrich_lines_with_word_sync(audio_path, vocals_audio, lines, lrclib_rec=lrclib_rec)

    if not any(line.score_text for line in lines):
        print(f"  [경고] '{song_slug}' 가사를 찾지 못했습니다. --lyric 옵션으로 가사 파일을 지정하세요.")
        return

    lyrics_json = target_dir / "lyrics.json"
    lyrics_json.write_text(
        json.dumps([line.to_dict() for line in lines], ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    if progress_cb:
        progress_cb(percent=100, stage="전처리 완료", elapsed="", remaining="00:00")
    print(f"  [완료] {lyrics_json} 저장됨 ({len(lines)}소절)")


def main() -> int:
    parser = argparse.ArgumentParser(description="노래방 음원 분리 및 가사 싱크 도구")
    parser.add_argument("target", help="음원 파일 또는 음원 폴더 경로")
    parser.add_argument("--lyric", default="", help="단일 음원용 .lrc 또는 .txt 가사 경로")
    parser.add_argument("--precision", action="store_true", help="단어별 정밀 동기화 활성화")
    args = parser.parse_args()

    KARAOKE_LIB_DIR.mkdir(parents=True, exist_ok=True)
    target_path = Path(args.target).expanduser()

    if target_path.is_dir():
        candidates = sorted(
            p for p in target_path.iterdir()
            if p.is_file() and p.suffix.lower() in AUDIO_EXTS
        )
        print(f"총 {len(candidates)}개 음원 일괄 처리")
        for item in candidates:
            prepare_song(item)
        return 0

    if target_path.is_file():
        prepare_song(target_path, args.lyric, precision_sync=args.precision)
        return 0

    print("유효한 음원 파일 또는 폴더 경로가 아닙니다.", file=sys.stderr)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())