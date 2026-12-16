"""Find a single start offset from shared music; never warp the dance timeline."""
import os
import shutil
import subprocess

import numpy as np


RATE = 8000
HOP = 160       # One envelope sample per 20 ms.
WINDOW = 512
SCAN_SECONDS = 90
MAX_LAG = 30 * RATE // HOP
MIN_PAIRS = 5 * RATE // HOP


def read_audio(path):
    executable = shutil.which("ffmpeg")
    if not executable:
        try:
            import imageio_ffmpeg
            executable = imageio_ffmpeg.get_ffmpeg_exe()
        except (ImportError, RuntimeError) as error:
            raise ValueError("음악 맞추기에는 FFmpeg가 필요해요. 동작을 보고 시작점을 선택할 수도 있어요.") from error
    result = subprocess.run(
        [executable, "-nostdin", "-loglevel", "error", "-threads", "1", "-i", os.fspath(path),
         "-map", "0:a:0", "-vn", "-t", str(SCAN_SECONDS), "-ac", "1", "-ar", str(RATE),
         "-f", "s16le", "pipe:1"],
        stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, timeout=60,
    )
    if result.returncode or not result.stdout:
        raise ValueError("두 영상에 공통 음악이 들리는지 확인해 주세요. 소리가 없으면 같은 동작을 직접 고르면 돼요.")
    return np.frombuffer(result.stdout, dtype="<i2").astype(np.float32) / 32768


def music_features(audio):
    if len(audio) < MIN_PAIRS * HOP + WINDOW:
        raise ValueError("음악을 비교하려면 양쪽에 5초 넘는 소리가 필요해요.")
    windows = np.lib.stride_tricks.sliding_window_view(audio, WINDOW)[::HOP]
    power = np.abs(np.fft.rfft(windows * np.hanning(WINDOW), axis=1)) ** 2
    edges = [4, 8, 16, 28, 45, 72, 112, 166, 250]
    bands = np.column_stack([power[:, lo:hi].mean(axis=1) for lo, hi in zip(edges, edges[1:])])
    if np.max(bands) < 1e-7:
        raise ValueError("음악이 거의 들리지 않아요. 두 화면에서 같은 동작을 직접 선택해 주세요.")
    # Local spectral changes survive volume / microphone differences and discount silence.
    levels = np.log1p(bands / np.maximum(np.percentile(bands, 75, axis=0) * .02, 1e-7))
    onset = np.maximum(levels[2:] - levels[:-2], 0)
    return (onset / np.maximum(onset.std(axis=0), .1)).astype(np.float32)


def suggest_offset(reference, player):
    ref, usr = music_features(reference), music_features(player)
    nfft = 1 << (len(ref) + len(usr) - 2).bit_length()
    crossed = np.fft.rfft(usr, n=nfft, axis=0) * np.fft.rfft(ref, n=nfft, axis=0).conj()
    dots = np.fft.irfft(crossed.sum(axis=1), n=nfft)
    ref_power = np.r_[0., np.cumsum(np.sum(ref * ref, axis=1), dtype=np.float64)]
    usr_power = np.r_[0., np.cumsum(np.sum(usr * usr, axis=1), dtype=np.float64)]
    lags = np.arange(-min(MAX_LAG, len(ref) - MIN_PAIRS), min(MAX_LAG, len(usr) - MIN_PAIRS) + 1)
    if not len(lags):
        raise ValueError("두 영상에서 비교할 음악 구간이 짧아요. 같은 동작을 직접 선택해 주세요.")
    a, b = np.maximum(-lags, 0), np.maximum(lags, 0)
    count = np.minimum(len(ref) - a, len(usr) - b)
    norm = np.sqrt((ref_power[a + count] - ref_power[a]) * (usr_power[b + count] - usr_power[b]))
    score = dots[lags % nfft] / np.maximum(norm, 1e-8)
    best = int(np.argmax(score))
    lag = int(lags[best])
    others = score[np.abs(lags - lag) > 12]  # A peak more than 0.24s away is a competing start.
    if score[best] < .45 or (others.size and score[best] - float(others.max()) < .075):
        raise ValueError("같은 음악 위치를 한 곳으로 좁히기 어려워요. 손을 올리는 순간처럼 뚜렷한 동작을 직접 선택해 주세요.")
    seconds = round(lag * HOP / RATE, 2)
    return {"reference_start": max(0., -seconds), "player_start": max(0., seconds)}
