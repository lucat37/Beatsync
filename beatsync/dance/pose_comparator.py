import argparse
import csv
import math
import os
import sys
import time
from pathlib import Path

try:
    import numpy as np
except ImportError as error:
    raise SystemExit("NumPy가 없습니다. start_win.bat 또는 bash start.sh로 가상환경을 실행하세요.") from error


# ============================================================
# BeatSync - Same-Time Dance Comparison
#
# 두 영상의 같은 경과 시간끼리 직접 비교합니다.
# DTW를 사용하지 않으므로 01:25는 양쪽 모두 01:25와 비교합니다.
# 한쪽 영상이 먼저 끝나면 남은 시간은 유사도 0점으로 계산합니다.
# 기준 영상에서 관절 인식이 실패한 시각은 정답이 없으므로 '판정 보류'
# (총점에서 제외)하고, 분석 비율을 함께 출력합니다.
# TensorFlow / TensorFlow Hub / OpenCV는 필요하지 않습니다.
# ============================================================

KEYPOINT_NAMES = [
    "nose",
    "left_eye", "right_eye",
    "left_ear", "right_ear",
    "left_shoulder", "right_shoulder",
    "left_elbow", "right_elbow",
    "left_wrist", "right_wrist",
    "left_hip", "right_hip",
    "left_knee", "right_knee",
    "left_ankle", "right_ankle"
]

from beatsync.paths import BASE_DIR
DEFAULT_REFERENCE_CSV = BASE_DIR / "reference_keypoints.csv"

SCORE_THRESHOLD = 0.3
TARGET_FPS = 10.0
MIN_VALID_JOINTS = 6
ERROR_FOR_ZERO_SCORE = 1.0
SEGMENT_SECONDS = 5

# 관절별 중요도: 기존 설정 유지
JOINT_WEIGHTS = np.array([
    0.2,               # nose
    0.05, 0.05,        # eyes
    0.05, 0.05,        # ears
    1.2, 1.2,          # shoulders
    1.0, 1.0,          # elbows
    1.2, 1.2,          # wrists
    1.0, 1.0,          # hips
    1.0, 1.0,          # knees
    1.1, 1.1           # ankles
], dtype=np.float32)

# 기준 영상 인식 실패 시각을 총점에서 제외할지 여부 (False면 기존처럼 0점 처리)
EXCLUDE_UNRECOGNIZED_REFERENCE = True
# 분석 비율이 이 값보다 낮으면 결과 신뢰도 경고를 출력합니다.
MIN_ANALYZED_RATIO = 0.5

# 부위별 점수 계산에 사용할 관절 묶음 (KEYPOINT_NAMES 인덱스)
BODY_PARTS = {
    "왼팔": [5, 7, 9],
    "오른팔": [6, 8, 10],
    "몸통": [5, 6, 11, 12],
    "왼다리": [11, 13, 15],
    "오른다리": [12, 14, 16],
}

# 거울 모드 변환 시 서로 바꿀 좌/우 관절 인덱스
LEFT_RIGHT_PAIRS = [(1, 2), (3, 4), (5, 6), (7, 8), (9, 10), (11, 12), (13, 14), (15, 16)]


def resolve_keypoint_csv(path, role):
    """CSV 경로를 확인하고, 영상 경로라면 대응하는 *_keypoints.csv를 찾습니다."""
    path = Path(str(path).strip().strip('"')).expanduser()

    if path.suffix.lower() != ".csv":
        video_suffixes = {".mp4", ".avi", ".mov", ".mkv", ".wmv", ".m4v"}
        if path.suffix.lower() in video_suffixes:
            candidate = path.with_name(path.stem + "_keypoints.csv")
            if candidate.is_file():
                print(f"안내: {role} 영상 대신 관절 CSV를 사용합니다: {candidate.name}")
                path = candidate
            else:
                raise ValueError(
                    f"{role}에는 영상이 아니라 관절 CSV가 필요합니다.\n"
                    f"먼저 python test3.py로 분석해 다음 파일을 만드세요:\n{candidate}"
                )
        else:
            raise ValueError(f"{role} 파일은 .csv 형식이어야 합니다: {path.name}")

    if not path.is_file():
        raise FileNotFoundError(f"{role} CSV 파일을 찾을 수 없습니다: {path}")

    return path.resolve()


def load_csv(path, *, preserve_time_origin=False):
    """MoveNet CSV에서 시간, 관절 좌표, 신뢰도를 읽습니다."""
    path = resolve_keypoint_csv(path, "입력")
    times = []
    coordinates = []
    scores = []

    with open(path, "r", encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        fields = reader.fieldnames or []

        required = ["time_sec"]
        for name in KEYPOINT_NAMES:
            required.extend([name + "_x", name + "_y", name + "_score"])

        missing = [column for column in required if column not in fields]
        if missing:
            raise ValueError(
                f"{path.name} 파일에 필요한 열이 없습니다: {', '.join(missing[:8])}"
            )

        for row in reader:
            try:
                timestamp = float(row["time_sec"])
                if not math.isfinite(timestamp):
                    continue
            except (ValueError, TypeError):
                continue

            frame_coordinates = []
            frame_scores = []

            for name in KEYPOINT_NAMES:
                try:
                    x = float(row[name + "_x"])
                    y = float(row[name + "_y"])
                    score = float(row[name + "_score"])
                    if not (math.isfinite(x) and math.isfinite(y) and math.isfinite(score)):
                        raise ValueError
                except (ValueError, TypeError):
                    x, y, score = 0.0, 0.0, 0.0

                frame_coordinates.append([x, y])
                frame_scores.append(min(1.0, max(0.0, score)))

            times.append(timestamp)
            coordinates.append(frame_coordinates)
            scores.append(frame_scores)

    if len(times) < 2:
        raise ValueError(f"{path.name}: 유효한 프레임 데이터가 2개 미만입니다.")

    times = np.asarray(times, dtype=np.float64)
    coordinates = np.asarray(coordinates, dtype=np.float32)
    scores = np.asarray(scores, dtype=np.float32)

    order = np.argsort(times)
    times = times[order]
    coordinates = coordinates[order]
    scores = scores[order]

    # 중복된 시간값 제거
    unique_times, unique_indices = np.unique(times, return_index=True)
    if len(unique_times) < 2:
        raise ValueError(f"{path.name}: 서로 다른 시간값이 2개 이상 필요합니다.")
    times = unique_times
    coordinates = coordinates[unique_indices]
    scores = scores[unique_indices]

    # 두 영상 모두 각 영상의 시작 시점을 0초로 맞춥니다.
    if not preserve_time_origin:
        times = times - times[0]

    return times, coordinates, scores


def mirror_pose_data(data):
    """좌우 반전(거울 모드): x좌표를 뒤집고 왼쪽/오른쪽 관절을 서로 바꿉니다.

    기준 영상이 'Mirror Mode'로 좌우 반전되어 있고 사용자는 반전 없이
    촬영했다면, 사용자 데이터에 이 변환을 적용해야 같은 동작끼리 비교됩니다.
    """
    times, coordinates, scores = data
    coordinates = coordinates.copy()
    scores = scores.copy()
    coordinates[:, :, 0] = 1.0 - coordinates[:, :, 0]
    for left, right in LEFT_RIGHT_PAIRS:
        coordinates[:, [left, right]] = coordinates[:, [right, left]]
        scores[:, [left, right]] = scores[:, [right, left]]
    return times, coordinates, scores


def nearest_frame_indices(source_times, target_times):
    """공통 시간축의 각 시점에 가장 가까운 원본 프레임 인덱스를 찾습니다."""
    right = np.searchsorted(source_times, target_times, side="left")
    right = np.clip(right, 0, len(source_times) - 1)
    left = np.clip(right - 1, 0, len(source_times) - 1)

    use_right = (
        np.abs(source_times[right] - target_times)
        < np.abs(source_times[left] - target_times)
    )
    return np.where(use_right, right, left)


def build_same_time_data(ref_data, user_data, *, overlap_end=None):
    """두 CSV를 같은 0.1초 간격의 공통 시간축으로 맞춥니다.

    짧은 영상이 끝난 뒤에는 해당 영상의 관절 신뢰도를 0으로 채웁니다.
    따라서 긴 영상의 남은 구간은 상대 영상에 동작이 없는 것으로 점수 0 처리됩니다.
    """
    ref_times, ref_coords, ref_scores = ref_data
    user_times, user_coords, user_scores = user_data

    ref_duration = float(ref_times[-1])
    user_duration = float(user_times[-1])
    start = 0.0
    end = max(ref_duration, user_duration)
    if overlap_end is not None:
        start = max(float(ref_times[0]), float(user_times[0]))
        end = min(ref_duration, user_duration, overlap_end)
        if end <= start:
            raise ValueError("기준 안무와 녹화가 겹치는 구간이 없습니다.")
    interval = 1.0 / TARGET_FPS

    common_times = np.arange(start, end, interval, dtype=np.float64)
    if len(common_times) == 0:
        common_times = np.array([start], dtype=np.float64)

    # 마지막 시점도 분석에 포함합니다.
    if common_times[-1] < end - 1e-9:
        common_times = np.append(common_times, end)

    ref_present = common_times <= ref_duration + 0.0001
    user_present = common_times <= user_duration + 0.0001

    ref_indices = nearest_frame_indices(ref_times, common_times)
    user_indices = nearest_frame_indices(user_times, common_times)

    aligned_ref_coords = ref_coords[ref_indices].copy()
    aligned_ref_scores = ref_scores[ref_indices].copy()
    aligned_user_coords = user_coords[user_indices].copy()
    aligned_user_scores = user_scores[user_indices].copy()

    # 영상이 끝난 뒤의 구간은 실제 프레임이 없는 상태로 표시합니다.
    aligned_ref_scores[~ref_present] = 0.0
    aligned_user_scores[~user_present] = 0.0

    return (
        common_times,
        aligned_ref_coords,
        aligned_ref_scores,
        aligned_user_coords,
        aligned_user_scores,
        ref_present,
        user_present,
        ref_duration,
        user_duration
    )


def normalize_poses(coordinates, scores):
    """골반 중심 및 어깨-골반 길이 기준으로 각 프레임의 자세를 정규화합니다."""
    poses = np.zeros_like(coordinates, dtype=np.float32)
    confidence = scores.copy()

    for i in range(len(coordinates)):
        valid = (
            (confidence[i] >= SCORE_THRESHOLD)
            & np.isfinite(coordinates[i]).all(axis=1)
        )

        shoulder_indices = [idx for idx in (5, 6) if valid[idx]]
        hip_indices = [idx for idx in (11, 12) if valid[idx]]

        if not shoulder_indices or not hip_indices:
            confidence[i, :] = 0.0
            continue

        shoulder_center = np.mean(coordinates[i, shoulder_indices], axis=0)
        hip_center = np.mean(coordinates[i, hip_indices], axis=0)
        scale = float(np.linalg.norm(shoulder_center - hip_center))

        if scale < 0.0001:
            visible = coordinates[i, valid]
            if len(visible) >= 2:
                scale = float(np.linalg.norm(np.ptp(visible, axis=0)))

        if scale < 0.0001:
            confidence[i, :] = 0.0
            continue

        poses[i] = (coordinates[i] - hip_center) / scale
        poses[i, ~valid] = 0.0
        confidence[i, ~valid] = 0.0

    return poses, confidence


def calculate_same_time_scores(poses_a, poses_b, scores_a, scores_b):
    """동일한 시각에 해당하는 두 프레임의 관절 유사도를 계산합니다."""
    diff = poses_a - poses_b
    distance = np.sqrt(np.sum(diff * diff, axis=2))
    distance = np.minimum(distance, 2.0)

    valid = (
        (scores_a >= SCORE_THRESHOLD)
        & (scores_b >= SCORE_THRESHOLD)
    )

    weights = (
        JOINT_WEIGHTS[None, :]
        * np.minimum(scores_a, scores_b)
        * valid
    )

    weight_sum = np.sum(weights, axis=1)
    valid_count = np.sum(valid, axis=1)

    errors = np.ones(len(poses_a), dtype=np.float32)
    good = (weight_sum > 0) & (valid_count >= MIN_VALID_JOINTS)
    errors[good] = (
        np.sum(distance[good] * weights[good], axis=1)
        / weight_sum[good]
    )

    pose_similarity = 100.0 * np.clip(
        1.0 - errors / ERROR_FOR_ZERO_SCORE, 0.0, 1.0
    )

    # 프레임 간 관절 이동 벡터(속도) 비교: 기준이 움직이는데 가만히 서 있으면 감점
    motion_similarity = pose_similarity.copy()
    if len(poses_a) >= 2:
        vel_a = np.linalg.norm(poses_a[1:] - poses_a[:-1], axis=2)
        vel_b = np.linalg.norm(poses_b[1:] - poses_b[:-1], axis=2)
        both_valid = valid[1:] & valid[:-1]
        w_vel = JOINT_WEIGHTS[None, :] * both_valid
        w_vel_sum = np.sum(w_vel, axis=1)

        speed_a = np.zeros(len(poses_a) - 1, dtype=np.float32)
        speed_b = np.zeros(len(poses_a) - 1, dtype=np.float32)
        m_good = w_vel_sum > 0
        speed_a[m_good] = np.sum(vel_a[m_good] * w_vel[m_good], axis=1) / w_vel_sum[m_good]
        speed_b[m_good] = np.sum(vel_b[m_good] * w_vel[m_good], axis=1) / w_vel_sum[m_good]

        # 기준 댄서가 움직이는 구간(speed_a > 0.04)에서 사용자 움직임 비율 계산
        moving = m_good & (speed_a > 0.04)
        ratio = np.ones(len(poses_a) - 1, dtype=np.float32)
        ratio[moving] = np.clip(speed_b[moving] / np.maximum(speed_a[moving], 1e-4), 0.0, 1.2)
        # 움직임이 부족하면(예: 가만히 서 있음) 비율만큼 점수 하락
        motion_factor = np.where(ratio < 1.0, ratio, np.clip(2.0 - ratio, 0.6, 1.0))
        motion_similarity[1:] = pose_similarity[1:] * motion_factor
        motion_similarity[0] = motion_similarity[1]

    similarity = 0.55 * pose_similarity + 0.45 * motion_similarity
    return errors, similarity


def reference_recognized(ref_confidence):
    """기준 프레임이 채점 가능한지: 정규화 성공 + 유효 관절 MIN_VALID_JOINTS개 이상."""
    return np.sum(ref_confidence >= SCORE_THRESHOLD, axis=1) >= MIN_VALID_JOINTS


def calculate_part_scores(poses_a, poses_b, scores_a, scores_b, frame_mask):
    """부위별(왼팔/오른팔/몸통/왼다리/오른다리) 평균 유사도를 계산합니다.

    해당 부위에서 양쪽 모두 인식된 관절이 2개 이상인 프레임만 사용합니다.
    """
    diff = poses_a - poses_b
    distance = np.minimum(np.sqrt(np.sum(diff * diff, axis=2)), 2.0)
    valid = (scores_a >= SCORE_THRESHOLD) & (scores_b >= SCORE_THRESHOLD)
    weights = JOINT_WEIGHTS[None, :] * np.minimum(scores_a, scores_b) * valid

    part_scores = {}
    for part, indices in BODY_PARTS.items():
        w = weights[:, indices]
        w_sum = np.sum(w, axis=1)
        usable = frame_mask & (np.sum(valid[:, indices], axis=1) >= 2) & (w_sum > 0)
        if not np.any(usable):
            part_scores[part] = None
            continue
        err = np.sum(distance[usable][:, indices] * w[usable], axis=1) / w_sum[usable]
        sim = 100.0 * np.clip(1.0 - err / ERROR_FOR_ZERO_SCORE, 0.0, 1.0)
        part_scores[part] = round(float(np.mean(sim)), 2)
    return part_scores


def score_level(score):
    if score >= 90:
        return "매우 비슷함"
    if score >= 80:
        return "비슷함"
    if score >= 70:
        return "보통"
    if score >= 50:
        return "차이가 있음"
    return "많이 다름"


def format_clock(seconds):
    seconds = max(0, int(seconds))
    minutes, second = divmod(seconds, 60)
    return f"{minutes:02d}:{second:02d}"


def make_segment_summary(times, similarity, ref_present, user_present, scored=None):
    """고정된 동일 시간 구간으로 점수를 집계합니다. 누락된 영상 구간은 0점 포함.

    scored가 주어지면 scored=True인 시각만 평균에 사용하고,
    구간 안에 채점 가능한 시각이 하나도 없으면 '판정 보류'로 표시합니다.
    """
    if scored is None:
        scored = np.ones(len(times), dtype=bool)
    segments = []
    total_duration = float(times[-1]) if len(times) else 0.0
    segment_count = max(1, int(np.ceil(total_duration / SEGMENT_SECONDS)))

    for segment_index in range(segment_count):
        start = segment_index * SEGMENT_SECONDS
        end = min(start + SEGMENT_SECONDS, total_duration)
        if end <= start and segment_index > 0:
            continue

        # 마지막 구간만 끝 시각을 포함하여 5초 정각의 마지막 샘플도 빠뜨리지 않습니다.
        if segment_index == segment_count - 1:
            mask = (times >= start) & (times <= total_duration)
        else:
            mask = (times >= start) & (times < start + SEGMENT_SECONDS)
        if not np.any(mask):
            continue

        values = similarity[mask & scored]
        ref_count = int(np.sum(ref_present[mask]))
        user_count = int(np.sum(user_present[mask]))
        both_count = int(np.sum(ref_present[mask] & user_present[mask]))

        if len(values):
            average = round(float(np.mean(values)), 2)
            level = score_level(average)
            min_score = round(float(np.min(values)), 2)
            max_score = round(float(np.max(values)), 2)
        else:
            average, level, min_score, max_score = None, "판정 보류", None, None

        segments.append({
            "start_sec": int(start),
            "end_sec": round(float(end), 6),
            "average_score": average,
            "match_level": level,
            "min_score": min_score,
            "max_score": max_score,
            "sample_count": int(np.sum(mask)),
            "scored_count": int(len(values)),
            "reference_frames_present": ref_count,
            "user_frames_present": user_count,
            "both_frames_present": both_count
        })

    return segments


def save_results(output_folder, prefix, times, errors, similarity,
                 ref_present, user_present, segment_summary, scored=None):
    if scored is None:
        scored = np.ones(len(times), dtype=bool)
    output_folder = Path(output_folder)
    output_folder.mkdir(parents=True, exist_ok=True)

    timeline_path = output_folder / f"{prefix}_timeline.csv"
    segment_path = output_folder / f"{prefix}_segments.csv"

    with open(timeline_path, "w", newline="", encoding="utf-8-sig") as file:
        writer = csv.writer(file)
        writer.writerow([
            "time_sec",
            "reference_time_sec",
            "user_time_sec",
            "reference_frame_available",
            "user_frame_available",
            "pose_error",
            "similarity_score",
            "scored"
        ])

        for t, error, score, ref_ok, user_ok, is_scored in zip(
            times, errors, similarity, ref_present, user_present, scored
        ):
            writer.writerow([
                round(float(t), 3),
                round(float(t), 3) if ref_ok else "",
                round(float(t), 3) if user_ok else "",
                int(ref_ok),
                int(user_ok),
                round(float(error), 4),
                round(float(score), 2),
                int(is_scored)
            ])

    with open(segment_path, "w", newline="", encoding="utf-8-sig") as file:
        writer = csv.writer(file)
        writer.writerow([
            "same_start_sec", "same_end_sec", "average_score", "match_level",
            "min_score", "max_score", "sample_count",
            "reference_frames_present", "user_frames_present", "both_frames_present",
            "scored_count"
        ])
        for item in segment_summary:
            writer.writerow([
                item["start_sec"], item["end_sec"],
                "" if item["average_score"] is None else item["average_score"],
                item["match_level"],
                "" if item["min_score"] is None else item["min_score"],
                "" if item["max_score"] is None else item["max_score"],
                item["sample_count"], item["reference_frames_present"],
                item["user_frames_present"], item["both_frames_present"],
                item["scored_count"]
            ])

    return str(timeline_path), str(segment_path)


def compare_csv_files(reference_path, user_path, output_folder=None, mirror_user=False,
                      *, user_offset=0.0, overlap_end=None, preserve_time_origin=False):
    reference_path = resolve_keypoint_csv(reference_path, "기준 영상")
    user_path = resolve_keypoint_csv(user_path, "사용자 영상")

    if os.path.samefile(reference_path, user_path):
        raise ValueError("기준 CSV와 사용자 CSV가 같습니다. 서로 다른 영상의 CSV를 선택하세요.")

    start_time = time.perf_counter()
    print("\nCSV 데이터 읽는 중...")

    ref_data = load_csv(reference_path, preserve_time_origin=preserve_time_origin)
    user_data = load_csv(user_path, preserve_time_origin=preserve_time_origin)
    if mirror_user:
        print("거울 모드: 사용자 데이터를 좌우 반전하고 왼쪽/오른쪽 관절을 바꿉니다.")
        user_data = mirror_pose_data(user_data)
    ref_duration = float(ref_data[0][-1])
    user_duration = float(user_data[0][-1])
    if overlap_end is not None:
        user_times, user_coords, user_confidence = user_data
        user_data = (user_times + user_offset, user_coords, user_confidence)

    print(f"기준 영상 프레임: {len(ref_data[0]):,}개")
    print(f"사용자 영상 프레임: {len(user_data[0]):,}개")
    print(f"기준 영상 길이: {format_clock(ref_duration)} ({ref_duration:.2f}초)")
    print(f"사용자 영상 길이: {format_clock(user_duration)} ({user_duration:.2f}초)")

    print("\n같은 시간축으로 데이터 정렬 중... (DTW 시간 이동 없음)")
    (times, ref_coords, ref_scores, user_coords, user_scores,
     ref_present, user_present, _, _) = build_same_time_data(
        ref_data, user_data, overlap_end=overlap_end
    )

    print(f"공통 시간축 샘플: {len(times):,}개 ({TARGET_FPS:g} FPS)")
    print("\n관절 좌표 정규화 중...")
    ref_poses, ref_confidence = normalize_poses(ref_coords, ref_scores)
    user_poses, user_confidence = normalize_poses(user_coords, user_scores)

    print("\n같은 시각의 관절 비교 중...")
    errors, similarity = calculate_same_time_scores(
        ref_poses, user_poses, ref_confidence, user_confidence
    )

    # 영상이 존재하지 않는 시간은 해당 쪽 confidence=0이므로 이미 0점입니다.
    # 채점 대상(scored):
    #   - 한쪽 영상이 끝난 시각 → 포함 (0점)
    #   - 기준 영상에서 관절 인식 성공 → 포함 (사용자가 인식 안 되면 0점)
    #   - 두 영상 모두 있는데 기준 영상 인식 실패 → 판정 보류(제외)
    ref_ok = reference_recognized(ref_confidence)
    if overlap_end is not None:
        scored = ref_ok & reference_recognized(user_confidence)
    elif EXCLUDE_UNRECOGNIZED_REFERENCE:
        scored = ~(ref_present & user_present) | ref_ok
    else:
        scored = np.ones(len(times), dtype=bool)

    analyzed_ratio = float(np.mean(ref_ok[ref_present])) if np.any(ref_present) else 0.0
    user_recognition_mask = user_present if overlap_end is not None else scored
    user_ok_ratio = (float(np.mean(reference_recognized(user_confidence)[user_recognition_mask]))
                     if np.any(user_recognition_mask) else 0.0)
    final_score = float(np.mean(similarity[scored])) if np.any(scored) else None
    segment_summary = make_segment_summary(
        times, similarity, ref_present, user_present, scored
    )
    part_scores = calculate_part_scores(
        ref_poses, user_poses, ref_confidence, user_confidence, scored
    )

    prefix = reference_path.stem + "_vs_" + user_path.stem
    folder = Path(output_folder).resolve() if output_folder else user_path.parent
    timeline_path, segment_path = save_results(
        folder, prefix, times, errors, similarity,
        ref_present, user_present, segment_summary, scored
    )

    elapsed = time.perf_counter() - start_time
    duration_difference = abs(ref_duration - user_duration)

    print("\n" + "=" * 92)
    print("                         BeatSync 같은 시간 기준 춤 비교 결과")
    print("=" * 92)
    print("\n[영상 길이]")
    print(f"  기준 영상 : {format_clock(ref_duration)} ({ref_duration:.2f}초)")
    print(f"  사용자 영상: {format_clock(user_duration)} ({user_duration:.2f}초)")
    print(f"  길이 차이 : {format_clock(duration_difference)} ({duration_difference:.2f}초)")

    print("\n[최종 결과]")
    if final_score is None:
        print("  최종 춤 유사도 : 판정 보류 (채점 가능한 시각이 없습니다)")
        print("  평균 관절 오차 : 판정 보류")
    else:
        print(f"  최종 춤 유사도 : {final_score:6.2f} / 100점 ({score_level(final_score)})")
        print(f"  평균 관절 오차 : {float(np.mean(errors[scored])):.4f}")
    print(f"  비교 샘플 수   : {len(times):,}개 (채점 {int(np.sum(scored)):,}개 / 판정 보류 {int(np.sum(~scored)):,}개)")
    print(f"  분석 비율      : {analyzed_ratio * 100:5.1f}%  (기준 영상 관절 인식 성공 시각)")
    print(f"  사용자 인식률  : {user_ok_ratio * 100:5.1f}%")
    if analyzed_ratio < MIN_ANALYZED_RATIO:
        print("  주의: 분석 가능한 시각이 적습니다. 전신이 크게 보이는 기준 영상을 사용하세요.")
    if user_ok_ratio < MIN_ANALYZED_RATIO:
        print("  주의: 사용자 관절 인식이 자주 실패했습니다. 촬영 거리·조명·전신 노출을 확인하세요.")

    print("\n[부위별 유사도]")
    print("  ※ 해당 부위가 양쪽에서 인식된 시각만의 평균입니다. 최종 점수와 분모가 다릅니다.")
    for part, value in part_scores.items():
        if value is None:
            print(f"  {part:<5}: 판정 보류 (인식된 관절 부족)")
        else:
            bar = "#" * max(0, min(20, int(round(value / 5))))
            print(f"  {part:<5}: {value:6.2f}점 [{bar:<20}] {score_level(value)}")

    print("\n" + "-" * 92)
    print("[시간 구간별 춤 유사도]")
    print("양쪽 영상의 동일한 시간대를 직접 비교합니다. DTW로 시간을 이동시키지 않습니다.")
    print("-" * 92)
    print(f"{'기준 영상 구간':>16} | {'사용자 영상 구간':>16} | {'점수':>9} | {'유사도 그래프':<20} | 판정")
    print("-" * 92)

    for item in segment_summary:
        start = item["start_sec"]
        end = item["end_sec"]
        same_range = f"{format_clock(start)}~{format_clock(end)}"
        score = item["average_score"]
        availability_note = ""
        if item["reference_frames_present"] < item["sample_count"]:
            availability_note = " (기준 영상 종료)"
        elif item["user_frames_present"] < item["sample_count"]:
            availability_note = " (사용자 영상 종료)"

        if score is None:
            score_text = f"{'-':>8}  "
            bar = ""
        else:
            score_text = f"{score:8.2f}점"
            bar = "#" * max(0, min(20, int(round(score / 5))))

        print(
            f"{same_range:>16} | {same_range:>16} | "
            f"{score_text} | [{bar:<20}] | {item['match_level']}{availability_note}"
        )

    print("-" * 92)
    if overlap_end is None:
        print("※ 한쪽 영상이 먼저 끝난 뒤의 시간은 해당 구간을 0점으로 계산합니다.")
        print("※ 기준 영상에서 관절이 인식되지 않은 시각은 '판정 보류'로 총점에서 제외합니다.")
    else:
        print("※ 두 영상이 겹치고 양쪽 자세가 인식된 시각만 총점에 반영합니다.")
    print("※ 영상 속 춤이 멈추고 영상은 계속되는 경우, 해당 시각의 자세 차이로 점수가 계산됩니다.")

    rated_segments = [s for s in segment_summary if s["average_score"] is not None]
    if rated_segments:
        best = max(rated_segments, key=lambda x: x["average_score"])
        worst = min(rated_segments, key=lambda x: x["average_score"])
        print("\n[핵심 구간]")
        print(f"  가장 잘 맞은 구간 : {format_clock(best['start_sec'])}~{format_clock(best['end_sec'])} ({best['average_score']:.2f}점)")
        print(f"  가장 차이가 큰 구간: {format_clock(worst['start_sec'])}~{format_clock(worst['end_sec'])} ({worst['average_score']:.2f}점)")

    print("\n[저장된 결과 파일]")
    print(f"  시간별 비교 CSV: {timeline_path}")
    print(f"  구간별 요약 CSV: {segment_path}")
    print(f"  분석 소요 시간  : {elapsed:.2f}초")
    print("=" * 92)
    print("분석이 완료되었습니다.")

    return {
        "score": round(final_score, 2) if final_score is not None else None,
        "comparison_start": float(times[0]),
        "comparison_end": float(times[-1]),
        "scored_ratio": float(np.mean(scored)),
        "analyzed_ratio": round(analyzed_ratio, 4),
        "user_recognized_ratio": round(user_ok_ratio, 4),
        "part_scores": part_scores,
        "segment_summary": segment_summary,
        "timeline_csv": timeline_path,
        "segments_csv": segment_path,
        "elapsed_seconds": round(elapsed, 2)
    }


def select_csv_files():
    try:
        import tkinter as tk
        from tkinter import filedialog

        root = tk.Tk()
        root.withdraw()
        root.update()

        reference_path = filedialog.askopenfilename(
            title="기준 춤 CSV 선택",
            filetypes=[("CSV files", "*.csv"), ("All files", "*.*")]
        )
        if not reference_path:
            root.destroy()
            return None, None

        user_path = filedialog.askopenfilename(
            title="사용자 춤 CSV 선택",
            filetypes=[("CSV files", "*.csv"), ("All files", "*.*")]
        )
        root.destroy()
        if not user_path:
            return None, None

        return reference_path, user_path
    except Exception:
        return None, None


def main():
    parser = argparse.ArgumentParser(
        description="두 MoveNet CSV의 같은 시각을 직접 비교합니다."
    )
    parser.add_argument(
        "csv_files", nargs="*",
        help="CSV 경로 2개(기준 사용자) 또는 사용자 CSV 경로 1개"
    )
    parser.add_argument(
        "--reference", default=str(DEFAULT_REFERENCE_CSV),
        help="사용자 CSV 하나만 전달할 때 사용할 기준 CSV 경로"
    )
    parser.add_argument(
        "--mirror", action="store_true",
        help="기준 영상이 거울 모드(좌우 반전)일 때 사용자 데이터를 좌우 반전해서 비교"
    )
    parser.add_argument("--output-dir", help="결과 CSV 저장 폴더 (기본: 사용자 CSV 옆)")
    parser.add_argument("--gui", action="store_true", help="데스크톱 환경에서 CSV 선택 창 사용; python3-tk 필요")
    args = parser.parse_args()

    try:
        if len(args.csv_files) == 2:
            reference_path, user_path = args.csv_files
        elif len(args.csv_files) == 1:
            reference_path = args.reference
            user_path = args.csv_files[0]
        elif len(args.csv_files) == 0 and args.gui:
            reference_path, user_path = select_csv_files()
            if not reference_path or not user_path:
                print("파일 선택 창을 열 수 없습니다.")
                print("사용법: python test2.py 기준.csv 사용자.csv")
                return 1
        elif len(args.csv_files) == 0:
            parser.print_help()
            return 2
        else:
            parser.error("CSV 경로는 1개 또는 2개를 입력하세요.")

        compare_csv_files(reference_path, user_path, output_folder=args.output_dir, mirror_user=args.mirror)
        return 0

    except KeyboardInterrupt:
        print("\n사용자가 중단했습니다.")
        return 130
    except Exception as error:
        print(f"\n분석 중 오류가 발생했습니다: {error}")
        return 1


if __name__ == "__main__":
    sys.exit(main())
