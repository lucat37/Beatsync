"""Suggest matching *observed* dance passages without audio. Independent of grading."""

import math
from pathlib import Path

import cv2
import numpy as np
from beatsync.dance.pose_comparator import (calculate_same_time_scores, load_csv, mirror_pose_data,
                             nearest_frame_indices, normalize_poses, reference_recognized)


# Four observations per second give 0.25 s candidates. The user can fine-tune
# the selected passage in the video preview. Cap both decoding and inference.
SAMPLE_FPS = 4
SCAN_SECONDS = 150
MIN_FRAMES = 12
FROM = np.array([5, 6, 7, 8, 5, 6, 11, 12, 13, 14, 11, 12])
TO = np.array([7, 8, 9, 10, 9, 10, 13, 14, 15, 16, 15, 16])
SWAP = np.array([1, 0, 3, 2, 5, 4, 7, 6, 9, 8, 11, 10])


def _read_track(path, model):
    cap = cv2.VideoCapture(str(Path(path)))
    try:
        fps = cap.get(cv2.CAP_PROP_FPS)
        if not cap.isOpened() or not math.isfinite(fps) or fps <= 0:
            raise ValueError("영상을 열거나 프레임 속도를 읽을 수 없어요. 재생 가능한 MP4 파일을 선택해 주세요.")
        # A separate tracker per file prevents crop history leaking across clips.
        predictor = model.tracker() if hasattr(model, "tracker") else model
        poses = []
        frame_number = 0
        next_index = 0
        aspect = 1.
        while next_index < SCAN_SECONDS * SAMPLE_FPS and cap.grab():
            if frame_number >= round(next_index * fps / SAMPLE_FPS):
                ok, frame = cap.retrieve()
                if not ok:
                    break
                aspect = frame.shape[1] / frame.shape[0]
                pose = predictor.predict(frame)
                # Some videos have a frame rate lower than our sampling grid.
                while (next_index < SCAN_SECONDS * SAMPLE_FPS and
                       frame_number >= round(next_index * fps / SAMPLE_FPS)):
                    poses.append(pose)
                    next_index += 1
            frame_number += 1
        return _features(poses, aspect)
    finally:
        cap.release()


def _features(poses, aspect):
    if not len(poses):
        return (np.empty((0, len(FROM), 2)), np.empty((0, len(FROM)), bool),
                np.empty((0, 17, 2)), np.empty((0, 17)))
    points = np.asarray(poses, dtype=np.float32)
    xy = points[:, :, :2]
    visible = (np.isfinite(points).all(axis=-1) & (points[:, :, 2] >= .30) &
               ((xy >= 0) & (xy <= 1)).all(axis=-1))
    xy = np.where(visible[:, :, None], xy * np.array([aspect, 1.], np.float32), 0)
    # Directed limb vectors are translation invariant. Divide by a reliable body
    # scale and soften extreme foreshortening. Allow one visible side of the torso.
    valid_spines = visible[:, [5, 6]] & visible[:, [11, 12]]
    spines = np.linalg.norm(xy[:, [5, 6]] - xy[:, [11, 12]], axis=-1)
    scale = np.sum(spines * valid_spines, axis=1) / np.maximum(1, valid_spines.sum(axis=1))
    valid = visible[:, FROM] & visible[:, TO] & (scale[:, None] >= .035)
    limbs = (xy[:, TO] - xy[:, FROM]) / np.maximum(scale, .035)[:, None, None]
    lengths = np.linalg.norm(limbs, axis=-1)
    valid &= (lengths > .06) & (lengths < 3.4)
    limbs /= np.maximum(.65, lengths)[:, :, None]
    normalized, confidence = normalize_poses(points[:, :, :2], np.where(visible, points[:, :, 2], 0))
    return np.ascontiguousarray(limbs, dtype=np.float32), valid, normalized, confidence


def _range_sums(values, width):
    sums = np.concatenate(([0.], np.cumsum(values, dtype=np.float64)))
    return sums[width:] - sums[:-width]


def _offset_candidates(ref, player):
    """Score fixed-offset local windows. Keep only the strongest observed match per offset."""
    ra, rm, rpose, rconf = ref
    pa, pm, ppose, pconf = player
    found = []
    # A 0.5 s finite difference is less sensitive to tracking jitter than adjacent frames.
    step = 2
    for offset in range(-len(pa) + MIN_FRAMES, len(ra) - MIN_FRAMES + 1):
        r, p = max(offset, 0), max(-offset, 0)
        n = min(len(ra) - r, len(pa) - p)
        a, b = ra[r:r+n], pa[p:p+n]
        valid = rm[r:r+n] & pm[p:p+n]
        good = valid.sum(axis=1) >= 5
        if np.count_nonzero(good) < MIN_FRAMES * .72:
            continue
        distance = np.linalg.norm(a-b, axis=-1)
        shape = (np.minimum(distance, 1.4) * valid).sum(axis=1) / np.maximum(valid.sum(axis=1), 1)
        dv_a, dv_b = a[step:] - a[:-step], b[step:] - b[:-step]
        both = valid[step:] & valid[:-step] & good[step:, None] & good[:-step, None]
        ea = np.sum(dv_a * dv_a, axis=-1)
        eb = np.sum(dv_b * dv_b, axis=-1)
        # Discount sub-jitter and restrict the influence of a single tracker flip.
        moving = both & (np.maximum(ea, eb) >= .025)
        norm = np.maximum(1., np.sqrt(np.maximum(ea, eb) / 1.8))
        weights = moving / (norm * norm)
        power_a = (ea * weights).sum(axis=1)
        power_b = (eb * weights).sum(axis=1)
        cross = (np.sum(dv_a * dv_b, axis=-1) * weights).sum(axis=1)
        # Require both dancers to move over multiple instants, not just matching a static pose.
        active = (power_a >= .10) & (power_b >= .10)
        best = None
        support = None
        _, posture = calculate_same_time_scores(rpose[r:r+n], ppose[p:p+n], rconf[r:r+n], pconf[p:p+n])
        for width in (12, 20, 32, 48):
            if n < width:
                continue
            covered = _range_sums(good, width)
            shape_error = _range_sums(shape * good, width) / np.maximum(covered, 1)
            delta_width = width - step
            energy_a = _range_sums(power_a, delta_width)
            energy_b = _range_sums(power_b, delta_width)
            correlation = _range_sums(cross, delta_width) / np.sqrt(np.maximum(1.e-8, energy_a * energy_b))
            active_count = _range_sums(active, delta_width)
            use = ((covered >= .78 * width) & (active_count >= .45 * delta_width) &
                   (np.minimum(energy_a, energy_b) >= delta_width * .36) &
                   (shape_error <= .52) & (correlation >= .50))
            if width == MIN_FRAMES:
                # A little tolerance near the ends of a high-quality passage; an edit,
                # unrelated intro or prolonged loss of tracking breaks its support.
                support = ((covered >= .75 * width) & (active_count >= .30 * delta_width) &
                           (shape_error <= .54) & (correlation >= .39))
            mean_posture = _range_sums(posture * good, width) / np.maximum(covered, 1) / 100.
            scores = (.40 * correlation + .22 * (1 - shape_error) + .38 * mean_posture +
                      .045 * np.log2(width / MIN_FRAMES) + .025 * active_count / delta_width)
            scores[~use] = -np.inf
            idx = int(np.argmax(scores))
            if use[idx] and (best is None or scores[idx] > best[0]):
                best = (float(scores[idx]), idx, width)
        if best is not None:
            quality, start, width = best
            stop = start + width
            while start > 0 and support[start - 1]:
                start -= 1
            while stop < n and support[stop - MIN_FRAMES + 1]:
                stop += 1
            confirmed = np.flatnonzero(active[start:stop-step] & (shape[start+step:stop] <= .68))
            if len(confirmed) < 2:
                continue
            # Anchor on observed motion. Do not extrapolate into unobserved footage.
            first = start + int(confirmed[0])
            last = start + int(confirmed[-1]) + step
            if last - first >= 2 * SAMPLE_FPS:
                scored = reference_recognized(rconf[r+first:r+last+1])
                section = posture[first:last+1][scored]
                estimate = float(section.mean()) if section.size else 0.
                quality += .05 * np.log2((last - first) / MIN_FRAMES + 1) + .12 * estimate / 100.
                # Searching many offsets can turn a few coincidentally similar beats
                # into the best of a set of poor matches. Offer no candidate in that case.
                if quality >= .86:
                    found.append((quality, r + first, p + first, last - first, estimate))
    return found


def _rank_tracks(reference, player, mirror=None):
    if min(len(reference[0]), len(player[0])) < MIN_FRAMES:
        return []
    found = []
    if mirror is not True:
        found.extend((*row, False) for row in _offset_candidates(reference, player))
    if mirror is not False:
        other = player[0][:, SWAP].copy()
        other[:, :, 0] *= -1
        # Coordinates are already hip-centered, so x reflection is just negation.
        _, mirrored, conf = mirror_pose_data((None, player[2], player[3]))
        mirrored[:, :, 0] -= 1.
        reflected = other, player[1][:, SWAP], mirrored, conf
        found.extend((*row, True) for row in _offset_candidates(reference, reflected))
    if not found:
        return []
    chosen = []
    for quality, r, p, duration, estimate, reflected in sorted(found, reverse=True):
        if chosen and quality < chosen[0][0] - .14:
            break
        if any(abs((r-p) - (row[1]-row[2])) < 1.25 * SAMPLE_FPS for row in chosen):
            continue
        chosen.append((quality, r, p, duration, estimate, reflected))
        if len(chosen) == 3:
            break
    return [{"reference_start": r/SAMPLE_FPS, "player_start": p/SAMPLE_FPS,
             "duration": duration/SAMPLE_FPS, "mirror": reflected, "estimated_score": round(estimate, 1)}
            for _, r, p, duration, estimate, reflected in chosen]


def find_pose_candidates(ref_path, player_path, model, mirror=None):
    """Scan at most the first 150 seconds per file and suggest up to 3 matching passages."""
    return _rank_tracks(_read_track(ref_path, model), _read_track(player_path, model), mirror)


def _sample_csv(data, aspect, start=0.):
    times, xy, conf = data
    count = min(math.floor((times[-1] - start) * SAMPLE_FPS) + 1, SCAN_SECONDS * SAMPLE_FPS)
    grid = start + np.arange(count, dtype=np.float64) / SAMPLE_FPS
    rows = nearest_frame_indices(times, grid)
    scores = conf[rows].copy()
    # The ordinary cached track contains observations at 15 Hz. A long gap in
    # externally supplied data cannot be turned into repeated, fictitious poses.
    scores[np.abs(times[rows] - grid) > .15] = 0
    return _features(np.concatenate([xy[rows], scores[:, :, None]], axis=-1), aspect)


def _windows(data, aspect):
    start = 0
    while True:
        yield start, _sample_csv(data, aspect, start)
        if data[0][-1] <= start + SCAN_SECONDS:
            break
        start += SCAN_SECONDS - 20   # Keep phrases straddling a window boundary.


def _sketch(window):
    limbs, valid = window[:2]
    # Three successive silhouettes distinguish the sign and order of the motion.
    indices = np.arange(0, len(limbs) - 2 * SAMPLE_FPS, 2 * SAMPLE_FPS)
    indices = indices[:, None] + np.arange(3)[None, :] * SAMPLE_FPS
    observed = valid[indices]
    keep = (observed.sum(axis=2) >= 6).all(axis=1)
    return np.where(observed[keep, :, :, None], limbs[indices[keep]], 0.).astype(np.float32)


def _window_distance(a, b):
    if not len(a) or not len(b):
        return float("inf")
    a = a.reshape(len(a), -1)
    b = b.reshape(len(b), -1)
    # Several similar short sequences are better evidence than one shared pose.
    d = np.maximum(0., (a*a).sum(axis=1)[:, None] + (b*b).sum(axis=1) - 2 * (a @ b.T))
    values = d.min(axis=0 if len(b) < len(a) else 1)
    k = min(4, len(values))
    return float(np.partition(values, k - 1)[:k].mean())


def _refine_start(candidate, reference, player):
    """Use the ordinary score formula at 10 Hz to resolve sub-sample timing nearby."""
    rt, rxy, rc = reference
    pt, pxy, pc = mirror_pose_data(player) if candidate["mirror"] else player
    start, other, duration = (candidate[key] for key in ("reference_start", "player_start", "duration"))
    grid = np.arange(0, duration - 1.e-6, .1)
    best, best_start, best_ref = -1., other, start
    ref_trials = {}
    # Prefer the original offset in a tie, then the smallest fine adjustment.
    for adjustment in (0., -.05, .05, -.10, .10, -.15, .15, -.20, .20):
        desired = other + adjustment
        trial = max(0., min(desired, pt[-1] - duration))
        ref_start = start + (trial - desired)
        if ref_start < -1.e-6 or ref_start + duration > rt[-1] + 1.e-5:
            continue
        ref_start = max(0., ref_start)
        if ref_start not in ref_trials:
            ridx = nearest_frame_indices(rt, grid + ref_start)
            rp, rs = normalize_poses(rxy[ridx], rc[ridx])
            rs[np.abs(rt[ridx] - grid - ref_start) > .15] = 0
            ref_trials[ref_start] = (rp, rs, reference_recognized(rs))
        rp, rs, ref_ok = ref_trials[ref_start]
        pidx = nearest_frame_indices(pt, grid + trial)
        pp, ps = normalize_poses(pxy[pidx], pc[pidx])
        ps[np.abs(pt[pidx] - grid - trial) > .15] = 0
        _, score = calculate_same_time_scores(rp, pp, rs, ps)
        if ref_ok.any():
            mean = float(score[ref_ok].mean())
            if mean > best + 1.e-4:
                best, best_start, best_ref = mean, trial, ref_start
    if best >= 0:
        candidate["reference_start"] = round(best_ref, 2)
        candidate["player_start"] = round(best_start, 2)
        candidate["estimated_score"] = round(best, 1)
    return candidate


def find_pose_candidates_from_csv(ref_csv, player_csv, mirror=None, *, reference_aspect=1., player_aspect=1.):
    """Search cached observations; optional source aspect ratios improve comparisons across devices."""
    reference, player = load_csv(ref_csv), load_csv(player_csv)
    refs = list(_windows(reference, reference_aspect))
    players = list(_windows(player, player_aspect))
    pairs = [(i,j) for i in range(len(refs)) for j in range(len(players))]
    if len(pairs) > 9:
        a = [_sketch(w) for _, w in refs]
        b = [_sketch(w) for _, w in players]
        reflected = [x[:, :, SWAP] * np.array([-1., 1.], dtype=np.float32) for x in b]
        def coarse(pair):
            i,j = pair
            values = []
            if mirror is not True:
                values.append(_window_distance(a[i], b[j]))
            if mirror is not False:
                values.append(_window_distance(a[i], reflected[j]))
            return min(values)
        pairs = sorted(pairs, key=coarse)[:9]
    found = []
    for i,j in pairs:
        start_a, a = refs[i]
        start_b, b = players[j]
        for item in _rank_tracks(a, b, mirror):
            item["reference_start"] += start_a
            item["player_start"] += start_b
            found.append(_refine_start(item, reference, player))
    if len(pairs) == 1:
        return found
    selected = []
    for item in sorted(found, key=lambda x: x["estimated_score"] + 2 * math.log1p(x["duration"]), reverse=True):
        if any(abs(row["reference_start"] - item["reference_start"]) < 2 and
               abs(row["player_start"] - item["player_start"]) < 2 for row in selected):
            continue
        selected.append(item)
        if len(selected) == 3:
            break
    return selected
