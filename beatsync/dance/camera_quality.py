"""Camera-only display evidence. Coordinates and confidences used for scoring stay raw."""

from pathlib import Path

import cv2
import numpy as np


def _cascade():
    classifier = getattr(cv2, "CascadeClassifier", None)
    if classifier is None:
        # Some OpenCV builds omit objdetect. MoveNet body tracking still works.
        return None
    from beatsync.paths import MODELS_DIR
    roots = (MODELS_DIR,
             getattr(getattr(cv2, "data", None), "haarcascades", ""),
             "/usr/share/opencv4/haarcascades", "/usr/share/opencv/haarcascades")
    for root in roots:
        if root:
            path = Path(root) / "haarcascade_frontalface_default.xml"
            if path.is_file():
                try:
                    detector = classifier(str(path))
                except (cv2.error, SystemError):
                    continue
                if not detector.empty():
                    return detector
    return None


def _face_box(xy, strong, aspect):
    """Corroborate the nose with a pair of eyes or ears; xy uses image-height units."""
    if not strong[0]:
        return None
    for a, b, scale in ((1, 2, 2.5), (3, 4, 1.05)):
        if not (strong[a] and strong[b]):
            continue
        span = np.linalg.norm(xy[a] - xy[b])
        middle = (xy[a] + xy[b]) / 2
        if not 0.012 <= span <= 0.8 or np.linalg.norm(xy[0] - middle) > 1.3 * span:
            continue
        width = min(span * scale, aspect)
        height = min(width * 1.22, 1.0)
        cx, cy = (xy[0] + middle) / 2
        return [float(cx / aspect), float(cy), float(width / aspect), float(height)]
    return None


def _body(points, aspect):
    xy = points[:, :2] * [aspect, 1.0]
    inside = (np.isfinite(points).all(axis=1)
              & ((points[:, :2] >= 0) & (points[:, :2] <= 1)).all(axis=1))
    strong = inside & (points[:, 2] >= 0.28)
    possible = inside & (points[:, 2] >= 0.20)
    face = _face_box(xy, strong, aspect)
    mask = np.zeros(17, dtype=bool)

    def distance(a, b):
        return np.linalg.norm(xy[a] - xy[b])

    def connected(a, b, low, high, confident=strong):
        return confident[a] and confident[b] and low <= distance(a, b) <= high

    # 정면/후면은 어깨 쌍(pair), 측면(옆모습)은 어깨-골반 척추 길이로 스케일 산출
    has_both_shoulders = strong[5] and strong[6]
    span = distance(5, 6) if has_both_shoulders else 0.0
    pair = 0.015 <= span <= 1.30

    supports = [(5, 11), (6, 12)]
    hips = [connected(s, h, 0.06, 1.15, possible) for s, h in supports]
    elbows = [connected(s, e, 0.04, 1.85 * max(span, 0.15), possible) for s, e in ((5, 7), (6, 8))]

    head_support = []
    if face:
        face_width = face[2] * aspect
        head_support = [s for s in (5, 6) if connected(0, s, 0.25 * face_width, 3.6 * face_width, possible)]

    # 정면·후면·측면 중 하나라도 유효한 몸통 구조가 잡히면 인체로 인정
    credible = (any(hips) or (pair and any(elbows)) or bool(head_support))
    if not credible:
        return "face" if face else "searching", face, mask.tolist()

    for s in (5, 6):
        if strong[s] or hips[s - 5] or s in head_support:
            mask[s] = True

    torso_lengths = [distance(s, h) for s, h in supports if hips[s - 5]]
    if torso_lengths:
        scale = max(span, float(np.mean(torso_lengths)) * 0.65, 0.08)
    elif pair:
        scale = span
    else:
        scale = max((face[2] * aspect * 2.0) if face else 0.15, 0.08)

    if face and head_support:
        center = np.array([face[0] * aspect, face[1]])
        mask[:5] = possible[:5] & (np.linalg.norm(xy[:5] - center, axis=1) < face[2] * aspect)
    else:
        face = None
        shoulders = [s for s in (5, 6) if mask[s]]
        if strong[0] and shoulders:
            head_distance = np.linalg.norm(xy[0] - xy[shoulders].mean(axis=0))
            if 0.05 * scale < head_distance < 1.8 * scale:
                mask[:5] = possible[:5] & (np.linalg.norm(xy[:5] - xy[0], axis=1) < 0.9 * scale)

    legs = []
    for s, e, w, h, k, a in ((5, 7, 9, 11, 13, 15), (6, 8, 10, 12, 14, 16)):
        mask[e] = mask[s] and connected(s, e, 0.03 * scale, 2.2 * scale, possible)
        mask[w] = mask[e] and connected(e, w, 0.03 * scale, 2.1 * scale, possible)
        mask[h] = hips[s - 5]
        torso = distance(s, h) if mask[h] else scale * 1.4
        mask[k] = mask[h] and connected(h, k, 0.04 * torso, 1.9 * torso, possible)
        mask[a] = mask[k] and connected(k, a, 0.04 * torso, 1.9 * torso, possible)
        legs.append(mask[h] and possible[a] and 0.06 * torso <= distance(h, a) <= 3.4 * torso)

    return ("body" if any(legs) else "partial"), face, mask.tolist()


class CameraObserver:
    def __init__(self):
        self.detector = _cascade()
        self.reset()

    def reset(self):
        self.next_scan = -float("inf")
        self.face = None
        self.last_face = -float("inf")

    def inspect(self, frame, points, captured):
        height, width = frame.shape[:2]
        tracking, face, mask = _body(points, width / height)
        if tracking in {"searching", "partial"} and face is None and self.detector is not None:
            # Close faces often yield no MoveNet body. Search a small grayscale
            # image at most three times a second, keeping full-frame coordinates.
            if captured >= self.next_scan:
                self.next_scan = captured + 0.35
                factor = min(1.0, 288 / max(width, height))
                size = (max(1, round(width * factor)), max(1, round(height * factor)))
                small = cv2.resize(frame, size, interpolation=cv2.INTER_AREA)
                gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
                try:
                    boxes = self.detector.detectMultiScale(gray, scaleFactor=1.15,
                                                           minNeighbors=5, minSize=(24, 24))
                except cv2.error:
                    # The face box is optional; keep the observed MoveNet joints.
                    self.detector = None
                    boxes = ()
                self.face = None
                if len(boxes):
                    x, y, w, h = max(boxes, key=lambda box: int(box[2]) * int(box[3]))
                    self.face = [(x + w / 2) / size[0], (y + h / 2) / size[1],
                                 w / size[0], h / size[1]]
                    self.last_face = captured
            if self.face is not None and 0 <= captured - self.last_face < 0.35:
                face = self.face
                cx, cy, face_w, face_h = face
                aspect = width / height
                distance = np.hypot((points[:, 0] - cx) * aspect, points[:, 1] - cy)
                close_shoulders = [j for j in (5, 6) if mask[j]
                                   and points[j, 1] >= cy - .20 * face_h
                                   and abs(points[j, 0] - cx) <= 1.75 * face_w
                                   and .32 * face_w * aspect < distance[j] < 3.4 * face_w * aspect]
                if not close_shoulders:
                    tracking, mask = "face", [False] * 17
                else:
                    mask[:5] = [bool(seen and d < face_w * aspect)
                                for seen, d in zip(mask[:5], distance[:5])]
        elif tracking != "searching":
            self.face = None
        return {"tracking": tracking, "face": face, "joint_mask": mask}
