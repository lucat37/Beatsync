// All coordinates produced here are for drawing. The camera and scoring use observations.
const MIN_CONFIDENCE = 0.25;
const BRIDGE_SECONDS = 0.65;
const LIVE_HOLD = 0.45;
const LIVE_EXPIRE = 1.10;
const PREDICTION_SECONDS = 0.045;
const JOINT_COUNT = 33;
const TORSO = [5, 6, 11, 12];
const PARENT = [
  5, 0, 0, 0, 0, 11, 12, 5, 6, 7, 8, -1, -1, 11, 12, 13, 14,
  0, 0, 0, 0, 0, 0,
  9, 10, 9, 10, 9, 10,
  15, 16, 15, 16,
];
// Resolve hips, shoulders and proximal joints before joints attached to them.
const BODY_ORDER = [
  11, 12, 5, 6, 0, 1, 2, 3, 4, 7, 8, 9, 10, 13, 14, 15, 16,
  17, 18, 19, 20, 21, 22, 23, 25, 27, 24, 26, 28, 29, 31, 30, 32,
];

function observed(point, threshold = MIN_CONFIDENCE) {
  return point && Number.isFinite(point[0]) && Number.isFinite(point[1]) &&
    point[0] >= 0 && point[0] <= 1 && point[1] >= 0 && point[1] <= 1 &&
    Number.isFinite(point[2]) && point[2] >= threshold;
}

function visibility(age, hold, expire) {
  return Math.max(0, Math.min(1, (expire - age) / (expire - hold)));
}

function mix(a, b, amount) {
  return a + (b - a) * amount;
}

function distance(x, y, aspect) {
  return Math.hypot(x * aspect, y);
}

function torsoScale(points, aspect) {
  let sum = 0, count = 0;
  for (const [a, b] of [[5, 11], [6, 12]]) {
    if (observed(points[a]) && observed(points[b])) {
      sum += distance(points[a][0] - points[b][0], points[a][1] - points[b][1], aspect);
      count++;
    }
  }
  return count ? Math.max(0.09, Math.min(0.75, sum / count)) : 0.25;
}

// Estimate whole-body motion from corresponding torso points; one mistracked
// shoulder should not send the other joints to the opposite side of the screen.
function torsoShift(before, after) {
  const xs = [], ys = [];
  for (const j of TORSO) {
    if (!observed(before[j]) || !observed(after[j])) continue;
    xs.push(after[j][0] - before[j][0]);
    ys.push(after[j][1] - before[j][1]);
  }
  if (xs.length < 3) return [0, 0];
  const median = values => {
    values.sort((a, b) => a - b);
    return (values[(values.length - 1) >> 1] + values[values.length >> 1]) / 2;
  };
  return [median(xs), median(ys)];
}

// The track may contain tens of thousands of frames. Decode and stabilize only
// a small window around the current playback time, including after a seek.
const tracks = new WeakMap();

function prepareFrame(poses, index, cache) {
  const existing = cache.get(index);
  if (existing) return existing;
  const current = poses[index];
  const previous = poses[index - 1], next = poses[index + 1];
  const points = current.points;
  const before = previous?.points, after = next?.points;
  const aspect = current.aspect || 1;
  const dt1 = current.time - previous?.time, dt2 = next?.time - current.time;
  const shift = before ? torsoShift(before, points) : [0, 0];
  // A hard edit or camera restart must not create a moving figure crossing the screen.
  const cut = previous && (current.segment !== previous.segment ||
    (current.aspect && previous.aspect && Math.abs(current.aspect / previous.aspect - 1) > 0.05) ||
    (dt1 < 0.22 && distance(...shift, aspect) > 0.34 + dt1));
  let display = points;
  if (before && after && !cut && current.segment === next.segment &&
      dt1 > 0 && dt1 <= 0.20 && dt2 > 0 && dt2 <= 0.20) {
    const nextShift = torsoShift(after, points);
    if (distance(...nextShift, aspect) <= 0.34 + dt2 &&
        !(current.aspect && next.aspect && Math.abs(next.aspect / current.aspect - 1) > 0.05)) {
      const scale = torsoScale(points, aspect);
      const weight = dt1 / (dt1 + dt2);
      const commonX = mix(shift[0], nextShift[0], weight);
      const commonY = mix(shift[1], nextShift[1], weight);
      const stillness = Math.max(0, 1 - distance(commonX, commonY, aspect) / (0.14 * scale));
      // Centered in media time, so a seek, backward loop or pause gives the same pose.
      display = points.map((p, j) => {
        const a = before[j], b = after[j];
        if (!observed(p) || !observed(a) || !observed(b)) return p;
        const parent = PARENT[j];
        let x = mix(a[0] + shift[0], b[0] + nextShift[0], weight);
        let y = mix(a[1] + shift[1], b[1] + nextShift[1], weight);
        const origin = points[parent], pa = before[parent], pb = after[parent];
        const anchored = observed(origin) && observed(pa) && observed(pb);
        if (anchored) {
          // Follow a credible parent even during a very sharp shoulder or elbow movement.
          const parentError = distance(origin[0] - mix(pa[0] + shift[0], pb[0] + nextShift[0], weight),
                                       origin[1] - mix(pa[1] + shift[1], pb[1] + nextShift[1], weight), aspect);
          if (parentError < 0.40 * scale) {
            x = origin[0] + mix(a[0] - pa[0], b[0] - pb[0], weight);
            y = origin[1] + mix(a[1] - pa[1], b[1] - pb[1], weight);
          }
        }
        x -= commonX * stillness;
        y -= commonY * stillness;
        const error = distance(p[0] - x, p[1] - y, aspect);
        const neighborDistance = distance(b[0] + nextShift[0] - a[0] - shift[0],
          b[1] + nextShift[1] - a[1] - shift[1], aspect);
        const boneLength = anchored && distance(p[0] - origin[0], p[1] - origin[1], aspect);
        const neighborLength = anchored && Math.max(distance(a[0] - pa[0], a[1] - pa[1], aspect),
          distance(b[0] - pb[0], b[1] - pb[1], aspect));
        const stretched = anchored && boneLength > neighborLength * 1.45 + scale * 0.10;
        const isolated = neighborDistance < error * 0.85 &&
          error > scale * (0.35 + 1.2 * Math.max(dt1, dt2)) &&
          (stretched || p[2] < 0.55 || error > scale * 1.5);

        // 가만히 서 있는 구간(작은 흔들림)에서는 울렁임을 줄이기 위해 이웃 좌표 쪽으로 안정화
        const isStationaryJitter = !isolated && neighborDistance < 0.08 * scale && error < 0.12 * scale;
        const gain = isolated
          ? 0.85
          : isStationaryJitter
            ? 0.65
            : 0.35 * Math.max(0, 1 - error / (0.20 * scale));
        return gain ? [mix(p[0], x, gain), mix(p[1], y, gain), p[2]] : p;
      });
    }
  }
  const frame = { time: current.time, aspect: current.aspect, segment: current.segment, points: display, cut };
  if (cache.size >= 48) cache.delete(cache.keys().next().value);
  cache.set(index, frame);
  return frame;
}

function jointFrames(poses, start, step, segment, cache) {
  const found = Array(JOINT_COUNT).fill(null);
  const first = poses[start];
  if (!first || first.segment !== segment) return found;
  let missing = JOINT_COUNT;
  for (let i = start; poses[i] && missing; i += step) {
    const frame = prepareFrame(poses, i, cache);
    if (i !== start && (step === 1 ? frame.cut : prepareFrame(poses, i + 1, cache).cut)) break;
    if (frame.segment !== segment || Math.abs(frame.time - first.time) > BRIDGE_SECONDS) break;
    for (let j = 0; j < JOINT_COUNT; j++) {
      if (!found[j] && observed(frame.points[j])) {
        found[j] = frame;
        missing--;
      }
    }
  }
  return found;
}

function spanAt(poses, time) {
  let track = tracks.get(poses);
  if (!track) {
    track = { frames: new Map(), span: null };
    tracks.set(poses, track);
  }
  let low = 0;
  let high = poses.length;
  while (low < high) {
    const mid = Math.floor((low + high) / 2);
    if (poses[mid].time <= time) low = mid + 1;
    else high = mid;
  }
  const cached = track.span;
  if (cached?.index === low) return cached;
  const base = poses[low - 1] || poses[low];
  const span = {
    index: low, aspect: base.aspect,
    previous: low > 0 && prepareFrame(poses, low - 1, track.frames),
    next: low < poses.length && prepareFrame(poses, low, track.frames),
    left: jointFrames(poses, low - 1, -1, base.segment, track.frames),
    right: low > 0 && low < poses.length && prepareFrame(poses, low, track.frames).cut
      ? [] : jointFrames(poses, low, 1, base.segment, track.frames),
  };
  track.span = span;
  return span;
}

function endpoint(frame, joint, parent, drawnParent) {
  const point = frame.points[joint];
  const origin = frame.points[parent];
  if (drawnParent && observed(origin)) {
    return [drawnParent[0] + point[0] - origin[0], drawnParent[1] + point[1] - origin[1]];
  }
  return point;
}

export function poseAt(poses, time) {
  if (!poses?.length || !Number.isFinite(time)) return null;
  const span = spanAt(poses, time);
  const points = Array(JOINT_COUNT).fill(null);
  for (const j of BODY_ORDER) {
    const a = span.left[j];
    const b = span.right[j];
    const parent = PARENT[j];
    const anchor = points[parent];
    if (a && a.time === time) {
      points[j] = a.points[j];
    } else if (a && b && b.time - a.time <= BRIDGE_SECONDS) {
      const t = (time - a.time) / (b.time - a.time);
      // 양쪽 인접 프레임이 모두 존재할 때는 직접 좌표 보간을 우선 사용해 울렁거림 방지
      const directBridge = a === span.previous && b === span.next;
      const from = directBridge ? a.points[j] : endpoint(a, j, parent, anchor);
      const to = directBridge ? b.points[j] : endpoint(b, j, parent, anchor);
      points[j] = [mix(from[0], to[0], t), mix(from[1], to[1], t), 1, 1];
    } else {
      const near = !a || (b && b.time - time < time - a.time) ? b : a;
      if (!near) continue;
      const opacity = visibility(Math.abs(time - near.time), 0.10, 0.22);
      if (opacity > 0) {
        const p = endpoint(near, j, parent, anchor);
        points[j] = [p[0], p[1], 1, opacity];
      }
    }
  }
  return points.some(Boolean) ? { time, points, aspect: span.aspect } : null;
}

export function createLiveMotion() {
  const joints = Array(JOINT_COUNT).fill(null);
  const candidates = Array(JOINT_COUNT).fill(null);
  let lastTime = -Infinity;
  let aspect;
  let face;
  let previousPoints;
  let segment;

  function reset() {
    joints.fill(null);
    candidates.fill(null);
    lastTime = -Infinity;
    face = null;
    previousPoints = null;
    aspect = undefined;
    segment = undefined;
  }

  function update(pose) {
    if (!pose || !Number.isFinite(pose.time) || !Array.isArray(pose.points)) return;
    const { time, points } = pose;
    if (time <= lastTime) return;
    const frameAspect = Number.isFinite(pose.aspect) && pose.aspect > 0 ? pose.aspect : aspect || 1;
    const shift = previousPoints ? torsoShift(previousPoints, points) : [0, 0];
    if (time - lastTime > LIVE_EXPIRE || (aspect && Math.abs(frameAspect / aspect - 1) > 0.05) ||
        segment !== pose.segment || distance(...shift, frameAspect) > 0.34 + (time - lastTime)) reset();
    aspect = frameAspect;
    segment = pose.segment;
    lastTime = time;
    previousPoints = pose.tracking === "searching" ? null : points;
    const scale = torsoScale(points, aspect);
    if (pose.face?.length === 4 && pose.face.every(Number.isFinite) && pose.face[2] > 0 && pose.face[3] > 0) {
      const fDist = face ? distance(pose.face[0] - face.box[0], pose.face[1] - face.box[1], aspect) : 1;
      if (face && fDist < 0.012 * scale && Math.abs(pose.face[2] - face.box[2]) < 0.012) {
        face = { time, box: face.box };
      } else {
        const gain = face ? 1 - Math.exp(-(fDist < 0.04 * scale ? 6 : 20) * (time - face.time)) : 1;
        const box = pose.face.map((value, i) => face ? mix(face.box[i], value, gain) : value);
        face = { time, box };
      }
    }
    for (const j of BODY_ORDER) {
      if (pose.tracking === "searching" || (pose.joint_mask && !pose.joint_mask[j])) continue;
      const p = points[j];
      const old = joints[j];
      const parent = joints[PARENT[j]];
      const recent = old && time - old.time < LIVE_EXPIRE;
      const threshold = recent && time - old.strongTime <= 0.35 ? 0.18 : MIN_CONFIDENCE;
      if (!observed(p, threshold)) continue;
      let [x, y] = p;
      let vx = 0, vy = 0;
      if (recent) {
        const dt = time - old.time;
        const anchored = old.offset && parent?.time === time;
        const expectedX = anchored ? parent.x + old.offset[0] : old.x + shift[0];
        const expectedY = anchored ? parent.y + old.offset[1] : old.y + shift[1];
        const innovation = distance(x - expectedX, y - expectedY, aspect);
        const stretched = anchored && distance(x - parent.x, y - parent.y, aspect) >
          1.75 * distance(...old.offset, aspect) + 0.14 * scale;
        const suspicious = dt <= 0.25 && innovation > scale * (0.45 + 1.8 * dt) &&
          (stretched || p[2] < 0.45 || innovation > scale * 1.8);
        if (suspicious) {
          const pending = candidates[j];
          if (!pending || time - pending.time > 0.25 ||
            distance(x - pending.x, y - pending.y, aspect) > scale * 0.5) {
            candidates[j] = { x, y, time };
            continue;
          }
        }
        candidates[j] = null;
        const rawDx = x - old.x;
        const rawDy = y - old.y;
        const rawDist = distance(rawDx, rawDy, aspect);
        const speed = rawDist / Math.max(dt * scale, 1e-4);
        // 정지 상태의 MoveNet 양자화 미세 떨림(데드존 이내)은 좌표를 고정해 울렁거림 차단
        if (rawDist < 0.018 * scale && speed < 0.35) {
          x = old.x;
          y = old.y;
          vx = 0;
          vy = 0;
        } else {
          const adaptiveRate = speed < 0.45 ? 0.55 : (5.0 + 18.0 * Math.min(speed, 5));
          const gain = 1 - Math.exp(-dt * adaptiveRate);
          x = mix(old.x, x, gain);
          y = mix(old.y, y, gain);
          if (dt < 0.25) {
            const instVx = speed < 0.45 ? 0 : (x - old.x) / dt;
            const instVy = speed < 0.45 ? 0 : (y - old.y) / dt;
            vx = mix(old.vx * (speed < 0.45 ? 0.5 : 1), instVx, 0.4);
            vy = mix(old.vy * (speed < 0.45 ? 0.5 : 1), instVy, 0.4);
            const bound = Math.max(1, Math.hypot(vx, vy) / 0.75);
            vx /= bound;
            vy /= bound;
          }
        }
      }
      const offset = parent?.time === time ? [x - parent.x, y - parent.y] : null;
      joints[j] = { x, y, vx, vy, offset, time, strongTime: p[2] >= MIN_CONFIDENCE ? time : old.strongTime };
    }
  }

  function sample(time) {
    if (!Number.isFinite(time) || time - lastTime >= LIVE_EXPIRE) return null;
    const points = Array(JOINT_COUNT).fill(null);
    for (const j of BODY_ORDER) {
      const joint = joints[j];
      if (!joint) continue;
      const age = Math.max(0, time - joint.time);
      const opacity = visibility(age, LIVE_HOLD, LIVE_EXPIRE);
      if (opacity <= 0) continue;
      const parent = points[PARENT[j]];
      if (joint.time < lastTime && parent && joint.offset) {
        points[j] = [parent[0] + joint.offset[0], parent[1] + joint.offset[1], 1, opacity];
      } else {
        const ahead = Math.min(age, PREDICTION_SECONDS);
        points[j] = [joint.x + joint.vx * ahead, joint.y + joint.vy * ahead, 1, opacity];
      }
    }
    const faceAlpha = face ? visibility(time - face.time, LIVE_HOLD, LIVE_EXPIRE) : 0;
    return points.some(Boolean) || faceAlpha > 0
      ? { time, points, aspect, face: faceAlpha > 0 ? face.box : null, faceAlpha } : null;
  }

  return { update, sample, reset };
}
