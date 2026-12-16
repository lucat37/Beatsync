import { createLiveMotion, poseAt } from "./avatar_motion.js";
import { createCameraPreview } from "./camera_preview.js";
import { postWithTracks, trackSource } from "./upload_tracks.js";
import { decodeUploadedPoses } from "./uploaded_poses.js";
export { poseAt };

const MIN_CONFIDENCE = 0.3;
const MAX_LIVE_POSE_AGE = 0.9;
const STABLE_BODY_SECONDS = 0.5;
const COUNTDOWN_MS = 3000;

const colors = {
  reference: { bg: "#201641", glow: "#60369b", fabric: "#c1f55e", leg: "#246f81", edge: "#c4deec", light: "#e3f4ff" },
  player: { bg: "#102b3d", glow: "#216472", fabric: "#a8fa66", leg: "#289093", edge: "#b9e8e8", light: "#ebfbf7" },
};

function usable(point) {
  return point && Number.isFinite(point[0]) && Number.isFinite(point[1]) && point[2] >= MIN_CONFIDENCE;
}

function center(a, b) {
  return a && b ? [(a[0] + b[0]) / 2, (a[1] + b[1]) / 2] : a || b;
}

function distance(a, b) {
  return a && b ? Math.hypot(a[0] - b[0], a[1] - b[1]) : 0;
}

export function hasAvatar(pose) {
  if (pose?.face) return true;
  const p = pose?.points;
  if (!Array.isArray(p) || !p.length) return false;
  const seen = index => usable(p[index]);
  return p.some((_, idx) => seen(idx));
}

function path(ctx, points, fill, stroke, width) {
  ctx.beginPath();
  ctx.moveTo(...points[0]);
  for (const point of points.slice(1)) ctx.lineTo(...point);
  ctx.closePath();
  ctx.fillStyle = fill;
  ctx.fill();
  if (stroke) {
    ctx.strokeStyle = stroke;
    ctx.lineWidth = width;
    ctx.stroke();
  }
}

function stroke(ctx, from, to, weight, color) {
  ctx.beginPath();
  ctx.moveTo(...from);
  ctx.lineTo(...to);
  ctx.lineWidth = weight;
  ctx.strokeStyle = color;
  ctx.stroke();
}

function circle(ctx, point, radius, color) {
  ctx.beginPath();
  ctx.arc(point[0], point[1], radius, 0, Math.PI * 2);
  ctx.fillStyle = color;
  ctx.fill();
}

function background(canvas, width, height, palette) {
  const cached = canvas.avatarBackdrop;
  if (cached?.width === width && cached.height === height && cached.palette === palette) return cached.image;
  const image = document.createElement("canvas");
  image.width = width;
  image.height = height;
  const ctx = image.getContext("2d");
  const glow = ctx.createRadialGradient(width / 2, height * 0.38, 0, width / 2, height * 0.4, Math.max(width, height) * 0.67);
  glow.addColorStop(0, palette.glow);
  glow.addColorStop(1, palette.bg);
  ctx.fillStyle = glow;
  ctx.fillRect(0, 0, width, height);
  ctx.fillStyle = "#060e2563";
  ctx.fillRect(0, height * 0.76, width, height * 0.24);
  ctx.lineWidth = Math.max(1, width / 700);
  ctx.strokeStyle = "#d5cffd23";
  ctx.beginPath();
  for (let index = -4; index <= 4; index++) {
    ctx.moveTo(width / 2 + index * width * 0.04, height * 0.76);
    ctx.lineTo(width / 2 + index * width * 0.25, height);
  }
  for (const y of [0.76, 0.80, 0.87, 0.96]) {
    ctx.moveTo(0, height * y);
    ctx.lineTo(width, height * y);
  }
  ctx.stroke();
  canvas.avatarBackdrop = { image, width, height, palette };
  return image;
}

export function drawAvatar(canvas, pose, { theme = "reference", mirror = false, framing = false, aspect = pose?.aspect || 4 / 3 } = {}) {
  if (!canvas || canvas.hidden) return;
  const displayWidth = canvas.clientWidth;
  const displayHeight = canvas.clientHeight;
  if (!displayWidth || !displayHeight) return;
  // Bound fill work for the large reference canvas on a Pi connected to an HD monitor.
  const density = Math.min(window.devicePixelRatio || 1, 1.35, Math.sqrt((960 * 540) / (displayWidth * displayHeight)));
  const width = Math.round(displayWidth * density);
  const height = Math.round(displayHeight * density);
  if (canvas.width !== width) canvas.width = width;
  if (canvas.height !== height) canvas.height = height;
  const ctx = canvas.getContext("2d");
  const palette = colors[theme] || colors.reference;
  ctx.drawImage(background(canvas, width, height, palette), 0, 0);
  const fieldWidth = Math.min(width, height * aspect);
  const fieldHeight = Math.min(height, width / aspect);
  const ox = (width - fieldWidth) / 2;
  const oy = (height - fieldHeight) / 2;

  if (framing) {
    const inset = Math.min(fieldWidth, fieldHeight) * 0.07;
    ctx.strokeStyle = "#d3ffab7a";
    ctx.setLineDash([inset * 0.4, inset * 0.28]);
    ctx.lineWidth = Math.max(1, inset * 0.067);
    ctx.strokeRect(ox + inset, oy + inset, fieldWidth - 2 * inset, fieldHeight - 2 * inset);
    ctx.setLineDash([]);
  }

  if (!hasAvatar(pose)) return;
  const points = pose.points.map((point) =>
    usable(point) ? [ox + (mirror ? 1 - point[0] : point[0]) * fieldWidth, oy + point[1] * fieldHeight] : null
  );
  const alpha = (i) => points[i] ? (pose.points[i][3] ?? 1) : 0;
  const shoulders = center(points[5], points[6]);
  const hips = center(points[11], points[12]);
  const faceBox = pose.face;
  const head = faceBox ? [ox + (mirror ? 1 - faceBox[0] : faceBox[0]) * fieldWidth, oy + faceBox[1] * fieldHeight]
    : points[0] || center(points[1], points[2]) || center(points[3], points[4]);
  const torsoLength = shoulders && hips ? Math.hypot(shoulders[0] - hips[0], shoulders[1] - hips[1]) : fieldHeight * 0.22;
  const shoulderWidth = distance(points[5], points[6]);
  const unit = Math.max(fieldHeight * 0.015, Math.min(fieldHeight * 0.09, Math.max(torsoLength * 0.20, shoulderWidth * 0.13)));
  ctx.lineCap = "round";
  ctx.lineJoin = "round";

  function limb(first, second, paint, size) {
    const a = points[first];
    const b = points[second];
    if (!a || !b) return;
    ctx.globalAlpha = Math.min(alpha(first), alpha(second));
    stroke(ctx, a, b, unit * size * 1.23, palette.edge);
    stroke(ctx, a, b, unit * size, paint);
    stroke(ctx, a, b, unit * size * 0.19, "#edfbff41");
  }

  for (const [hip, knee, ankle] of [[11, 13, 15], [12, 14, 16]]) {
    if (!points[hip] || !points[knee]) continue;
    limb(hip, knee, palette.leg, 1.06);
    limb(knee, ankle, palette.leg, 0.94);
    if (points[knee]) {
      ctx.globalAlpha = alpha(knee);
      circle(ctx, points[knee], unit * 0.36, "#9fcae0");
    }
    if (points[ankle]) {
      ctx.globalAlpha = alpha(ankle);
      const foot = points[ankle];
      const heelIdx = ankle === 15 ? 29 : 30;
      const toeIdx = ankle === 15 ? 31 : 32;
      if (points[heelIdx] && points[toeIdx]) {
        stroke(ctx, points[ankle], points[heelIdx], unit * 0.45, palette.light);
        stroke(ctx, points[heelIdx], points[toeIdx], unit * 0.50, palette.light);
      } else {
        stroke(ctx, [foot[0] - unit * 0.27, foot[1]], [foot[0] + unit * 0.32, foot[1]], unit * 0.60, palette.light);
      }
    }
  }
  const torso = [5, 6, 12, 11].filter(i => points[i]);
  if (torso.length >= 3) {
    ctx.globalAlpha = Math.min(...torso.map(alpha));
    path(ctx, torso.map(i => points[i]), palette.fabric, palette.edge, unit * 0.22);
    if (points[11] && points[12]) stroke(ctx, points[11], points[12], unit * 0.20, "#164d6c");
  }
  if (torso.length < 4) limb(5, 6, palette.fabric, 1.03);
  for (const [shoulder, elbow, wrist] of [[5, 7, 9], [6, 8, 10]]) {
    if (!points[shoulder] || !points[elbow]) continue;
    limb(shoulder, elbow, palette.fabric, 0.73);
    limb(elbow, wrist, "#a5ccde", 0.66);
    if (points[elbow]) {
      ctx.globalAlpha = alpha(elbow);
      circle(ctx, points[elbow], unit * 0.36, "#d0e5ed");
    }
    if (points[wrist]) {
      ctx.globalAlpha = alpha(wrist);
      circle(ctx, points[wrist], unit * 0.42, palette.light);
      const handIndices = wrist === 9 ? [23, 25, 27] : [24, 26, 28];
      for (const hIdx of handIndices) {
        if (points[hIdx]) {
          stroke(ctx, points[wrist], points[hIdx], unit * 0.28, palette.light);
          circle(ctx, points[hIdx], unit * 0.28, palette.light);
        }
      }
    }
  }
  if (head) {
    ctx.globalAlpha = faceBox ? pose.faceAlpha ?? 1 : Math.max(...[0, 1, 2, 3, 4].map(alpha));
    if (shoulders) stroke(ctx, shoulders, head, unit * 0.56, "#9dbdce");
    const rx = Math.max(unit * 0.73, Math.min(fieldWidth * 0.40, faceBox ? faceBox[2] * fieldWidth * 0.5
      : Math.max(distance(points[1], points[2]), distance(points[3], points[4]) * 0.55, shoulderWidth * 0.20)));
    const ry = faceBox ? Math.max(unit * 0.94, faceBox[3] * fieldHeight * 0.5) : rx * 1.27;
    ctx.fillStyle = "#b4d0df";
    ctx.beginPath();
    ctx.ellipse(head[0], head[1], rx, ry, 0, 0, Math.PI * 2);
    ctx.fill();
    stroke(ctx, [head[0] - rx * 0.66, head[1] - ry * 0.20], [head[0] + rx * 0.55, head[1] - ry * 0.24], rx * 0.18, "#3d5a81");
  }
  ctx.globalAlpha = 1;
}

async function json(path, init) {
  const response = await fetch(path, { cache: "no-store", ...init });
  const payload = await response.json().catch(() => ({}));
  if (!response.ok) {
    const error = new Error(payload.error || payload.message || "서버 응답을 확인하지 못했어요.");
    error.status = response.status;
    throw error;
  }
  return payload;
}

function seconds() {
  return performance.now() / 1000;
}

const recordedDraws = new WeakMap();

// A paused guide (including the countdown) can stay on-screen beside a moving live dancer.
// Reuse its canvas until the media position, chosen track, metadata or layout changes.
export function paintRecordedPose(canvas, video, poses, time, view, theme = "reference", mirror = false) {
  if (!canvas) return false;
  const host = canvas.parentElement;
  const width = host.clientWidth, height = host.clientHeight;
  const aspect = video?.videoWidth / video?.videoHeight || 4 / 3;
  const last = recordedDraws.get(canvas);
  if (last && last.poses === poses && last.time === time && last.view === view &&
      last.width === width && last.height === height && last.aspect === aspect && last.mirror === mirror) return last.animated;
  const showAvatar = view !== "video" || !video;
  if (!last || last.view !== view) {
    host.classList.toggle("recorded-split", Boolean(video) && view === "both");
    if (video) video.hidden = view === "avatar";
    canvas.hidden = !showAvatar;
  }
  const pose = showAvatar ? poseAt(poses, time) : null;
  const animated = Boolean(pose && hasAvatar(pose));
  if (showAvatar) drawAvatar(canvas, pose, {theme, mirror, aspect:pose?.aspect || aspect});
  recordedDraws.set(canvas, {poses, time, view, width, height, aspect, mirror, animated});
  return animated;
}

export function createAvatarPractice({ getElements, onStatus, onStarted, onScoring, onResult, onError }) {
  let current = null;
  let pendingRequest = Promise.resolve();

  function active(session) {
    return current === session;
  }

  function remoteCancel(path) {
    return fetch(path + "/cancel", {
      method: "POST", keepalive: true, signal: AbortSignal.timeout(6000),
    }).catch(() => {});
  }

  function queueRequest(work) {
    const result = pendingRequest.then(work);
    pendingRequest = result.catch(() => {});
    return result;
  }

  function release(session, notifyServer) {
    if (!session) return;
    if (current === session) current = null;
    if (session.frameHandle) cancelAnimationFrame(session.frameHandle);
    clearTimeout(session.poll);
    clearTimeout(session.streamTimer);
    session.events?.close();
    session.abort.abort();
    session.elements.video?.pause();
    if (notifyServer && session.path) {
      // Start the keepalive request before an unloading page stops running microtasks.
      const cancelled = remoteCancel(session.path);
      queueRequest(() => cancelled);
    }
  }

  function fail(session, error) {
    if (!active(session)) return;
    release(session, true);
    onError?.(error instanceof Error ? error : new Error(String(error)));
  }

  function poseAge(session) {
    if (!session.latest) return Infinity;
    const now = seconds();
    const sinceArrival = now - session.latest.arrived;
    // Freshness is relative to capture at the server and arrival at this browser.
    // The separately synchronized music clock is used only to align score samples.
    return sinceArrival + session.latest.captureAge;
  }

  function canCountDown(session) {
    const video = session.elements.video;
    return !session.checkOnly && session.camera === "ready" && session.referencePoses !== null &&
      Number.isFinite(session.clock) && video && video.readyState >= 2 && !session.mediaWaiting;
  }

  function report(session) {
    if (!active(session)) return;
    let phase = session.camera;
    let message = session.message;
    let countdown = null;
    const fresh = session.camera === "ready" && poseAge(session) <= MAX_LIVE_POSE_AGE;
    const fullBody = fresh && session.fullBody;
    const tracking = fullBody ? "full" : fresh ? session.tracking : "searching";
    const posture = { full: "전신이 잡혔어요.", body: "몸이 보입니다. 손과 발까지 화면에 담아 주세요.",
      partial: "상체 등 보이는 관절을 표시하고 있어요. 전신 연습은 조금 뒤로 서 주세요.",
      face: "얼굴이 보입니다. 어깨와 발까지 보이도록 뒤로 서 주세요.",
      searching: "사람을 찾고 있어요. 실제 카메라 화면에서 촬영 방향과 구도를 확인해 주세요." };
    const playing = ["playing", "starting", "buffering"].includes(session.playback);
    const manualPaused = session.playback === "paused", manualEnded = session.playback === "ended";
    const awaiting = session.playback === "await_score";
    const guideOnly = session.camera === "guide";
    const canFinish = !guideOnly && !session.checkOnly && session.played && !manualEnded && !awaiting && session.playback !== "scoring";
    if (session.playback === "scoring") phase = "scoring";
    else if (awaiting) { phase = "preparing"; message = "기준 안무 분석이 끝나면 기록된 동작을 채점해요."; }
    else if (manualEnded) { phase = "ended"; message = guideOnly ? "곡이 끝났어요. 다시 재생할 수 있어요." : "판정 보류 · 채점할 관절 기록이 없어요. 카메라 구도를 확인하고 다시 시작하세요."; }
    else if (manualPaused) { phase = "paused"; message = session.playError || "일시정지했어요. 재생을 눌러 이어서 연습하세요."; }
    else if (session.playback === "countdown") {
      phase = "countdown";
      countdown = Math.max(1, Math.ceil((session.countAt - performance.now()) / 1000));
      message = session.forcePending ? "강제 시작을 준비해요. 카메라 앞에 서 주세요." :
        session.played ? "같은 음악 위치에서 연습을 이어가요." : "곧 기준 안무를 시작해요.";
    } else if (session.forcePending) {
      phase = "preparing";
      message = "카메라와 기준 안무가 준비되면 전신 인식 없이 3초 후 시작해요.";
    } else if (playing) {
      phase = session.playback === "playing" ? "playing" : "starting";
      message = session.camera === "ready" ? posture[tracking] : session.message;
    } else if (session.camera === "ready") {
      phase = fullBody || session.checkOnly ? "ready" : "framing";
      message = posture[tracking];
      if (!session.checkOnly && fullBody && session.referencePoses) message += " 잠시 그대로 서 있으면 자동으로 시작해요.";
    }
    const next = { phase, message, fullBody, countdown, canFinish, playing, manualPaused, manualEnded, tracking,
      guideOnly, connecting: session.connecting, referenceError: session.referenceError,
      referenceReady: session.referencePoses !== null, referenceProgress: session.referenceProgress,
      referenceGap: session.referenceGap, awaitingScore: awaiting, forcePending: Boolean(session.forcePending),
      canForce: !guideOnly && !session.checkOnly && session.camera !== "recovering" &&
        ["idle", "countdown", "paused", "ended"].includes(session.playback) };
    const signature = Object.values(next).join("|");
    if (signature === session.lastReport) return;
    session.lastReport = signature;
    onStatus?.(next);
  }

  function finishSegment(session) {
    const segment = session.segment;
    const capturedTime = session.elements.video?.currentTime;
    if (!segment) return;
    session.segment = null;
    const length = capturedTime - segment.mediaStart;
    const end = Math.min(seconds() + session.clock, segment.start + length);
    if (Number.isFinite(end) && end > segment.start + 0.01) {
      session.segments.push({ start: segment.start, mediaStart: segment.mediaStart, end });
    }
  }

  function pauseForRecovery(session) {
    if (session.playback === "scoring") return;
    finishSegment(session);
    session.forcePending = false;
    if (!session.manual && session.playback !== "await_score") {
      session.elements.video?.pause();
      session.playback = "idle";
      session.countAt = null;
      session.playAttempt++;
    }
    session.latest = null;
    session.motion.reset();
    session.fullBody = false;
    session.tracking = "searching";
    session.bodySince = null;
  }

  async function syncClock(session) {
    const start = seconds();
    const { received, sent } = await json(session.path + "/clock", {
      method: "POST",
      signal: session.abort.signal,
    });
    const end = seconds();
    if (!Number.isFinite(received) || !Number.isFinite(sent)) {
      throw new Error("카메라와 음악의 시간을 맞추지 못했어요.");
    }
    if (active(session)) {
      const rtt = Math.max(0, end - start);
      session.clock = (received - start + sent - end) / 2;
      session.clockRtt = rtt;
    }
  }

  function requestClock(session) {
    if (session.checkOnly || Number.isFinite(session.clock) || session.syncing || seconds() < session.clockRetry) return;
    session.syncing = true;
    syncClock(session).then(() => {
      if (active(session)) openSegment(session);
    }).catch(() => { session.clockRetry = seconds() + 2; }).finally(() => { session.syncing = false; });
  }

  function requestReference(session, attempt = 0) {
    if (session.checkOnly || session.referenceRequested || session.referencePoses) return;
    session.referenceRequested = true;
    const path = session.path;
    const timeoutSig = typeof AbortSignal !== "undefined" && AbortSignal.timeout ? AbortSignal.timeout(10000) : null;
    const reqSignal = timeoutSig && AbortSignal.any ? AbortSignal.any([session.abort.signal, timeoutSig]) : session.abort.signal;
    json(path + "/reference", { signal: reqSignal }).then((data) => {
      if (!active(session) || session.path !== path) return;
      if (!Array.isArray(data?.poses)) {
        session.referenceRequested = false;
        throw new Error("기준 동작 데이터를 불러오지 못했어요.");
      }
      session.referencePoses = data.poses;
      session.referenceProgress = 100;
      session.cameraReferenceReady = true;
      try {
        paintReference(session);
      } catch {}
      if (session.playback === "await_score") finish();
      else report(session);
    }).catch((error) => {
      if (!active(session) || session.path !== path) return;
      session.referenceRequested = false;
      if (error.status === 409 || (!error.status && attempt < 8)) {
        setTimeout(() => { if (active(session) && session.path === path) requestReference(session, attempt + 1); }, 350);
        return;
      }
      practiceWithoutCamera(session, error.message);
    });
  }

  async function loadGuidePoses(session) {
    if (session.referencePoses || session.loadingGuide) return;
    session.loadingGuide = true;
    session.referenceError = "";
    try {
      const response = await postWithTracks("/api/dance/pose-preview", {video: trackSource(session.reference)});
      const data = await response.json();
      if (!response.ok) throw new Error(data.error || "기준 동작을 읽을 수 없어요.");
      if (active(session) && !session.referencePoses) {
        session.referencePoses = decodeUploadedPoses(data.poses);
        session.referenceProgress = 100;
        paintReference(session);
      }
    } catch (error) {
      if (active(session) && !session.referencePoses) session.referenceError = error.message;
    } finally {
      session.loadingGuide = false;
      report(session);
    }
  }

  function practiceWithoutCamera(session, reason) {
    if (!active(session)) return;
    if (!session.reference || session.playback === "scoring") {
      fail(session, reason);
      return;
    }
    session.events?.close();
    clearTimeout(session.streamTimer);
    session.streamTimer = null;
    session.preview.show(false);
    if (session.path) {
      const cancelled = remoteCancel(session.path);
      queueRequest(() => cancelled);
      session.path = null;
    }
    session.segment = null;
    session.segments = [];
    session.hasObserved = false;
    session.latest = null;
    session.fullBody = false;
    session.bodySince = null;
    session.forcePending = false;
    session.motion.reset();
    session.clock = null;
    session.referenceRequested = false;
    session.cameraReferenceReady = false;
    session.previewWanted = false;
    if (session.playback === "countdown") session.playback = "idle";
    if (session.playback === "await_score") session.playback = "ended";
    session.camera = "guide";
    session.message = reason + " 기준 안무는 계속 연습할 수 있어요.";
    loadGuidePoses(session);
    report(session);
  }
  
  function watchStream(session) {
    session.events = new EventSource(session.path + "/events");
    session.events.onmessage = (event) => {
      if (!active(session)) return;
      try {
        applyStatus(session, JSON.parse(event.data));
      } catch (error) {
        fail(session, error);
      }
    };
    session.events.onerror = () => {
      if (!active(session) || session.playback === "scoring") return;
      if (session.streamTimer) return;
      session.streamTimer = setTimeout(() => {
        session.streamTimer = null;
        if (!active(session) || session.events.readyState === EventSource.OPEN || session.playback === "scoring") return;
        pauseForRecovery(session);
        session.camera = "recovering";
        session.message = "카메라 상태 연결을 다시 확인하고 있어요.";
        report(session);
        const path = session.path;
        json(path, { signal: session.abort.signal }).then((data) => {
          if (!active(session) || session.path !== path) return;
          if (["failed", "cancelled"].includes(data.phase)) applyStatus(session, data);
        }).catch((error) => {
          if (session.path === path && [404, 409, 410].includes(error.status)) practiceWithoutCamera(session, error.message);
        });
      }, 750);
    };
  }

  function applyStatus(session, data) {
    if (!active(session)) return;
    if (data.phase === "complete" && session.playback === "scoring") {
      if (data.result) {
        release(session, false);
        onResult?.(data.result, { referencePoses: session.referencePoses, view: session.view });
      }
      return;
    }
    if (["failed", "cancelled"].includes(data.phase)) {
      practiceWithoutCamera(session, data.message || "카메라 연결이 종료됐어요.");
      return;
    }
    if (session.playback === "scoring") {
      if (data.phase === "scoring") {
        session.camera = "scoring";
        session.message = data.message || session.message;
        report(session);
      }
      return;
    }

    if (data.phase === "recovering" || (data.phase === "opening" && session.camera === "ready")) pauseForRecovery(session);
    session.camera = data.phase;
    session.message = data.message || session.message;
    session.referenceProgress = data.reference_progress ?? null;
    requestClock(session);
    if (data.reference_ready ?? data.phase === "ready") requestReference(session);
    if (session.camera === "ready") {
      session.fullBody = Boolean(data.full_body);
      if (!session.fullBody) session.bodySince = null;
      if (data.pose?.points && (!session.latest || data.pose.time > session.latest.time)) {
        const old = session.latest;
        if (session.fullBody && (session.bodySince === null || !old || data.pose.time - old.time > MAX_LIVE_POSE_AGE)) {
          session.bodySince = seconds();
        }
        session.latest = {
          time: data.pose.time,
          arrived: seconds(),
          captureAge: Number.isFinite(data.pose_age) ? Math.max(0, data.pose_age) : 0,
        };
        session.motion.update(data.pose);
        session.tracking = data.pose.tracking || (hasAvatar(data.pose) ? "body" : "searching");
      }
      openSegment(session);
      if (session.segment && data.pose?.time >= session.segment.start && ["body","partial"].includes(session.tracking)) {
        session.hasObserved = true;
      }
    }
    report(session);
  }

  function openSegment(session, mediaStart = session.elements.video?.currentTime) {
    if (session.segment || session.playback !== "playing" || session.camera !== "ready" ||
        !Number.isFinite(session.clock) || !Number.isFinite(mediaStart)) return;
    const now = seconds() + session.clock;
    session.segment = { start: now - (session.elements.video.currentTime - mediaStart), mediaStart };
  }

  async function beginPlayback(session) {
    const video = session.elements.video;
    const initial = video.currentTime;
    const attempt = ++session.playAttempt;
    session.forcePending = false;
    session.playback = "starting";
    report(session);
    try {
      await video.play();
      // Anchor to the first real movement of the media clock rather than play() completion.
      const deadline = performance.now() + 3200;
      while (video.currentTime <= initial + 0.01 && !video.ended) {
        if (!active(session) || attempt !== session.playAttempt) return;
        if (performance.now() >= deadline) throw new Error("기준 안무의 재생을 시작하지 못했어요. 잠시 후 다시 시작해 주세요.");
        await new Promise((resolve) => setTimeout(resolve, 20));
      }
      if (!active(session) || attempt !== session.playAttempt) return;
      if (video.ended) { session.played = true; finish(); return; }
      const resumed = session.played;
      session.played = true;
      session.playback = "playing";
      openSegment(session, initial);
      onStarted?.({ resumed });
      report(session);
    } catch (error) {
      if (!active(session) || attempt !== session.playAttempt) return;
      video.pause();
      session.playback = "paused";
      session.manual = true;
      session.playError = "기준 영상 재생을 시작하지 못했어요. 재생 버튼을 다시 눌러 주세요.";
      report(session);
    }
  }

  function advance(session) {
    if (!active(session)) return;
    session.frameHandle = requestAnimationFrame(() => advance(session));
    const now = performance.now();
    if (now < session.nextDraw) return;
    const frameMs = 1000 / 30;
    session.nextDraw = now + frameMs - ((now - session.nextDraw) % frameMs);
    if (session.playback !== "scoring") {
      const age = poseAge(session);
      if (age > MAX_LIVE_POSE_AGE) session.bodySince = null;
      const stableBody = age <= MAX_LIVE_POSE_AGE && session.fullBody && session.bodySince !== null &&
        seconds() - session.bodySince >= STABLE_BODY_SECONDS;
      const ready = canCountDown(session) && (session.forcePending || stableBody);
      if (session.playback === "idle" && ready && !session.manual) {
        session.playback = "countdown";
        session.countAt = now + COUNTDOWN_MS;
      } else if (session.playback === "countdown" && !ready) {
        session.playback = "idle";
        session.countAt = null;
      } else if (session.playback === "countdown" && now >= session.countAt) {
        beginPlayback(session);
      }
      const { playerCanvas } = session.elements;
      const playerPose = session.latest ? session.motion.sample(session.latest.time + age) : null;
      drawAvatar(playerCanvas, playerPose, {
        theme: "player", mirror: true,
        framing: session.checkOnly || session.playback !== "playing",
      });
      paintReference(session);
    }
    report(session);
  }

  function start({ reference, mirror = false, view = "avatar" } = {}) {
    release(current, true);
    const elements = getElements();
    const session = {
      elements, reference, mirror, abort: new AbortController(), checkOnly: !reference,
      camera: "preparing", playback: "idle", message: reference ? "기준 안무와 카메라를 준비하는 중이에요." : "카메라를 준비하는 중이에요.",
      fullBody: false, bodySince: null, referencePoses: null, nextDraw: 0,
      motion: createLiveMotion(), view: "avatar", segments: [], playAttempt: 0, played: false,
      referenceProgress: null, clockRetry: 0, tracking: "searching", previewWanted: !reference,
    };
    session.preview = createCameraPreview(elements.cameraPreview, elements.previewOverlay, session.abort.signal);
    current = session;
    const video = elements.video;
    if (reference && !video) {
      fail(session, "기준 영상 플레이어를 찾을 수 없어요.");
      return;
    }
    if (video) {
      const listeners = { signal: session.abort.signal };
      video.addEventListener("ended", finish, listeners);
      video.addEventListener("error", () => fail(session, "기준 영상을 열 수 없어요. 영상 파일을 다시 선택해 주세요."), listeners);
      video.addEventListener("waiting", () => {
        if (!active(session) || session.playback !== "playing" || video.ended) return;
        finishSegment(session);
        session.mediaWaiting = true;
        session.playback = "buffering";
        report(session);
      }, listeners);
      video.addEventListener("canplay", () => {
        session.mediaWaiting = false;
        if (session.playback === "buffering") {
          session.playback = "playing";
          openSegment(session);
        }
        report(session);
      }, listeners);
    }
    window.addEventListener("pagehide", () => release(session, true), { signal: session.abort.signal, once: true });
    setView(view);
    report(session);
    advance(session);
    connectCamera(session);
  }

  function connectCamera(session) {
    if (!active(session) || session.connecting || session.path) return;
    session.connecting = true;
    report(session);
    const { reference, mirror } = session;
    const form = new FormData();
    if (reference?.file) form.append("reference", reference.file);
    else if (reference?.libraryName) form.append("library_name", reference.libraryName);
    form.append("mirror", String(Boolean(mirror)));
    if (reference) form.append("guide_if_busy", "true");
    // Receive the eventual ID even when navigating away during the upload, so the camera can be released.
    queueRequest(async () => {
      if (!active(session)) return;
      const data = await json("/api/avatar/prepare", { method: "POST", body: form });
      if (data.camera_busy) {
        practiceWithoutCamera(session, "다른 연습에서 카메라를 사용 중이에요.");
        return;
      }
      const path = "/api/avatar/" + encodeURIComponent(data.id);
      if (!active(session)) {
        await remoteCancel(path);
        return;
      }
      session.path = path;
      session.preview.show(session.previewWanted, path);
      applyStatus(session, data);
      if (active(session)) watchStream(session);
    }).catch((error) => {
      practiceWithoutCamera(session, error.status === 409 ? "다른 연습에서 카메라를 사용 중이에요." : error.message);
    }).finally(() => {
      session.connecting = false;
      report(session);
    });
  }

  function retryCamera() {
    if (current?.camera !== "guide") return false;
    connectCamera(current);
    return true;
  }

  function paintReference(session) {
    const { video, referenceCanvas } = session.elements;
    if (!video) return;
    const animated = paintRecordedPose(referenceCanvas, video, session.referencePoses, video.currentTime, session.view);
    session.referenceGap = session.referencePoses !== null && session.view !== "video" && !animated;
  }

  function setView(view) {
    if (current) {
      current.view = view;
      paintReference(current);
      report(current);
    } else {
      // A failed camera session can still display the selected reference frame until retry.
      const { video, referenceCanvas } = getElements();
      if (video && referenceCanvas) {
        paintRecordedPose(referenceCanvas, video, recordedDraws.get(referenceCanvas)?.poses, video.currentTime, view);
      }
    }
  }

  function togglePlayback() {
    const session = current;
    if (!session || session.checkOnly || ["scoring","await_score"].includes(session.playback)) return;
    const video = session.elements.video;
    session.forcePending = false;
    session.manual = true;
    session.playError = null;
    session.countAt = null;
    if (["playing", "starting", "buffering"].includes(session.playback)) {
      session.playAttempt++;
      finishSegment(session);
      video.pause();
      session.playback = "paused";
      report(session);
    } else {
      if (session.playback === "ended" || video.ended) {
        video.currentTime = 0;
        session.played = false;
        session.segments = [];
        session.hasObserved = false;
      }
      beginPlayback(session);
    }
  }

  function toggleForceStart() {
    const session = current;
    if (!session || session.checkOnly || session.camera === "recovering" ||
        !["idle", "countdown", "paused", "ended"].includes(session.playback)) return;
    if (session.forcePending) {
      session.forcePending = false;
      session.manual = true;
      session.playback = "paused";
      session.playError = "강제 시작을 취소했어요. 준비되면 다시 시작하세요.";
    } else {
      const video = session.elements.video;
      if (session.playback === "ended" || video.ended) {
        video.currentTime = 0;
        session.played = false;
        session.segments = [];
        session.hasObserved = false;
      }
      session.forcePending = true;
      session.manual = false;
      session.playError = null;
      session.playback = "idle";
    }
    session.countAt = null;
    report(session);
  }

  function showPreview(flag) {
    if (!current) return;
    current.previewWanted = Boolean(flag);
    current.preview.show(current.previewWanted, current.path);
  }

  function finish() {
    const session = current;
    if (!session || session.checkOnly || !session.played || ["scoring","ended"].includes(session.playback)) return;
    const mediaEnd = session.elements.video.currentTime;
    session.elements.video.pause();
    session.playAttempt++;
    finishSegment(session);
    if (!session.segments.length || !session.hasObserved || !Number.isFinite(mediaEnd) || mediaEnd <= 0) {
      session.manual = true;
      session.playback = "ended";
      report(session);
      return;
    }
    if (!session.cameraReferenceReady) {
      session.playback = "await_score";
      report(session);
      return;
    }
    session.playback = "scoring";
    session.camera = "scoring";
    session.message = "기록한 관절을 기준 안무와 비교하고 있어요.";
    session.previewWanted = false;
    session.preview.show(false);
    onScoring?.();
    report(session);

    let pollFailures = 0;
    async function poll() {
      if (!active(session)) return;
      try {
        const sig = typeof AbortSignal.any === "function"
          ? AbortSignal.any([session.abort.signal, AbortSignal.timeout(8000)])
          : session.abort.signal;
        applyStatus(session, await json(session.path, { signal: sig }));
        pollFailures = 0;
      } catch (error) {
        if (!active(session)) return;
        pollFailures += 1;
        if (pollFailures >= 5 || [404, 409, 410].includes(error?.status)) {
          fail(session, error);
          return;
        }
      }
      if (active(session)) session.poll = setTimeout(poll, 550);
    }

    json(session.path + "/finish", {
      method: "POST", signal: session.abort.signal, headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ segments: session.segments, reference_end: mediaEnd }),
    }).then(poll).catch((error) => fail(session, error));
  }

  return { start, finish, setView, togglePlayback, toggleForceStart, showPreview, retryCamera, cancel: () => release(current, true) };
}
