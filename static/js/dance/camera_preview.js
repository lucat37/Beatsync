// Preview headers describe the very same captured frame as the JPEG.
function drawMeasurements(canvas, image, headers) {
  if (!canvas) return;
  const w = canvas.clientWidth, h = canvas.clientHeight;
  canvas.width = w;
  canvas.height = h;
  const ctx = canvas.getContext("2d");
  if (!w || !h) return;
  const scale = Math.min(w / image.naturalWidth, h / image.naturalHeight);
  const iw = image.naturalWidth * scale, ih = image.naturalHeight * scale;
  const xy = p => [(w - iw) / 2 + (1 - p[0]) * iw, (h - ih) / 2 + p[1] * ih];
  const points = JSON.parse(headers.get("X-BeatSync-Points") || "[]");
  const mask = JSON.parse(headers.get("X-BeatSync-Joint-Mask") || "[]");
  const face = JSON.parse(headers.get("X-BeatSync-Face") || "null");
  ctx.lineWidth = Math.max(2, iw / 180);
  ctx.strokeStyle = "#c2ff69";
  ctx.fillStyle = "#fdffed";
  for (const [a, b] of [[5,6],[5,7],[7,9],[6,8],[8,10],[5,11],[6,12],[11,12],[11,13],[13,15],[12,14],[14,16]]) {
    if (!mask[a] || !mask[b] || !points[a] || !points[b]) continue;
    ctx.beginPath();
    ctx.moveTo(...xy(points[a]));
    ctx.lineTo(...xy(points[b]));
    ctx.stroke();
  }
  for (const [wIdx, fIdx] of [[9,23],[9,25],[9,27],[10,24],[10,26],[10,28]]) {
    const wp = points[wIdx], fp = points[fIdx];
    if (!mask[wIdx] || !wp || !fp || (fp[2] ?? 0) < 0.25) continue;
    ctx.save();
    ctx.strokeStyle = "#4de8f4";
    ctx.lineWidth = Math.max(1.5, iw / 240);
    ctx.beginPath();
    ctx.moveTo(...xy(wp));
    ctx.lineTo(...xy(fp));
    ctx.stroke();
    ctx.fillStyle = "#4de8f4";
    ctx.beginPath();
    ctx.arc(...xy(fp), ctx.lineWidth * 1.4, 0, 2 * Math.PI);
    ctx.fill();
    ctx.restore();
  }
  points.forEach((p, i) => {
    if (!mask[i]) return;
    ctx.beginPath();
    ctx.arc(...xy(p), ctx.lineWidth * 1.3, 0, 2 * Math.PI);
    ctx.fill();
  });
  if (face?.length === 4) {
    const [cx, cy] = xy(face);
    ctx.strokeRect(cx - iw * face[2] / 2, cy - ih * face[3] / 2, iw * face[2], ih * face[3]);
  }
}

export function createCameraPreview(image, overlay, signal) {
  let enabled = false, pending = false, generation = 0, url, timer;
  let path, request;
  function clear() {
    if (!image) return;
    image.hidden = true;
    image.removeAttribute("src");
    if (overlay) overlay.getContext("2d").clearRect(0, 0, overlay.width, overlay.height);
    if (url) URL.revokeObjectURL(url);
    url = null;
  }
  async function refresh() {
    if (!image || !enabled || signal.aborted || pending || !path) return;
    const version = generation;
    pending = true;
    let nextUrl, deadline;
    try {
      if (document.hidden) { clear(); return; }
      request = new AbortController();
      deadline = setTimeout(() => request?.abort(), 1800);
      const response = await fetch(path + "/preview.jpg", {
        cache: "no-store", signal: request.signal,
      });
      if (version !== generation) return;
      if (!response.ok || response.status === 204) { clear(); return; }
      const blob = await response.blob();
      nextUrl = URL.createObjectURL(blob);
      const frame = new Image();
      frame.src = nextUrl;
      await frame.decode();
      if (version !== generation || signal.aborted) return;
      image.src = nextUrl;
      image.hidden = false;
      if (url) URL.revokeObjectURL(url);
      url = nextUrl;
      nextUrl = null;
      drawMeasurements(overlay, frame, response.headers);
    } catch {
      if (version === generation) clear();
    } finally {
      clearTimeout(deadline);
      request = null;
      if (nextUrl) URL.revokeObjectURL(nextUrl);
      pending = false;
      if (enabled && !signal.aborted) timer = setTimeout(refresh, 250);
    }
  }
  function show(value, sessionPath) {
    path = sessionPath;
    enabled = Boolean(value && image);
    generation++;
    clearTimeout(timer);
    if (enabled) refresh();
    else {
      request?.abort();
      clear();
    }
  }
  signal.addEventListener("abort", () => show(false), { once: true });
  return { show };
}
