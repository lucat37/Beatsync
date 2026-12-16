/* ==========================================================================
   SyncStage Dance Room — 댄스방 로비 / 스테이지 / 아바타 연습 / 댄스방 리플레이
   ========================================================================== */
import { $, defaultAlignment, esc, formatTime, icon, reduced, state, toast, changeView, registerViewCleanup } from '../common.js';
import { paintRecordedPose } from './avatar_practice.js';
import { postWithTracks, trackSource } from './upload_tracks.js';

const engine = (() => {
  const finite = (value) => Number.isFinite(value);
  const clamp = (value, minimum, maximum) => Math.min(maximum, Math.max(minimum, value));
  const rounded = (value) => Math.round(value * 1000) / 1000;

  function readCSV(text) {
    const source = String(text).replace(/^\uFEFF/, '');
    const rows = [];
    let row = [];
    let field = '';
    let quoted = false;
    let closedQuote = false;

    for (let index = 0; index < source.length; index += 1) {
      const char = source[index];
      if (quoted) {
        if (char === '"') {
          if (source[index + 1] === '"') { field += '"'; index += 1; }
          else { quoted = false; closedQuote = true; }
        } else { field += char; }
        continue;
      }
      if (char === '"') {
        if (field.trim() || closedQuote) throw new Error('CSV 따옴표 형식이 올바르지 않습니다.');
        field = ''; quoted = true;
      } else if (char === ',') {
        row.push(field); field = ''; closedQuote = false;
      } else if (char === '\n' || char === '\r') {
        if (char === '\r' && source[index + 1] === '\n') index += 1;
        row.push(field);
        if (row.some((value) => value.trim() !== '')) rows.push(row);
        row = []; field = ''; closedQuote = false;
      } else {
        if (closedQuote && char.trim()) throw new Error('CSV 따옴표 뒤에 잘못된 문자가 있습니다.');
        if (!closedQuote) field += char;
      }
    }
    if (quoted) throw new Error('CSV에 닫히지 않은 따옴표가 있습니다.');
    row.push(field);
    if (row.some((value) => value.trim() !== '')) rows.push(row);
    return rows;
  }

  function parseTimelineCSV(text) {
    const rows = readCSV(text);
    if (rows.length < 3) throw new Error('CSV에는 제목과 서로 다른 시각의 데이터가 2행 이상 필요합니다.');
    const fields = rows[0].map((value) => value.trim().toLowerCase());
    const timeIndex = fields.indexOf('time_sec');
    const scoreIndex = fields.indexOf('similarity_score');
    const scoredIndex = fields.indexOf('scored');
    if (timeIndex < 0 || scoreIndex < 0) throw new Error('time_sec, similarity_score 열이 필요합니다.');
    for (const required of ['time_sec', 'similarity_score', 'scored']) {
      if (fields.filter((field) => field === required).length > 1) throw new Error(`${required} 열이 중복되어 있습니다.`);
    }
    const unique = new Map();
    rows.slice(1).forEach((values, index) => {
      const line = index + 2;
      if (values.length !== fields.length) throw new Error(`${line}행의 열 개수가 제목과 다릅니다.`);
      const time = Number(values[timeIndex].trim());
      if (!values[timeIndex].trim() || !finite(time) || time < 0) throw new Error(`${line}행의 time_sec가 올바르지 않습니다.`);
      const rawScored = scoredIndex < 0 ? '1' : values[scoredIndex].trim().toLowerCase();
      if (!['0', '1', 'false', 'true'].includes(rawScored)) throw new Error(`${line}행의 scored가 올바르지 않습니다.`);
      const scored = rawScored === '1' || rawScored === 'true';
      const rawScore = values[scoreIndex].trim();
      const numericScore = Number(rawScore);
      if ((scored && !rawScore) || (rawScore && (!finite(numericScore) || numericScore < 0 || numericScore > 100))) {
        throw new Error(`${line}행의 similarity_score가 올바르지 않습니다.`);
      }
      unique.set(time, { time, score: scored ? numericScore : null, scored });
    });
    if (unique.size < 2) throw new Error('서로 다른 시각의 데이터가 2행 이상 필요합니다.');
    return [...unique.values()].sort((left, right) => left.time - right.time);
  }

  function buildDemoTimeline(duration = 30, player = 1) {
    const variant = player === 2 ? 2 : 1;
    const times = Array.from({ length: Math.floor(duration * 10) + 1 }, (_, index) => index / 10);
    if (times.at(-1) < duration - 1e-9) times.push(duration);
    const dips = variant === 1
      ? [{ at: 0.25, depth: 48, width: 0.024 }, { at: 0.59, depth: 55, width: 0.032 }, { at: 0.84, depth: 42, width: 0.022 }]
      : [{ at: 0.19, depth: 42, width: 0.028 }, { at: 0.59, depth: 44, width: 0.027 }, { at: 0.9, depth: 53, width: 0.024 }];
    return times.map((time) => {
      const position = time / duration;
      let score = (variant === 1 ? 93 : 89) + Math.sin(time * 1.8 + variant) * 3.4 + Math.cos(time * 0.57) * 2;
      for (const dip of dips) score -= dip.depth * Math.exp(-0.5 * ((position - dip.at) / dip.width) ** 2);
      return { time, score: rounded(clamp(score, 0, 100)), scored: true };
    });
  }

  function isScored(item) { return item && item.scored !== false && typeof item.score === 'number' && finite(item.score); }

  function summarizeTimeline(timeline) {
    let sum = 0, count = 0, peak = null;
    for (const item of timeline) {
      if (!isScored(item)) continue;
      sum += item.score;
      count += 1;
      peak = peak === null ? item.score : Math.max(peak, item.score);
    }
    return { average: count ? rounded(sum / count) : null, coverage: timeline.length ? count / timeline.length : 0, peak };
  }

  function getLoopBounds(time, duration, windowSeconds = 3) {
    const length = Math.min(duration, windowSeconds);
    const center = clamp(time, 0, duration);
    const start = clamp(center - length / 2, 0, duration - length);
    return { start, end: start + length };
  }

  function findWeakSegments(timeline, { threshold = 60, windowSeconds = 3 } = {}) {
    if (!timeline.length) return [];
    const sorted = [...timeline].sort((left, right) => left.time - right.time);
    const firstTime = sorted[0].time;
    const duration = sorted.at(-1).time - firstTime;
    if (!finite(duration) || duration <= 0) return [];
    const weak = sorted.filter((item) => isScored(item) && item.score < threshold);
    const candidates = [...weak].sort((left, right) => left.score - right.score || left.time - right.time);
    const chosen = [], covered = new Set();
    for (const lowest of candidates) {
      if (covered.has(lowest)) continue;
      const relative = getLoopBounds(lowest.time - firstTime, duration, windowSeconds);
      const bounds = { start: firstTime + relative.start, end: firstTime + relative.end };
      const samples = sorted.filter((item) => item.time >= bounds.start - 1e-9 && item.time <= bounds.end + 1e-9 && isScored(item));
      const scores = samples.map((item) => item.score);
      chosen.push({ ...bounds, score: rounded(scores.reduce((a, b) => a + b, 0) / scores.length), minScore: lowest.score, peakTime: lowest.time });
      for (const item of weak) {
        if (item.time >= bounds.start - 1e-9 && item.time <= bounds.end + 1e-9) covered.add(item);
      }
    }
    return chosen.sort((left, right) => left.start - right.start);
  }

  function scoreAt(timeline, time) {
    if (!timeline.length || !finite(time)) return null;
    let low = 0, high = timeline.length - 1;
    while (low < high) {
      const middle = Math.floor((low + high) / 2);
      if (timeline[middle].time < time) low = middle + 1;
      else high = middle;
    }
    const right = timeline[low], left = timeline[Math.max(0, low - 1)];
    const nearest = Math.abs(left.time - time) <= Math.abs(right.time - time) ? left : right;
    return isScored(nearest) ? nearest.score : null;
  }

  return { clamp, parseTimelineCSV, buildDemoTimeline, summarizeTimeline, findWeakSegments, getLoopBounds, scoreAt };
})();

const art = (() => {
  const THEMES = {
    purple: { top: '#371268', bottom: '#170d37', light: '#a35aff', line: '#9367d5' },
    pink: { top: '#741c65', bottom: '#250d39', light: '#fa63bb', line: '#d975c1' },
    cyan: { top: '#123b68', bottom: '#101a3e', light: '#47d5d5', line: '#527bb6' },
  };
  const TAU = Math.PI * 2;

  function polygon(ctx, points, fill, stroke = null, width = 1) {
    ctx.beginPath();
    points.forEach(([x, y], i) => (i ? ctx.lineTo(x, y) : ctx.moveTo(x, y)));
    ctx.closePath();
    if (fill) { ctx.fillStyle = fill; ctx.fill(); }
    if (stroke) { ctx.strokeStyle = stroke; ctx.lineWidth = width; ctx.stroke(); }
  }

  function line(ctx, points, color, width) {
    ctx.beginPath();
    points.forEach(([x, y], i) => (i ? ctx.lineTo(x, y) : ctx.moveTo(x, y)));
    ctx.strokeStyle = color; ctx.lineWidth = width; ctx.lineJoin = 'round'; ctx.lineCap = 'round'; ctx.stroke();
  }

  function ellipse(ctx, x, y, rx, ry, fill, rotation = 0) {
    ctx.beginPath(); ctx.ellipse(x, y, rx, ry, rotation, 0, TAU); ctx.fillStyle = fill; ctx.fill();
  }

  function star(ctx, x, y, size, color, rotation = 0) {
    ctx.save(); ctx.translate(x, y); ctx.rotate(rotation);
    polygon(ctx, [[0, -size], [size * 0.22, -size * 0.22], [size, 0], [size * 0.22, size * 0.22], [0, size], [-size * 0.22, size * 0.22], [-size, 0], [-size * 0.22, -size * 0.22]], color);
    ctx.restore();
  }

  function limb(ctx, a, b, width, color, light) {
    line(ctx, [a, b], '#f5f1ff', width + 7);
    line(ctx, [a, b], color, width);
    if (light) {
      const dx = b[0] - a[0], dy = b[1] - a[1], dist = Math.hypot(dx, dy) || 1, off = width * 0.22;
      line(ctx, [[a[0] - (dy / dist) * off, a[1] + (dx / dist) * off], [b[0] - (dy / dist) * off, b[1] + (dx / dist) * off]], light, width * 0.16);
    }
  }

  function extend(point, angle, length) { return [point[0] + Math.cos(angle) * length, point[1] + Math.sin(angle) * length]; }

  function shoe(ctx, point, side, color) {
    ctx.save(); ctx.translate(point[0], point[1]); ctx.rotate(side * -0.08);
    polygon(ctx, [[-14, -13], [14, -13], [18 + side * 9, -2], [24 + side * 13, 4], [24 + side * 13, 14], [-19, 14], [-19, 4]], color, '#fff8ff', 4);
    line(ctx, [[-15, 9], [side > 0 ? 33 : 17, 9]], '#23233b', 4);
    ctx.restore();
  }

  function dancer(ctx, x, floor, scale, time, style, error = false, phase = 0) {
    const beat = time * 3.9 + phase, sway = Math.sin(beat * 0.5) * 7, jump = (1 - Math.cos(beat)) * 5, look = style % 2;
    const cloth = look ? '#ff61be' : '#baf45e', clothDark = look ? '#c72a91' : '#6cbb49';
    const pants = look ? '#9658dd' : '#2b8b93', pantsLight = look ? '#ba85ed' : '#75d6cc', skin = '#f6ffff';
    ctx.save(); ctx.translate(x, floor - 169 * scale); ctx.scale(scale, scale); ctx.translate(sway, -jump); ctx.rotate(Math.sin(beat * 0.5) * 0.035);
    const hipL = [-21, 0], hipR = [21, 0], step = Math.sin(beat);
    const kneeL = [-34 - Math.max(0, step) * 29, 76 - Math.max(0, -step) * 17], kneeR = [34 + Math.max(0, -step) * 29, 76 - Math.max(0, step) * 17];
    const footL = [-40 - step * 26, 153 - Math.max(0, -step) * 17 + jump], footR = [40 - step * 26, 153 - Math.max(0, step) * 17 + jump];
    limb(ctx, hipL, kneeL, 37, pants, pantsLight); limb(ctx, kneeL, footL, 31, pants, pantsLight);
    limb(ctx, hipR, kneeR, 37, pants, pantsLight); limb(ctx, kneeR, footR, 31, pants, pantsLight);
    shoe(ctx, footL, -1, look ? '#c2ff73' : '#e8f7ff'); shoe(ctx, footR, 1, look ? '#c2ff73' : '#e8f7ff');
    const shoulderL = [-35, -92], shoulderR = [35, -92], wave = Math.sin(beat * 0.5);
    const elbowL = extend(shoulderL, -2.55 + wave * 0.55, 57), elbowR = extend(shoulderR, -0.7 + wave * 0.6, 57);
    const handL = extend(elbowL, -1.6 + Math.sin(beat * 0.5 + 0.7) * 0.9, 54), handR = extend(elbowR, -1.55 + Math.sin(beat * 0.5 - 0.7) * 0.95, 54);
    if (error) { elbowR[1] += 26; handR[1] += 49; }
    limb(ctx, shoulderL, elbowL, 29, cloth, look ? '#ffc1e1' : '#e4ffad'); limb(ctx, elbowL, handL, 20, skin, '#b7e6ee');
    limb(ctx, shoulderR, elbowR, 29, error ? '#ff6a7f' : cloth, look ? '#ffc1e1' : '#e4ffad'); limb(ctx, elbowR, handR, 20, error ? '#ff9aab' : skin, '#b7e6ee');
    ctx.beginPath(); ctx.moveTo(-17, -112); ctx.lineTo(-40, -96); ctx.quadraticCurveTo(-39, -57, -29, -18); ctx.lineTo(-33, 4); ctx.quadraticCurveTo(0, 13, 33, 4); ctx.lineTo(29, -18); ctx.quadraticCurveTo(39, -57, 40, -96); ctx.lineTo(17, -112); ctx.closePath();
    ctx.fillStyle = cloth; ctx.fill(); ctx.lineWidth = 4; ctx.strokeStyle = '#f6f7ff'; ctx.stroke();
    polygon(ctx, [[3, -100], [34, -90], [26, -20], [29, 0], [5, 4]], clothDark);
    limb(ctx, [0, -112], [0, -128], 21, skin, null);
    ctx.save(); ctx.translate(Math.sin(beat * 0.5) * 2, -151); ellipse(ctx, 0, 0, 26, 32, '#edfaff'); ctx.restore();
    ellipse(ctx, handL[0], handL[1] - 3, 12, 15, '#faffff', -0.4); ellipse(ctx, handR[0], handR[1] - 3, 12, 15, error ? '#ffbbc5' : '#faffff', 0.4);
    ctx.restore();
  }

  function background(ctx, width, height, time, theme, variant) {
    const p = THEMES[theme] || THEMES.purple;
    const bg = ctx.createLinearGradient(0, 0, width * 0.8, height);
    bg.addColorStop(0, p.top); bg.addColorStop(1, p.bottom);
    ctx.fillStyle = bg; ctx.fillRect(0, 0, width, height);
    const horizon = height * 0.72;
    const floor = ctx.createLinearGradient(0, horizon, 0, height);
    floor.addColorStop(0, '#120c2a55'); floor.addColorStop(1, '#100920dd');
    ctx.fillStyle = floor; ctx.fillRect(0, horizon, width, height - horizon);
    ctx.save(); ctx.globalAlpha = 0.25;
    for (let i = -6; i <= 6; i++) line(ctx, [[width * 0.5 + i * width * 0.04, horizon], [width * 0.5 + i * width * 0.22, height]], p.line, 1);
    for (let i = 0; i < 5; i++) { const y = horizon + (height - horizon) * (i / 4) ** 1.6; line(ctx, [[0, y], [width, y]], p.line, 1); }
    ctx.restore();
    star(ctx, width * 0.85, height * 0.2, height * 0.03, '#d2ffa8', time * 0.1);
    if (variant === 'hero') {
      const shade = ctx.createLinearGradient(0, 0, width * 0.67, 0);
      shade.addColorStop(0, '#1b0d3de8'); shade.addColorStop(0.67, '#220c43b0'); shade.addColorStop(1, '#220c4300');
      ctx.fillStyle = shade; ctx.fillRect(0, 0, width * 0.67, height);
    }
  }

  function drawStage(canvas, time = 0, options = {}) {
    if (!canvas || typeof canvas.getContext !== 'function') return;
    const ctx = canvas.getContext('2d', { alpha: false });
    if (!ctx) return;
    const { players = 2, variant = 'stage', theme = 'purple', error = false, player = 1 } = options;
    const rect = canvas.getBoundingClientRect?.();
    const cssWidth = Math.max(1, rect?.width || canvas.clientWidth || 800);
    const cssHeight = Math.max(1, rect?.height || canvas.clientHeight || cssWidth * 0.53);
    const dpr = Math.min(typeof window !== 'undefined' ? window.devicePixelRatio || 1 : 1, 1.5, 1200 / cssWidth);
    const targetWidth = Math.max(1, Math.round(cssWidth * dpr)), targetHeight = Math.max(1, Math.round(cssHeight * dpr));
    if (canvas.width !== targetWidth) canvas.width = targetWidth;
    if (canvas.height !== targetHeight) canvas.height = targetHeight;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    background(ctx, cssWidth, cssHeight, Number.isFinite(time) ? time : 0, theme, variant);
    const count = players === 1 ? 1 : 2;
    const positions = variant === 'hero' ? (count === 2 ? [0.665, 0.865] : [0.76]) : (count === 2 ? [0.34, 0.67] : [0.5]);
    const scale = Math.min(cssWidth / (variant === 'hero' ? 1300 : count === 2 ? 890 : 500), cssHeight / 420);
    const floor = cssHeight * 0.89;
    positions.forEach((pos, idx) => dancer(ctx, cssWidth * pos, floor, scale, Number.isFinite(time) ? time : 0, count === 1 ? player - 1 : idx, error && (count === 1 || idx === player - 1), idx * 0.35));
    ctx.setTransform(1, 0, 0, 1, 0, 0);
  }

  return { drawStage };
})();

const EMPTY_TRACK = { name: '', title: '안무를 선택하세요', artist: '아래 목록에서 안무를 고르거나 영상을 추가하세요', theme: 'purple', symbol: '♪' };
const TRACK_DETAILS = new Map([
  ['tellme', { theme: 'pink', level: 'NORMAL', bpm: 127, symbol: 'TM' }],
  ['pretty-girl', { theme: 'pink', symbol: 'PG' }],
]);

const DANCE_CATALOG_STORAGE_KEY = 'syncstage_dance_catalog_v1';

function buildCatalogMap(playable) {
  return new Map((playable || []).map((item) => [item.name, {
    ...item, theme: 'purple', symbol: '♪', ...TRACK_DETAILS.get(item.name),
    title: item.title || item.name,
    artist: item.artist || '가수 미상',
  }]));
}

async function fetchDanceTracks(forceRefresh = false) {
  const url = forceRefresh ? '/api/dance/library?refresh=1' : '/api/dance/library';
  let response;
  for (let attempt = 0; attempt < 2; attempt++) {
    try {
      response = await fetch(url, { cache: 'no-store' });
      if (response.ok) break;
    } catch (err) {
      if (attempt === 1) throw err;
    }
    if (attempt === 0) await new Promise((r) => setTimeout(r, 350));
  }
  if (!response || !response.ok) throw new Error();
  const { items } = await response.json();
  const playable = items.filter((item) => item.has_video);
  try {
    sessionStorage.setItem(DANCE_CATALOG_STORAGE_KEY, JSON.stringify(playable));
  } catch {}
  return buildCatalogMap(playable);
}

export function createDanceModule({ createAvatarPractice, decodeUploadedPoses, createVideoAlignment }) {
  const { clamp, parseTimelineCSV, buildDemoTimeline, summarizeTimeline, findWeakSegments, getLoopBounds, scoreAt } = engine;
  const { drawStage } = art;

  let transitionTimer = null;
  let lastAvatarHud = -Infinity;
  let cameraGeneration = 0;
  let replayGeneration = 0;
  let settingsApplyResults = false;
  let fileGeneration = 0;
  let analysisRevision = 0;

  const emptyTimeline = Object.freeze([]);
  const demoCache = new Map();
  const fileVersions = {};
  let catalogItems = new Map();
  let catalogLoaded = false;
  try {
    const savedCatalog = sessionStorage.getItem(DANCE_CATALOG_STORAGE_KEY);
    if (savedCatalog) {
      const parsed = JSON.parse(savedCatalog);
      if (Array.isArray(parsed) && parsed.length) {
        catalogItems = buildCatalogMap(parsed);
      }
    }
  } catch {}
  let poseSettingsCache = null;

  function poseSummaryLabel(cfg) {
    if (!cfg) return '⚙ 포즈 모델 · 카메라 설정';
    const m = (cfg.models || []).find((item) => item.id === cfg.effective_model);
    const modelName = m ? m.label : cfg.effective_model || '자동';
    const camCount = Number(cfg.camera_count || (cfg.camera_mode === 'dual' ? 2 : 1));
    const camText = `카메라 ${camCount}대`;
    return `⚙ ${modelName} · ${camText}`;
  }

  async function loadPoseSettings(force = false) {
    if (poseSettingsCache && !force) {
      const btn = $('#d-pose-summary-btn');
      if (btn) btn.textContent = poseSummaryLabel(poseSettingsCache);
      return poseSettingsCache;
    }
    try {
      const url = force ? '/api/dance/pose-settings?probe_cameras=1' : '/api/dance/pose-settings';
      let resp;
      for (let attempt = 0; attempt < 2; attempt++) {
        try {
          resp = await fetch(url, { cache: 'no-store' });
          if (resp.ok) break;
        } catch {
          if (attempt === 1) return null;
        }
        if (attempt === 0) await new Promise((r) => setTimeout(r, 350));
      }
      if (!resp || !resp.ok) return null;
      poseSettingsCache = await resp.json();
      const btn = $('#d-pose-summary-btn');
      if (btn) btn.textContent = poseSummaryLabel(poseSettingsCache);
      return poseSettingsCache;
    } catch {
      return null;
    }
  }

  function renderCameraGuideSVG(count) {
    const camCount = Math.max(1, Math.min(10, Number(count) || 1));
    const cx = 260;
    const cy = 128;
    const radius = 88;
    const anglesDeg = [];
    if (camCount === 1) {
      anglesDeg.push(0);
    } else if (camCount === 2) {
      anglesDeg.push(0, 52);
    } else {
      const span = Math.min(240, 90 + (camCount - 2) * 20);
      const startDeg = -span / 2;
      const step = span / (camCount - 1);
      for (let i = 0; i < camCount; i++) {
        anglesDeg.push(startDeg + i * step);
      }
    }

    const camSvg = anglesDeg.map((deg, idx) => {
      const rad = ((deg - 90) * Math.PI) / 180;
      const x = cx + radius * Math.cos(rad);
      const y = cy + radius * Math.sin(rad);
      const isMain = idx === 0;
      const color = isMain ? '#d9ff3f' : '#4de8f4';
      const coneLen = 102;
      const spread = camCount <= 2 ? 0.34 : 0.24;
      const dirToCenter = Math.atan2(cy - y, cx - x);
      const p1x = x + coneLen * Math.cos(dirToCenter - spread);
      const p1y = y + coneLen * Math.sin(dirToCenter - spread);
      const p2x = x + coneLen * Math.cos(dirToCenter + spread);
      const p2y = y + coneLen * Math.sin(dirToCenter + spread);
      const rot = (dirToCenter * 180) / Math.PI + 90;
      return `
        <polygon class="dr-fov-cone" points="${x.toFixed(1)},${y.toFixed(1)} ${p1x.toFixed(1)},${p1y.toFixed(1)} ${p2x.toFixed(1)},${p2y.toFixed(1)}" fill="${color}" fill-opacity="${isMain ? '0.18' : '0.12'}" style="animation-delay:${(idx * 0.2).toFixed(2)}s" />
        <line class="dr-beam-line" x1="${x.toFixed(1)}" y1="${y.toFixed(1)}" x2="${cx}" y2="${cy}" stroke="${color}" stroke-width="1.3" stroke-opacity="0.65" />
        <g transform="translate(${x.toFixed(1)},${y.toFixed(1)}) rotate(${rot.toFixed(1)})">
          <rect x="-11" y="-6" width="22" height="12" rx="4" fill="${color}" />
          <circle cx="0" cy="0" r="2.8" fill="#101218" />
        </g>
        <text x="${(x + (x - cx) * 0.22).toFixed(1)}" y="${(y + (y - cy) * 0.22 + 3).toFixed(1)}" text-anchor="middle" fill="${color}" font-size="9.5" font-weight="800">${isMain ? '1(정면)' : idx + 1}</text>
      `;
    }).join('');

    return `
      <svg class="dr-guide-svg" viewBox="0 0 520 230" role="img" aria-label="${camCount}대 카메라 설치 가이드">
        <rect x="14" y="10" width="492" height="210" rx="14" fill="#141822" stroke="rgba(255,255,255,0.09)" />
        <circle cx="${cx}" cy="${cy}" r="${radius}" fill="none" stroke="rgba(255,255,255,0.07)" stroke-dasharray="4 4" />
        ${camSvg}
        <g class="dr-dancer-anim">
          <circle cx="${cx}" cy="${cy}" r="13" fill="#1d2332" stroke="#d9ff3f" stroke-width="2.2" />
          <line x1="${cx - 18}" y1="${cy}" x2="${cx + 18}" y2="${cy}" stroke="#d9ff3f" stroke-width="3" stroke-linecap="round" />
          <circle cx="${cx}" cy="${cy}" r="4.5" fill="#ffffff" />
        </g>
        <text x="${cx}" y="208" text-anchor="middle" fill="#cfd6e6" font-size="11" font-weight="700">댄서 위치 (거리 2.0 ~ 2.5m · 카메라 ${camCount}대 배치)</text>
      </svg>
      <div class="dr-guide-tips">
        <div class="dr-guide-tip"><strong style="color:#d9ff3f;">정면 메인 카메라 1</strong><br>전신이 모두 들어오도록 2.0~2.5m 거리에 수평(높이 110~140cm)으로 두세요.</div>
        <div class="dr-guide-tip"><strong style="color:#4de8f4;">${camCount > 1 ? `보조 카메라 2~${camCount} (${camCount - 1}대)` : '다중 카메라 확장 (최대 10대)'}</strong><br>${camCount > 1 ? '좌우 45~120° 반원형으로 분산 배치하면 회전 시 가려지는 손·발 관절 신뢰도를 자동 보정합니다.' : 'USB 허브·웹캠을 추가 연결하면 최대 10대까지 다각도 가려짐 보정을 사용할 수 있습니다.'}</div>
      </div>
    `;
  }

  async function openPoseSettingsModal() {
    let modal = $('#dr-pose-modal');
    if (!modal) {
      modal = document.createElement('div');
      modal.id = 'dr-pose-modal';
      modal.className = 'dr-modal-backdrop';
      modal.hidden = true;
      document.body.appendChild(modal);
    }
    modal.innerHTML = `<div class="dr-modal-card"><p style="color:#9ba1b0;font-size:13px;">하드웨어 및 카메라 정보를 불러오는 중...</p></div>`;
    modal.hidden = false;

    const data = await loadPoseSettings(true);
    if (!data) {
      modal.innerHTML = `<div class="dr-modal-card"><div class="dr-modal-head"><h3>포즈 모델 · 카메라 설정</h3><button type="button" class="dr-modal-close" id="dr-pose-close">✕ 닫기</button></div><p style="color:#ff8d8d;">설정을 불러오지 못했습니다.</p></div>`;
      modal.querySelector('#dr-pose-close')?.addEventListener('click', () => { modal.hidden = true; });
      return;
    }

    const maxCams = Number(data.max_cameras || 10);
    let selectedModel = data.model || 'auto';
    let selectedCamCount = Math.max(1, Math.min(maxCams, Number(data.camera_count || 1)));
    let selectedCamIds = Array.isArray(data.camera_ids) ? [...data.camera_ids] : [data.primary_camera || 'auto'];

    const renderBody = (cfgData) => {
      const cams = cfgData.cameras || [];
      const connectedCount = cams.length;
      if (connectedCount > 0 && selectedCamCount > connectedCount) {
        selectedCamCount = connectedCount;
      } else if (connectedCount === 0) {
        selectedCamCount = 1;
      }

      while (selectedCamIds.length < selectedCamCount) {
        const idx = selectedCamIds.length;
        selectedCamIds.push(cams[idx]?.id || cams[0]?.id || 'auto');
      }

      const camOptions = (slotIdx, selectedVal) => {
        const opts = [];
        if (slotIdx === 0) {
          opts.push(`<option value="auto" ${selectedVal === 'auto' ? 'selected' : ''}>자동 선택 (기본 정면 카메라)</option>`);
        }
        for (const c of cams) {
          opts.push(`<option value="${esc(c.id)}" ${selectedVal === c.id ? 'selected' : ''}>${esc(c.label)}</option>`);
        }
        if (opts.length === 0) opts.push(`<option value="auto">연결된 카메라 없음</option>`);
        return opts.join('');
      };

      const renderCamDropdowns = () => {
        const rows = [];
        for (let i = 0; i < selectedCamCount; i++) {
          rows.push(`
            <div>
              <label class="dr-section-label" for="dr-cam-slot-${i}" style="margin-top:4px;">${i === 0 ? '카메라 1 (정면 메인)' : `카메라 ${i + 1} (측면/다각도 보조)`}</label>
              <select class="dr-select dr-cam-slot" data-slot="${i}" id="dr-cam-slot-${i}">${camOptions(i, selectedCamIds[i] || 'auto')}</select>
            </div>
          `);
        }
        return rows.join('');
      };

      const pillsHtml = Array.from({ length: maxCams }, (_, i) => {
        const n = i + 1;
        const disabled = n > 1 && n > connectedCount;
        return `<button type="button" class="dr-cam-pill ${selectedCamCount === n ? 'is-active' : ''}" data-cam-count="${n}" ${disabled ? 'disabled title="연결된 카메라 수 부족"' : ''}>${n}대</button>`;
      }).join('');

      modal.innerHTML = `
        <div class="dr-modal-card" role="dialog" aria-modal="true" aria-labelledby="dr-pose-title">
          <div class="dr-modal-head">
            <div>
              <span class="eyebrow">POSE &amp; MULTI-CAMERA SETTINGS</span>
              <h3 id="dr-pose-title" style="margin-top:4px;font-size:19px;">포즈 모델 · 다중 카메라 설정</h3>
            </div>
            <button type="button" class="dr-modal-close" id="dr-pose-close">✕ 닫기</button>
          </div>

          <div class="dr-hw-banner">
            <span>💻 <strong>${esc(cfgData.recommended_reason || '현재 시스템 사양')}</strong> · 자동 선택 시 <strong>${esc((cfgData.models.find((x) => x.id === cfgData.recommended_model) || {}).label || cfgData.recommended_model)}</strong> 사용</span>
          </div>

          <span class="dr-section-label">1. 포즈 인식 모델 (미지원 모델은 자동 비활성화)</span>
          <div class="dr-model-grid">
            <button type="button" class="dr-choice-card ${selectedModel === 'auto' ? 'is-active' : ''}" data-model="auto">
              <div class="dr-choice-title">
                <span>자동 (사양 맞춤 추천)</span>
                <span class="dr-badge-rec">추천</span>
              </div>
              <span class="dr-choice-desc">GPU/CPU 사양에 맞춰 최적 모델 자동 선택</span>
            </button>
            ${(cfgData.models || []).map((m) => `
              <button type="button" class="dr-choice-card ${selectedModel === m.id ? 'is-active' : ''} ${!m.supported ? 'is-disabled' : ''}" data-model="${esc(m.id)}" ${!m.supported ? 'disabled' : ''}>
                <div class="dr-choice-title">
                  <span>${esc(m.label)}</span>
                  ${!m.supported
                    ? `<span class="dr-badge-disabled">${esc(m.reason || '미지원')}</span>`
                    : m.recommended
                      ? `<span class="dr-badge-rec">사양 추천</span>`
                      : ''}
                </div>
                <span class="dr-choice-desc">${esc(m.desc)}</span>
              </button>
            `).join('')}
          </div>

          <div style="display:flex;align-items:center;justify-content:space-between;margin:14px 0 8px;">
            <span class="dr-section-label" style="margin:0;">2. 카메라 대수 (연결됨: ${cams.length}대 · 최대 ${maxCams}대)</span>
            <button type="button" class="dr-modal-close" id="dr-cam-refresh" style="font-size:11px;padding:4px 10px;">🔄 카메라 다시 찾기</button>
          </div>
          <div class="dr-cam-pills">${pillsHtml}</div>

          <div class="dr-cam-selects" id="dr-cam-selects">${renderCamDropdowns()}</div>

          <span class="dr-section-label">3. 카메라 설치 가이드</span>
          <div class="dr-guide-box" id="dr-cam-guide">${renderCameraGuideSVG(selectedCamCount)}</div>

          <div class="dr-modal-foot">
            <span id="dr-pose-save-status" style="font-size:12px;color:#9ba1b0;">모델 변경 시 다음 연습·전처리부터 즉시 적용됩니다.</span>
            <div style="display:flex;gap:8px;">
              <button type="button" class="button secondary small" id="dr-pose-cancel">취소</button>
              <button type="button" class="button primary small" id="dr-pose-save">저장하기</button>
            </div>
          </div>
        </div>
      `;

      const bindSlotListeners = () => {
        modal.querySelectorAll('.dr-cam-slot').forEach((sel) => {
          sel.addEventListener('change', (e) => {
            const idx = Number(sel.dataset.slot);
            selectedCamIds[idx] = e.target.value;
          });
        });
      };
      bindSlotListeners();

      modal.querySelector('#dr-pose-close')?.addEventListener('click', () => { modal.hidden = true; });
      modal.querySelector('#dr-pose-cancel')?.addEventListener('click', () => { modal.hidden = true; });

      modal.querySelectorAll('[data-model]').forEach((btn) => {
        btn.addEventListener('click', () => {
          if (btn.disabled) return;
          selectedModel = btn.dataset.model;
          modal.querySelectorAll('[data-model]').forEach((b) => b.classList.toggle('is-active', b === btn));
        });
      });

      modal.querySelectorAll('[data-cam-count]').forEach((btn) => {
        btn.addEventListener('click', () => {
          if (btn.disabled) return;
          selectedCamCount = Number(btn.dataset.camCount);
          while (selectedCamIds.length < selectedCamCount) {
            const idx = selectedCamIds.length;
            selectedCamIds.push(cams[idx]?.id || cams[0]?.id || 'auto');
          }
          modal.querySelectorAll('[data-cam-count]').forEach((b) => b.classList.toggle('is-active', b === btn));
          const selectsWrap = modal.querySelector('#dr-cam-selects');
          if (selectsWrap) {
            selectsWrap.innerHTML = renderCamDropdowns();
            bindSlotListeners();
          }
          const guide = modal.querySelector('#dr-cam-guide');
          if (guide) guide.innerHTML = renderCameraGuideSVG(selectedCamCount);
        });
      });

      modal.querySelector('#dr-cam-refresh')?.addEventListener('click', async () => {
        const refreshed = await loadPoseSettings(true);
        if (refreshed) renderBody(refreshed);
      });

      modal.querySelector('#dr-pose-save')?.addEventListener('click', async () => {
        const saveBtn = modal.querySelector('#dr-pose-save');
        const statusEl = modal.querySelector('#dr-pose-save-status');
        saveBtn.disabled = true;
        saveBtn.textContent = '저장 중...';
        try {
          const resp = await fetch('/api/dance/pose-settings', {
            method: 'PUT',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({
              model: selectedModel,
              camera_count: selectedCamCount,
              camera_ids: selectedCamIds.slice(0, selectedCamCount),
            }),
          });
          if (!resp.ok) throw new Error('저장 실패');
          poseSettingsCache = await resp.json();
          catalogLoaded = false;
          const summaryBtn = $('#d-pose-summary-btn');
          if (summaryBtn) summaryBtn.textContent = poseSummaryLabel(poseSettingsCache);
          modal.hidden = true;
          if (state.view === 'home') home();
        } catch {
          if (statusEl) statusEl.textContent = '설정을 저장하지 못했습니다.';
          saveBtn.disabled = false;
          saveBtn.textContent = '저장하기';
        }
      });
    };

    renderBody(data);
    modal.onclick = (e) => { if (e.target === modal) modal.hidden = true; };
  }
  const getSong = () => catalogItems.get(state.assets.reference?.libraryName || state.song) || EMPTY_TRACK;
  let pendingSongButton = null;

  const timelineFor = (p) => {
    if (state.csv[p]) return state.csv[p];
    if (state.custom) return emptyTimeline;
    const duration = Math.min(state.resultDuration, state.demoDuration);
    const key = `${state.demoDuration}:${duration}:${p}`;
    if (!demoCache.has(key)) {
      const fullKey = `${state.demoDuration}:full:${p}`;
      if (!demoCache.has(fullKey)) demoCache.set(fullKey, buildDemoTimeline(state.demoDuration, p));
      const full = demoCache.get(fullKey);
      const rows = full.filter((r) => r.time <= duration);
      if (duration > 0 && rows.at(-1)?.time < duration) rows.push({ time: duration, score: scoreAt(full, duration), scored: true });
      demoCache.set(key, rows);
    }
    return demoCache.get(key);
  };

  const datasetDuration = () =>
    Math.max(...[1, 2].slice(0, state.players).map((p) => timelineFor(p).at(-1)?.time || 0), state.custom ? 0 : state.resultDuration);

  const modeLabel = () =>
    state.csv[1] || state.csv[2]
      ? 'AI 분석 결과'
      : state.inputSource === 'camera'
        ? '1인 아바타 연습'
        : state.custom
          ? '내 영상 · 채점 전'
          : '영상 비교';

  const scoreText = (v) => (v == null ? '—' : Number(v).toFixed(1));

  function mediaHTML(asset, id, classes = '') {
    return asset
      ? `<video id="${id}" class="${classes}" src="${esc(asset.url)}" data-offset="${asset.offset || 0}" playsinline preload="auto" muted></video>`
      : '';
  }

  function syncInputSourceUI() {
    $('#dlg-src-demo')?.classList.toggle('active', state.inputSource === 'demo');
    $('#dlg-src-camera')?.classList.toggle('active-cyan', state.inputSource === 'camera');
  }

  function home() {
    stopStage();
    changeView('home');
    const song = getSong();
    const isCam = state.inputSource === 'camera';
    const reference = state.assets.reference;
    const serverSong = catalogItems.get(reference?.libraryName);

    $('#app').innerHTML = `
      <div class="intro">
        <div>
          <span class="eyebrow">DANCE LOUNGE · YOUR STAGE</span>
          <h1>오늘의 댄스방, 너의 것.</h1>
          <p>좋아하는 안무를 고르고, 나만의 리듬을 시작해 보세요.</p>
        </div>
        <button class="text-button" data-action="help">플레이 가이드 <span>↗</span></button>
      </div>

      <div class="home-grid">
        <section class="hero" aria-label="댄스 스테이지 미리보기">
          <canvas id="hero-canvas" aria-label="네온 무대 위 댄서"></canvas>
          <div class="hero-copy">
            <span class="pill"><i></i> DANCE ROOM</span>
            <h2>PLAY.<br>SYNC.<br><em>SHINE.</em></h2>
            <p>혼자 몰입하고, 함께 빛나고.<br>한 번 더 출 때마다 더 나다운 춤.</p>
          </div>
          <span class="hero-sticker">LET'S DANCE! ✦</span>
        </section>

        <aside class="session-panel" aria-label="댄스방 설정">
          <div class="session-top">
            <span class="micro-label">SELECTED TRACK</span>
            <span class="mini-wave"><i></i><i></i><i></i><i></i></span>
          </div>
          <div class="track-selected">
            <span class="mini-cover ${song.theme}" id="d-side-cover">${reference ? '↗' : '♪'}</span>
            <div style="min-width:0;">
              <h3 id="d-side-title" style="overflow:hidden;text-overflow:ellipsis;white-space:nowrap;">${esc(serverSong ? serverSong.title : reference ? reference.name : '안무를 선택하세요')}</h3>
              <p id="d-side-meta" style="overflow:hidden;text-overflow:ellipsis;white-space:nowrap;">${esc(serverSong ? (serverSong.artist || '기준 안무') : reference ? '직접 선택한 안무 영상' : '아래 목록에서 안무를 눌러주세요')}</p>
            </div>
          </div>
          <div class="track-details" id="d-side-details">
            <span>${reference ? formatTime(reference.duration) : Number.isFinite(serverSong?.duration) ? formatTime(serverSong.duration) : '--:--'}</span>
            ${serverSong?.fps ? `<span>${Math.round(serverSong.fps)} FPS</span>` : ''}
            <span class="difficulty">${serverSong ? (serverSong.has_csv ? '관절 추출 완료' : '첫 실행 시 추출') : reference ? 'MY TRACK' : '선택 전'}</span>
          </div>
          <hr>
          <span class="micro-label mode-label">INPUT SOURCE</span>
          <div class="mode-options" style="margin-bottom: 12px;">
            <button data-action="input-source" data-value="demo" class="mode-option ${!isCam ? 'active' : ''}" aria-pressed="${!isCam}">${icon('spark')} 영상 비교</button>
            <button data-action="input-source" data-value="camera" class="mode-option ${isCam ? 'active-cyan' : ''}" aria-pressed="${isCam}">${icon('camera')} 1인 아바타 연습</button>
          </div>
          ${
            isCam
              ? ''
              : `<span class="micro-label mode-label">CHOOSE YOUR MODE</span>
          <div class="mode-options">
            <button data-action="mode" data-value="1" class="mode-option ${state.players === 1 ? 'active' : ''}" aria-pressed="${state.players === 1}">${icon('person')} 솔로 플레이</button>
            <button data-action="mode" data-value="2" class="mode-option ${state.players === 2 ? 'active' : ''}" aria-pressed="${state.players === 2}">${icon('duo')} 듀오 배틀</button>
          </div>`
          }
          <p class="position-note">${isCam ? '손발이 점선 안에 잡히면 3초 카운트다운 후 자동으로 시작해요.' : state.players === 1 ? '내 페이스로, 나만의 기록에 도전하세요.' : 'P1은 왼쪽, P2는 오른쪽. 함께 무대를 채워요.'}</p>
          <button type="button" class="button secondary small full" data-action="pose-settings" id="d-pose-summary-btn" style="margin-bottom:8px;">${esc(poseSummaryLabel(poseSettingsCache))}</button>
          <button class="button primary full" id="d-enter-stage" data-action="start" ${(isCam ? !reference : (!reference && !state.assets.player1 && !state.csv[1])) ? 'disabled' : ''}>${isCam ? '아바타 연습 입장' : '댄스룸 입장'} <span>↗</span></button>
          ${isCam ? '<button class="button secondary small full" data-action="avatar-check" style="margin-top:8px">카메라 점검</button>' : ''}
        </aside>
      </div>

      <div class="section-head">
        <div class="section-title"><h2>나의 다음 트랙</h2><span>FIND YOUR GROOVE</span></div>
        <div class="section-actions">
          <button class="text-button" data-action="refresh-dance-library" title="안무 폴더 목록 다시 읽기">↻ 목록 새로고침</button>
          <button class="text-button" data-action="settings">＋ 내 영상 추가 / 설정</button>
        </div>
      </div>

      <div class="dance-catalog-grid">
        <div class="dance-song-list" id="dance-song-list" role="group" aria-label="연습할 댄스 곡" aria-busy="true"></div>
        <aside class="session-panel" aria-label="안무 전처리">
          <div class="session-top">
            <span class="micro-label">PREPROCESS DANCE</span>
            <span class="status-pill">관절 추출</span>
          </div>
          <h3 style="font-size:16px; margin-bottom:6px;">안무 전처리</h3>
          <p class="position-note" style="margin-top:0;">안무 영상을 올리면 관절 좌표를 미리 추출해 <code>library/dance/</code>에 등록합니다.</p>
          <div style="display:flex; flex-direction:column; gap:8px; margin-bottom:12px;">
            <label class="button secondary small full" style="justify-content:space-between;">
              <span id="d-prep-video-label" style="overflow:hidden;text-overflow:ellipsis;white-space:nowrap;">안무 영상 선택 (MP4 · MOV · WebM)</span>
              <span>↗</span>
              <input type="file" id="d-prep-video" accept=".mp4,.mov,.avi,.mkv,.webm,.m4v,video/*" hidden>
            </label>
          </div>
          <div id="d-prep-progress-wrap" hidden style="margin-bottom:12px;">
            <div style="display:flex; justify-content:space-between; font-size:11px; color:var(--lime); font-weight:700; margin-bottom:5px;">
              <span id="d-prep-stage">준비 중...</span>
              <span id="d-prep-pct">0%</span>
            </div>
            <div class="kr-gauge"><i id="d-prep-bar" style="width:0%;"></i></div>
            <div style="display:flex; justify-content:space-between; font-size:10px; color:var(--muted); margin-top:5px;">
              <span id="d-prep-elapsed">경과 00:00</span>
            </div>
          </div>
          <p id="d-prep-status" class="position-note" style="margin:0 0 12px; color:var(--cyan);">파일 이름으로 폴더를 만들어 자동 저장합니다.</p>
          <button type="button" class="button primary full" id="d-prep-submit" data-action="dance-prepare">
            ⚡ 안무 전처리 실행
          </button>
        </aside>
      </div>

    `;
    loadPoseSettings();
    const prepInput = $('#d-prep-video');
    if (prepInput) {
      prepInput.onchange = () => {
        const file = prepInput.files?.[0];
        const lbl = $('#d-prep-video-label');
        if (lbl) lbl.textContent = file ? file.name : '안무 영상 선택 (MP4 · MOV · WebM)';
      };
    }
    loadSongList($('#dance-song-list'));
  }

  function renderSongListItems(list, items) {
    if (!list || !list.isConnected) return;
    const tracks = [...items.values()];
    list.innerHTML = tracks.map((song) => `
      <button type="button" class="dance-song-row" data-action="song" data-value="${esc(song.name)}"
        ${state.assets.reference?.libraryName === song.name ? 'aria-current="true"' : ''}>
        <strong>${esc(song.title)}</strong><span>${esc(song.artist)}${Number.isFinite(song.duration) ? ' · ' + formatTime(song.duration) : ''}</span>
      </button>`).join('');
    if (!tracks.length) list.textContent = '등록된 안무 영상이 없어요.';
    list.setAttribute('aria-busy', 'false');
    syncDanceSessionUI();
  }

  async function loadSongList(list, forceRefresh = false) {
    if (!list) return;
    if (catalogItems.size > 0 && !forceRefresh) {
      renderSongListItems(list, catalogItems);
      if (catalogLoaded) return;
    } else if (forceRefresh || catalogItems.size === 0) {
      list.textContent = '안무 영상을 불러오는 중…';
    }
    let items;
    try {
      items = await fetchDanceTracks(forceRefresh);
    } catch {
      if (list.isConnected && catalogItems.size === 0) {
        list.setAttribute('aria-busy', 'false');
        list.innerHTML = '<p>서버 안무 목록을 불러오지 못했어요. <button class="text-button" data-action="refresh-dance-library">다시 확인</button></p>';
      }
      return;
    }
    catalogItems = items;
    catalogLoaded = true;
    renderSongListItems(list, items);
  }

  function stage() {
    if (state.inputSource === 'camera') {
      if (!state.assets.reference) {
        openSettings();
        toast('아바타 연습에 사용할 기준 안무 영상을 먼저 선택하세요.');
        return;
      }
      openAvatarStage();
      return;
    }
    if (!state.assets.reference && !state.assets.player1 && !state.csv[1]) {
      openSettings();
      toast('비교할 기준 영상과 내 영상을 먼저 선택해 주세요.');
      return;
    }
    stopStage();
    // Uploaded pose tracks and the original clips share the selected start offsets.
    // A USB-camera result belongs only to that finished camera session.
    if (state.practiceResult) {
      clearPracticeResult();
      state.csv = { 1: null, 2: null };
      state.csvNames = {};
    }
    changeView('stage');
    state.stageTime = 0;
    const refAsset = replayReferenceAsset();
    const uploadedPlayer = state.assets.player1 && { ...state.assets.player1, offset: -(state.resultAlignment?.player1 ?? 0) };
    state.stageDuration = refAsset ? refAsset.duration + refAsset.offset
      : Math.max(uploadedPlayer?.duration || 0, state.assets.player2?.duration || 0) || 30;
    if (state.avatarReplay && uploadedPlayer) state.stageDuration = Math.min(state.stageDuration, uploadedPlayer.duration + uploadedPlayer.offset);
    if (state.resultAlignment?.player1_duration > 0) state.stageDuration = Math.min(state.stageDuration, state.resultAlignment.player1_duration);
    state.countdown = 3;
    state.resultDuration = state.stageDuration;
    state.demoDuration = state.stageDuration;
    state.resultReady = false;
    demoCache.clear();
    if (!state.assets.reference && !state.assets.player1 && !state.csv[1] && !state.csv[2]) state.custom = false;
    const song = getSong();
    $('#app').innerHTML = `
      <div class="page-top">
        <button class="back-link" data-action="home">← 댄스방으로</button>
        <div class="stage-track"><div><h1>${state.assets.reference ? '나의 댄스 스테이지' : esc(song.title)}</h1><p>${state.players === 2 ? '2인 영상 비교' : '1인 연습'}</p></div><span class="status-pill" id="stage-source">${modeLabel()}</span></div>
        <button class="icon-btn" data-action="fullscreen" aria-label="전체 화면">⛶</button>
      </div>
      <section class="arena" id="arena">
        <canvas id="stage-canvas" aria-label="안무 가이드 애니메이션" ${refAsset ? 'hidden' : ''}></canvas>
        ${mediaHTML(refAsset, 'stage-reference', 'reference-video')}
        <div class="arena-hud">
          <div class="player-hud"><span class="player-token">P1</span><div><small>PLAYER ONE</small><strong id="hud-p1">—</strong></div></div>
          <div class="hud-center">${state.custom ? 'PRACTICE STAGE' : 'DEMO STAGE'}</div>
          ${state.players === 2 ? '<div class="player-hud p2"><span class="player-token">P2</span><div><small>PLAYER TWO</small><strong id="hud-p2">—</strong></div></div>' : '<span></span>'}
        </div>
        <div class="stage-judge" id="stage-judge">READY?<small>MAKE YOUR MOVE</small></div>
        <div class="stage-camera"><canvas id="camera-demo" ${uploadedPlayer ? 'hidden' : ''}></canvas>${mediaHTML(uploadedPlayer, 'stage-player1')}<span class="stage-camera-label"><i></i>${uploadedPlayer ? '플레이어 1' : 'PLAYER 1'}</span></div>
        <div class="arena-progress"><i id="stage-progress"></i></div>
        <div class="countdown" id="countdown">3<small>준비</small></div>
      </section>
      <div class="stage-controls">
        <div><button class="icon-btn" data-action="stage-pause" id="stage-pause" aria-label="일시정지" disabled>Ⅱ</button><span class="stage-timer" id="stage-timer">00:00 / ${formatTime(state.stageDuration)}</span>${state.avatarReplay ? referenceViewButtons('upload-stage-view', state.referenceView) : ''}</div>
        <div><button class="button ghost small" data-action="sound" id="sound-toggle">${state.sound ? '♪ 사운드 켜짐' : '♪ 사운드 끄기'}</button><button class="button secondary small" data-action="camera">아바타 연습</button><button class="button primary small" data-action="finish" id="finish-button" disabled>결과 보기 ↗</button></div>
      </div>${state.avatarReplay ? '<p id="uploaded-stage-status" class="stage-note"></p>' : refAsset && uploadedPlayer
        ? '<p class="stage-note">실제 동작을 애니메이션으로 보려면 두 영상을 먼저 분석하세요. <button class="text-button" data-action="settings">AI 채점 설정</button></p>' : ''}`;
    for (const video of document.querySelectorAll('#stage-reference,#stage-player1')) {
      const start = -mediaOffset(video);
      if (start > 0) video.currentTime = start;
    }
    const generation = ++cameraGeneration;
    function countdown() {
      transitionTimer = setTimeout(() => {
        if (generation !== cameraGeneration || state.view !== 'stage') return;
        state.countdown--;
        if (state.countdown > 0) {
          $('#countdown').innerHTML = `${state.countdown}<small>준비</small>`;
          countdown();
        } else {
          $('#countdown').remove();
          startStagePlayback();
        }
      }, 1000);
    }
    countdown();
  }

  function referenceViewButtons(action, view) {
    const label = action === 'upload-stage-view' || (action === 'replay-reference-view' && !state.practiceResult)
      ? '기준과 플레이어 표시' : '기준 안무 표시';
    return `<div class="reference-choice" role="group" aria-label="${label}">
      <button class="button secondary small" data-action="${action}" data-value="video" aria-pressed="${view === 'video'}">원본 영상</button>
      <button class="button secondary small" data-action="${action}" data-value="avatar" aria-pressed="${view === 'avatar'}">애니메이션</button>
      <button class="button secondary small" data-action="${action}" data-value="both" aria-pressed="${view === 'both'}">둘 다 보기</button>
    </div>`;
  }

  const avatar = createAvatarPractice({
    getElements: () => ({
      video: $('#stage-reference'),
      referenceCanvas: $('#avatar-reference'),
      playerCanvas: $('#avatar-player'),
      cameraPreview: $('#avatar-camera-preview'),
      previewOverlay: $('#avatar-preview-overlay'),
    }),
    onStatus: ({
      message,
      fullBody,
      countdown,
      canFinish,
      phase,
      playing,
      manualEnded,
      awaitingScore,
      tracking,
      referenceProgress,
      referenceReady,
      referenceGap,
      referenceError,
      guideOnly,
      connecting,
      forcePending,
      canForce,
    }) => {
      if (state.view !== 'stage' || !state.practiceMode) return;
      const counter = $('#countdown');
      counter.hidden = !countdown;
      if (countdown) counter.textContent = countdown;
      $('#stage-note').textContent = message || '';
      const labels = {
        preparing: '기준 안무 준비 중',
        opening: '카메라 연결 중',
        recovering: '카메라 복구 중',
        countdown: '준비',
        playing: '연습 중',
        tracking_lost: '자세 확인 중',
        framing: '전신 확인',
        starting: '재생 준비 중',
        paused: '일시정지',
        ended: '재생 종료',
      };
      const recognition = { full: '전신 인식', body: '몸 인식', partial: '일부 관절 인식', face: '얼굴 인식', searching: '사람 찾는 중' };
      $('#stage-source').textContent = guideOnly ? '카메라 없이 연습' : ['framing', 'ready'].includes(phase)
        ? recognition[tracking] || '자세 확인 중'
        : labels[phase] || '자세 확인 중';
      $('#stage-source').classList.toggle('real', Boolean(fullBody));
      if ($('#finish-button')) $('#finish-button').disabled = !canFinish;
      const playButton = $('#avatar-play');
      if (playButton) {
        const retry = $('#avatar-retry');
        retry.hidden = !guideOnly;
        retry.disabled = Boolean(connecting);
        retry.textContent = connecting ? '카메라 연결 중…' : '카메라 다시 연결';
        const playerBox = $('.avatar-player-box');
        if (playerBox) {
          playerBox.dataset.guideOnly = guideOnly ? '1' : '0';
          playerBox.hidden = Boolean(guideOnly || state.hidePlayerAvatar);
        }
        const preview = $('[data-action="avatar-preview"]');
        preview.hidden = guideOnly;
        if (guideOnly) {
          $('#avatar-preview-box').hidden = true;
          preview.setAttribute('aria-pressed', 'false');
          preview.textContent = '카메라 원본 보기';
        }
        $('#finish-button').hidden = guideOnly;
        const force = $('#avatar-force');
        force.hidden = guideOnly;
        force.textContent = forcePending ? '강제 시작 취소' : '3초 후 강제 시작';
        force.disabled = !canForce;
        force.setAttribute('aria-pressed', String(forcePending));
        playButton.textContent = playing ? 'Ⅱ 일시정지' : manualEnded ? '↻ 다시 재생' : '▶ 기준 영상 재생';
        playButton.disabled = Boolean(awaitingScore);
        playButton.setAttribute('aria-pressed', String(Boolean(playing)));
        const statusEl = $('#reference-status');
        if (statusEl) {
          statusEl.textContent = referenceError && !referenceReady ? referenceError + ' 원본 영상으로 연습할 수 있어요.' : !referenceReady
            ? '기준 안무 분석 중' + (Number.isFinite(referenceProgress) ? ` · ${referenceProgress}%` : '')
            : referenceGap ? '이 구간은 인식된 기준 동작이 없어요.' : '기준 안무 준비 완료';
        }
        state.stageRunning = Boolean(playing);
      }
    },
    onStarted: () => {
      state.stageRunning = true;
    },
    onScoring: () => {
      state.avatarScoring = true;
      state.stageRunning = false;
      changeView('loading');
      const totalUnits = Math.max(1, Math.round((state.stageDuration || 30) * 10));
      const avatarSteps = [
        '1. 촬영 구간별 관절 샘플 정렬 및 CSV 생성',
        '2. 기준 안무와 같은 시각 관절 비교 중',
        '3. 구간별 유사도 타임라인 집계 중',
      ];
      $('#app').innerHTML = `
        <section class="loader-view">
          <div>
            <div class="loader-disc" aria-hidden="true"><span>✦</span></div>
            <h1>채점 중</h1>
            <p id="dance-avatar-score-msg" role="status">같은 음악 시각의 자세를 비교하고 있어요.</p>
            <div class="scoring-progress-box">
              <div class="scoring-progress-top">
                <span id="dance-avatar-score-stage">${esc(avatarSteps[0])}</span>
                <span id="dance-avatar-score-pct">0/${totalUnits} (0%) · 00:00</span>
              </div>
              <div class="scoring-progress-bar"><i id="dance-avatar-score-bar"></i></div>
              <button type="button" class="scoring-detail-toggle" id="dance-avatar-detail-btn" aria-expanded="false">
                자세히 보기 ▾
              </button>
              <div class="scoring-detail-panel" id="dance-avatar-detail-panel" hidden>
                <div id="dance-avatar-detail-summary">진행: 0/${totalUnits} · 경과 00:00</div>
                <ol class="scoring-detail-steps" id="dance-avatar-detail-steps">
                  ${avatarSteps.map((st, idx) => `<li data-step="${idx}">${esc(st)}</li>`).join('')}
                </ol>
              </div>
            </div>
          </div>
        </section>
      `;
      const detailBtn = $('#dance-avatar-detail-btn');
      const detailPanel = $('#dance-avatar-detail-panel');
      if (detailBtn && detailPanel) {
        detailBtn.onclick = () => {
          const nextOpen = detailPanel.hidden;
          detailPanel.hidden = !nextOpen;
          detailBtn.setAttribute('aria-expanded', String(nextOpen));
          detailBtn.textContent = nextOpen ? '자세히 닫기 ▴' : '자세히 보기 ▾';
        };
      }
      const startedAt = performance.now();
      const timer = setInterval(() => {
        if (!state.avatarScoring) {
          clearInterval(timer);
          return;
        }
        const elapsedSec = Math.max(0, Math.floor((performance.now() - startedAt) / 1000));
        const pct = Math.min(99, Math.round((1 - Math.exp(-elapsedSec / 18)) * 99));
        const cur = Math.min(totalUnits - 1, Math.round((pct / 100) * totalUnits));
        const stepIdx = elapsedSec < 3 ? 0 : elapsedSec < 8 ? 1 : 2;
        if ($('#dance-avatar-score-bar')) $('#dance-avatar-score-bar').style.width = `${pct}%`;
        if ($('#dance-avatar-score-pct')) $('#dance-avatar-score-pct').textContent = `${cur}/${totalUnits} (${pct}%) · ${formatTime(elapsedSec)}`;
        if ($('#dance-avatar-score-stage')) $('#dance-avatar-score-stage').textContent = avatarSteps[stepIdx];
        if ($('#dance-avatar-detail-summary')) {
          $('#dance-avatar-detail-summary').textContent = `진행 ${cur}/${totalUnits} · 경과 ${formatTime(elapsedSec)} · ${avatarSteps[stepIdx]}`;
        }
        document.querySelectorAll('#dance-avatar-detail-steps li').forEach((li, i) => {
          li.classList.toggle('is-done', i < stepIdx);
          li.classList.toggle('is-active', i === stepIdx);
        });
        if (elapsedSec >= 45 && $('#dance-avatar-score-msg')) {
          $('#dance-avatar-score-msg').textContent = '기준 영상이 길거나 CPU 분석 중이라 시간이 조금 더 걸리고 있어요.';
        }
      }, 200);
    },
    onResult: (result, { referencePoses, view }) => {
      try {
        state.csv[1] = parseTimelineCSV(result.csv);
        state.csv[2] = null;
        state.csvNames = { 1: '아바타 연습 실제 채점' };
        state.practiceResult = { start: result.comparison_start, end: result.comparison_end };
        state.resultDuration = result.comparison_end;
        state.avatarReplay = { referencePoses, players: { 1: result.user_poses }, view };
        state.avatarScoring = false;
        state.replayMode = 'dance';
        openDanceResults();
      } catch (error) {
        displayAvatarError(error);
      }
    },
    onError: displayAvatarError,
  });

  function displayAvatarError(error) {
    if (!state.practiceMode) return;
    state.avatarScoring = false;
    state.stageRunning = false;
    const message = error?.message || String(error);
    if (state.view === 'stage') {
      $('#countdown').hidden = true;
      $('#stage-source').textContent = '카메라 또는 연습 확인';
      $('#stage-note').textContent = message;
      if ($('#finish-button')) $('#finish-button').disabled = true;
      if ($('#avatar-play')) $('#avatar-play').disabled = true;
      if ($('#avatar-force')) $('#avatar-force').disabled = true;
      $('#avatar-retry').hidden = false;
    } else if (state.view === 'loading') {
      $('#app').innerHTML = `<section class="loader-view"><div><h1>연습 결과를 준비하지 못했어요</h1><p role="alert">${esc(message)}</p><button class="button secondary" data-action="home">← 댄스방으로</button><button class="button primary" data-action="start">다시 연습</button></div></section>`;
    }
  }

  function openAvatarStage(checkOnly = false) {
    stopStage();
    if (!checkOnly) {
      analysisRevision++;
      clearPracticeResult();
      state.csv = { 1: null, 2: null };
      state.csvNames = {};
      state.custom = true;
      state.players = 1;
      state.resultPlayer = 1;
      state.resultReady = false;
      state.sound = true;
    }
    const reference = checkOnly ? null : state.assets.reference;
    changeView('stage');
    state.practiceMode = checkOnly ? 'check' : 'avatar';
    state.stageTime = 0;
    state.stageDuration = reference?.duration || 0;
    const view = state.referenceView;
    $('#app').innerHTML = `
      <div class="page-top"><button class="back-link" data-action="home">← 댄스방으로</button><div class="stage-track"><div><h1>${checkOnly ? '카메라 점검' : esc(reference.name)}</h1><p>${checkOnly ? '전신 인식 확인' : '1인 아바타 연습'}</p></div><span class="status-pill" id="stage-source">카메라 연결 중</span></div><button class="icon-btn" data-action="fullscreen" aria-label="전체 화면">⛶</button></div>
      <section class="arena${checkOnly ? ' avatar-check-arena' : ''}" id="arena">
        ${reference ? `<canvas id="avatar-reference" aria-label="기준 안무 아바타" hidden></canvas>${mediaHTML(reference, 'stage-reference', 'reference-video')}<button class="button primary avatar-play-button" id="avatar-play" data-action="avatar-play" aria-pressed="false">▶ 기준 영상 재생</button>` : ''}
        <div class="stage-camera avatar-preview-box" id="avatar-preview-box" ${checkOnly ? '' : 'hidden'}><img id="avatar-camera-preview" alt="연습에 사용 중인 실제 웹캠 영상" hidden><canvas id="avatar-preview-overlay" aria-hidden="true"></canvas><span class="stage-camera-label">카메라 원본 · 인식 위치</span></div>
        <div class="stage-camera avatar-player-box"><canvas id="avatar-player" aria-label="실시간 내 아바타"></canvas><span class="stage-camera-label"><i></i>내 아바타</span></div>
        ${reference ? '<div class="arena-progress"><i id="stage-progress"></i></div>' : ''}
        <div class="countdown" id="countdown" hidden></div>
      </section>
      <div class="stage-controls avatar-controls">
        <div>${reference ? `<span class="stage-timer" id="stage-timer">00:00 / ${formatTime(state.stageDuration)}</span>${referenceViewButtons('avatar-reference-view', view)}<span id="reference-status">기준 안무 분석 중</span>` : ''}</div>
        <div><button class="button secondary small" data-action="avatar-retry" id="avatar-retry" hidden>카메라 다시 연결</button>${reference ? `<button class="button secondary small" data-action="avatar-force" id="avatar-force" aria-pressed="false">3초 후 강제 시작</button><button class="button secondary small" data-action="avatar-toggle-self" id="avatar-toggle-self" aria-pressed="${Boolean(state.hidePlayerAvatar)}">${state.hidePlayerAvatar ? '내 아바타 보기' : '내 아바타 숨기기'}</button><button class="button secondary small" data-action="avatar-preview" aria-pressed="false" aria-controls="avatar-preview-box">카메라 원본 보기</button><button class="button ghost small" data-action="sound" id="sound-toggle">♪ 사운드 켜짐</button><button class="button primary small" data-action="finish" id="finish-button" disabled>연습 종료</button>` : ''}</div>
      </div>
      <p class="stage-note" id="stage-note" role="status">${checkOnly ? '손과 발까지 화면에 들어오도록 서 주세요.' : '손발이 점선 안에 들어오면 3초 카운트다운이 자동으로 시작돼요.'}</p>`;
    const video = $('#stage-reference');
    if (video) {
      video.muted = !state.sound;
    }
    avatar.start({ reference, mirror: $('#chk-mirror').checked, view });
  }

  async function playSafe(video) {
    if (!video) return true;
    try {
      await video.play();
      return true;
    } catch {
      toast('재생을 시작하지 못했어요.');
      return false;
    }
  }

  async function startStagePlayback() {
    const generation = cameraGeneration;
    const ref = $('#stage-reference');
    if (ref) {
      ref.muted = !state.sound;
      if (!(await playSafe(ref))) return;
    }
    await playSafe($('#stage-player1'));
    if (state.view !== 'stage' || generation !== cameraGeneration) return;
    state.stageRunning = true;
    $('#stage-pause').disabled = false;
    $('#finish-button').disabled = false;
  }

  function toggleStage() {
    if (state.practiceMode || state.countdown > 0 || $('#stage-pause')?.disabled) return;
    state.stageRunning = !state.stageRunning;
    $('#stage-pause').textContent = state.stageRunning ? 'Ⅱ' : '▶';
    for (const v of document.querySelectorAll('#stage-reference,#stage-player1')) state.stageRunning ? playSafe(v) : v.pause();
  }

  function clearPracticeResult() {
    state.practiceResult = null;
    state.avatarReplay = null;
    state.resultAlignment = null;
  }

  function invalidateAnalysis() {
    analysisRevision++;
    clearPracticeResult();
    state.csv = { 1: null, 2: null };
    state.csvNames = {};
    state.resultReady = false;
  }

  function stopStage() {
    cameraGeneration++;
    state.stageRunning = false;
    state.countdown = 0;
    if (state.practiceMode) avatar.cancel();
    state.practiceMode = null;
    state.avatarScoring = false;
  }

  function finish() {
    if (state.practiceMode === 'avatar') return avatar.finish();
    if (state.countdown > 0) return;
    const t = state.stageTime;
    stopStage();
    state.resultDuration = Math.max(0.1, t);
    state.replayMode = 'dance';
    openDanceResults();
  }

  function metric(label, value, unit, desc, cls = '') {
    return `<div class="metric"><small>${label}</small><strong class="${cls}">${value}<em>${unit}</em></strong><p>${desc}</p></div>`;
  }

  function openDanceResults(preview = false) {
    stopStage();
    state.replayMode = 'dance';
    if (preview && !state.custom) {
      state.resultDuration = 30;
      state.demoDuration = 30;
    }
    state.resultReady = true;
    changeView('results');
    state.resultPlayer = Math.min(state.resultPlayer, state.players);
    renderDanceReplay('');
  }

  function renderDanceReplay(tabSwitchHTML = '') {
    if (state.view !== 'results') return;
    pauseReplay();
    const p = state.resultPlayer;
    const tl = timelineFor(p);
    if (!tl.length) {
      $('#app').innerHTML = `
        <div class="result-heading">
          <div><span class="eyebrow">REPLAY · DANCE</span><h1>아직 분석된 댄스 결과가 없어요.</h1><p>댄스방에서 아바타 연습이나 영상 비교를 먼저 진행해 주세요.</p></div>
          <div class="result-actions"><button class="button primary" data-action="home">댄스방으로 이동 ↗</button></div>
        </div>${tabSwitchHTML}`;
      return;
    }
    const gaps = state.custom ? unscoredRanges(tl) : [];
    const avatarReplay = state.avatarReplay?.players[p] ? state.avatarReplay : null;
    const referenceAsset = replayReferenceAsset();
    const summary = summarizeTimeline(tl);
    const weak = findWeakSegments(tl);
    const both = [1, 2].map((n) => summarizeTimeline(timelineFor(n)));
    const grade =
      summary.average == null
        ? '—'
        : summary.average >= 90
          ? 'S'
          : summary.average >= 80
            ? 'A'
            : summary.average >= 70
              ? 'B'
              : summary.average >= 60
                ? 'C'
                : 'D';
    const scoresKnown = both.every((x) => x.average != null);
    const winner = scoresKnown ? (Math.abs(both[0].average - both[1].average) < 0.05 ? 0 : both[0].average > both[1].average ? 1 : 2) : null;
    const celebration =
      state.players === 2 && winner !== null
        ? `<div class="confetti" aria-hidden="true">${Array.from({ length: 22 }, (_, i) => `<i style="left:${(i * 43) % 100}%;background:${['#d7fa45', '#6de5e7', '#ff79bf'][i % 3]};animation-delay:${(i % 7) * 0.12}s;transform:rotate(${i * 17}deg)"></i>`).join('')}</div>`
        : '';

    $('#app').innerHTML = `
      <div class="result-heading">
        <div><span class="eyebrow">${state.players === 2 ? 'TOGETHER, WE SHINE' : 'YOU MADE THE STAGE YOURS'}</span><h1>${state.players === 2 ? 'TWO PLAYERS. ONE STAGE.' : 'THAT WAS YOUR MOMENT.'}</h1><p>${esc(state.assets.reference?.name || getSong().title)} · ${state.players === 2 ? '듀오 배틀' : '솔로 플레이'} · <span class="status-pill ${state.custom ? 'real' : ''}">${modeLabel()}</span></p></div>
        <div class="result-actions"><button class="button secondary" data-action="settings">AI 채점 / 영상 설정</button><button class="button primary" data-action="start">한 번 더 플레이 ↗</button></div>
      </div>
      ${tabSwitchHTML}
      <div class="result-summary">
        ${
          state.players === 1
            ? `<section class="score-hero"><div class="grade-orbit"><span>${grade}</span></div><div class="score-copy"><span class="eyebrow">YOUR SYNC SCORE</span><strong ${state.practiceResult ? '' : `data-count="${summary.average ?? ''}"`}>${scoreText(summary.average)}<small>/ 100</small></strong><p>${summary.average == null ? (state.practiceResult ? '판정 보류 · 두 사람의 자세를 함께 인식한 시각이 없어요.' : 'AI 자동 채점을 실행하거나 CSV를 불러오면 점수가 표시돼요.') : summary.average >= 80 ? '좋은 흐름이에요. 다음엔 더 완벽하게!' : '잘 시작했어요. 아쉬운 순간만 다시 맞춰봐요.'}</p><div class="score-stars" aria-label="등급">${summary.average == null ? '✧ ✧ ✧ ✧ ✧' : '★ ★ ★ ' + (summary.average >= 80 ? '★' : '✧') + ' ' + (summary.average >= 90 ? '★' : '✧')}</div></div></section>`
            : `<section class="battle-board">${celebration}<div class="battle-top"><span>DUO BATTLE · RESULTS</span><h2>${winner === null ? 'YOUR NEXT HIGHLIGHT' : winner === 0 ? 'PERFECT MATCH!' : `PLAYER ${winner} TAKES THE STAGE!`}</h2><p>${winner === null ? '두 플레이어의 영상을 연결해 배틀을 완성하세요.' : '함께 만든 무대, 각자의 빛나는 순간.'}</p></div><div class="battle-players">${[1, 2].map((n, i) => `${i === 1 ? '<span class="battle-vs">VS</span>' : ''}<div class="battle-player ${n === 2 ? 'p2' : ''}">${winner === n ? '<span class="crown">♛</span>' : ''}<label>PLAYER ${n === 1 ? 'ONE' : 'TWO'}</label><strong data-count="${both[i].average ?? ''}">${scoreText(both[i].average)}</strong><p>${both[i].average == null ? '결과 대기 중' : winner === n ? '★ WINNER' : 'NICE MOVES'}</p></div>`).join('')}</div></section>`
        }
        <div class="metric-grid">
          ${metric('최고 일치도', scoreText(summary.peak), '점', '채점 가능한 샘플 중 최고', 'lime')}
          ${metric('판정 가능한 구간', tl.length ? (summary.coverage * 100).toFixed(0) : '—', '%', '전체 샘플 중 채점 비율')}
          ${metric('복습할 순간', weak.length, '구간', '60점 미만 구간을 묶었어요', 'pink')}
          ${state.practiceResult ? metric('비교 범위', `${formatTime(state.practiceResult.start, true)}–${formatTime(state.practiceResult.end, true)}`, '', '겹친 비교 구간') : metric('리플레이 길이', '3', '초', '한 동작 집중 연습')}
        </div>
      </div>
      ${state.players === 2 ? `<div class="result-tabs" role="group"><button class="${p === 1 ? 'active' : ''}" data-action="result-player" data-value="1">P1 · 나의 리플레이</button><button class="p2 ${p === 2 ? 'active' : ''}" data-action="result-player" data-value="2">P2 · 나의 리플레이</button></div>` : ''}
      <div class="result-workspace">
        <div>
          <section class="chart-card">
            <div class="card-heading"><div><h2>한눈에 보는 나의 리듬</h2><p>낮은 점수의 점을 눌러 그 순간으로 돌아가세요.</p></div><div class="chart-legend"><span>일치도</span><span class="bad">복습 구간</span>${gaps.length ? '<span class="unscored">판정 보류</span>' : ''}</div></div>
            ${tl.length ? chartSVG(tl, gaps) : `<div class="empty-data"><strong>아직 채점 결과가 없어요.</strong><p>저장된 두 영상은 시작점을 맞춰 채점할 수 있어요.</p><button class="button primary small" data-action="settings">⚡ AI 자동 채점 설정 열기 ↗</button></div>`}
            ${gaps.length ? `<details class="recognition-gaps"><summary>판정 보류 구간 ${gaps.length}개 보기</summary><p>두 자세를 함께 비교하기 어려웠던 시각이에요. 이 구간은 평균에서 제외해요.</p><ul>${gaps.map(g => `<li>${formatTime(g.start, true)} – ${formatTime(g.end, true)}</li>`).join('')}</ul></details>` : ''}
            <p class="chart-callout"><span>●</span> 60점 미만은 코랄색 · 점을 선택하면 3초 반복 재생</p>
          </section>
          <section class="practice-card">
            <div class="card-heading"><div><h2>이 동작, 내 것으로 만들기</h2><p id="replay-caption">복습할 순간을 선택해 보세요.</p></div>${avatarReplay ? referenceViewButtons('replay-reference-view', avatarReplay.view) : ''}<span class="loop-tag" id="loop-tag">↻ 3 SECOND LOOP</span></div>
            <div class="comparison-grid">
              <div class="replay-box"><canvas id="replay-reference-canvas"></canvas>${mediaHTML(referenceAsset, 'replay-reference')}<label>REFERENCE · 기준 안무</label>${referenceAsset ? '' : '<span class="demo-overlay">애니메이션 가이드</span>'}</div>
              <div class="replay-box"><canvas id="replay-player-canvas"></canvas>${mediaHTML(playerAsset(), 'replay-player')}<label class="player-label">PLAYER ${p} · 나의 동작</label>${playerAsset() || avatarReplay ? '' : '<span class="demo-overlay">예시 동작 · 실제 영상 미연결</span>'}</div>
            </div>
            <div class="replay-controls">
              <div><button class="icon-btn" data-action="replay-toggle" id="replay-toggle" aria-label="구간 재생">▶</button><button class="icon-btn" data-action="replay-restart" aria-label="구간 처음으로">↶</button><span class="replay-time" id="replay-time">00:00.0 / 00:03.0</span></div>
              <div>${referenceAsset ? `<button class="button ghost small" data-action="replay-sound" aria-pressed="${state.replay.sound !== false}">기준 음원 ${state.replay.sound !== false ? '켜짐' : '꺼짐'}</button>` : ''}<div class="speed-group"><button data-action="speed" data-value="0.5">0.5×</button><button data-action="speed" data-value="0.75">0.75×</button><button class="active" data-action="speed" data-value="1">1×</button></div><span class="loop-tag">↻ 반복</span></div>
            </div>
            <div class="loop-progress"><i id="loop-progress"></i></div>
            <p class="replay-hint" id="replay-hint">양쪽 동작을 같은 시간으로 맞춰 반복합니다.</p>
          </section>
        </div>
        <aside class="weak-panel">
          <div class="card-heading"><h2>한 번 더, 이 순간</h2><span class="weak-count">${weak.length}</span></div>
          <div class="weak-list">${weak.length ? weak.map((w, i) => `<button class="weak-item" data-action="weak" data-value="${w.peakTime}" data-start="${w.start}" data-end="${w.end}" data-index="${i}"><div class="weak-item-top"><span>${formatTime(w.start, true)} — ${formatTime(w.end, true)}</span><b>${w.minScore.toFixed(0)}점</b></div><p>일치도가 낮아진 순간</p><div class="weak-item-bottom"><span>↻ ${Math.min(3, w.end - w.start).toFixed(1)}초 반복 연습</span><span class="tiny-bars"><i></i><i></i><i></i><i></i><i></i></span></div></button>`).join('') : `<div class="empty-data"><strong>낮은 점수 구간이 없어요.</strong><p>그래프의 다른 순간도 눌러 다시 볼 수 있어요.</p></div>`}</div>
        </aside>
      </div>
    `;
    if (referenceAsset) {
      $('#replay-reference').muted = state.replay.sound === false;
      setReplayReferenceView(avatarReplay?.view || 'video');
    }
    state.replay.rate = 1;
    const range = availableReplayRange();
    const first = weak.findIndex((w) => w.start >= range.start - 1e-5 && w.end <= range.end + 1e-5);
    selectLoop(first >= 0 ? weak[first].peakTime : range.start, false, first, first >= 0 ? weak[first] : null);
    animateScores();
  }

  function unscoredRanges(timeline) {
    const ranges = [];
    let open = null;
    for (let i = 0; i < timeline.length; i += 1) {
      if (timeline[i].scored) {
        open = null;
        continue;
      }
      const now = timeline[i].time;
      const left = timeline[i - 1]?.time ?? now;
      const right = timeline[i + 1]?.time ?? now;
      if (!open) {
        open = { start: (left + now) / 2, end: now };
        ranges.push(open);
      }
      open.end = (now + right) / 2;
    }
    return ranges;
  }

  function chartSVG(tl, gaps) {
    const width = 760,
      height = 180,
      left = 31,
      right = 12,
      top = 9,
      bottom = 25,
      duration = tl.at(-1).time || 1;
    const x = (t) => left + ((width - left - right) * t) / duration;
    const y = (s) => top + (height - top - bottom) * (1 - s / 100);
    let path = '',
      pen = false;
    for (const row of tl) {
      if (!row.scored || row.score == null) {
        pen = false;
        continue;
      }
      path += `${pen ? 'L' : 'M'}${x(row.time).toFixed(1)},${y(row.score).toFixed(1)} `;
      pen = true;
    }
    const candidate = tl.filter((r) => r.scored && r.score != null),
      stride = Math.max(1, Math.ceil(candidate.length / 110));
    let points = candidate.filter((_, i) => i % stride === 0);
    for (const w of findWeakSegments(tl)) {
      const row = candidate.find((r) => r.time === w.peakTime);
      if (row && !points.includes(row)) points.push(row);
    }
    return `<svg class="score-chart" viewBox="0 0 ${width} ${height}" role="group">${gaps.map((g) => `<rect x="${x(g.start)}" y="${top}" width="${Math.max(1, x(g.end) - x(g.start))}" height="${height - top - bottom}" fill="#a4a8b932"/>`).join('')}${[0, 30, 60, 100].map((s) => `<line x1="${left}" y1="${y(s)}" x2="${width - right}" y2="${y(s)}" stroke="${s === 60 ? '#ff927d40' : '#33353f'}" stroke-dasharray="3 4"/><text x="0" y="${y(s) + 3}" fill="#747887" font-size="9">${s}</text>`).join('')}<path d="${path}" fill="none" stroke="${state.resultPlayer === 2 ? '#ff79bf' : '#d7fa45'}" stroke-width="2"/><g>${points.map((r) => `<g class="point" role="button" tabindex="0" data-action="chart-point" data-value="${r.time}"><circle cx="${x(r.time)}" cy="${y(r.score)}" r="8" fill="transparent"/><circle cx="${x(r.time)}" cy="${y(r.score)}" r="${r.score < 60 ? 3.6 : 2}" fill="${r.score < 60 ? '#ff927d' : '#d7fa45'}"/></g>`).join('')}</g></svg>`;
  }

  function replayReferenceAsset() {
    const a = state.assets.reference;
    return a && { ...a, offset: -(state.resultAlignment?.reference ?? 0) };
  }

  function playerAsset() {
    if (state.practiceResult) return null;
    const k = `player${state.resultPlayer}`;
    const a = state.assets[k];
    return a && { ...a, offset: -(state.resultAlignment?.[k] ?? 0) };
  }

  function setReplayReferenceView(view) {
    if (state.avatarReplay?.players[state.resultPlayer]) {
      state.avatarReplay.view = view;
      drawRecordedPair(true);
    }
    updateReferenceButtons('replay-reference-view', view);
  }

  // Both original clips keep the same timeline even behind a canvas. A switch or
  // a gap in just one track only changes what is drawn, never seeks the master.
  function drawRecordedPair(replay) {
    const tracks = state.avatarReplay;
    const playerNumber = replay ? state.resultPlayer : 1;
    if (!tracks?.players[playerNumber]) return;
    const view = replay ? tracks.view : state.referenceView;
    const time = replay ? state.replay.time : state.stageTime;
    const webcam = replay && Boolean(state.practiceResult);
    const gaps = [];

    function paint(role, video, canvas, poses, mode, mirror) {
      const animated = paintRecordedPose(canvas, video, poses, time, mode, role, mirror);
      if (mode !== 'video' && !animated) {
        gaps.push((role === 'reference' ? '기준' : '플레이어') + ' 관절 기록 없음');
      }
    }
    paint('reference', $(replay ? '#replay-reference' : '#stage-reference'),
      $(replay ? '#replay-reference-canvas' : '#stage-canvas'), tracks.referencePoses, view, false);
    paint('player', $(replay ? '#replay-player' : '#stage-player1'),
      $(replay ? '#replay-player-canvas' : '#camera-demo'), tracks.players[playerNumber], webcam ? 'avatar' : view, webcam);
    const hint = $(replay ? '#replay-hint' : '#uploaded-stage-status');
    const message = gaps.join(' / ') || (replay ? '양쪽 동작을 같은 시간으로 맞춰 반복합니다.' : '');
    if (hint && hint.textContent !== message) hint.textContent = message;
  }

  function updateReferenceButtons(action, view) {
    document.querySelectorAll(`[data-action="${action}"]`).forEach((b) => b.setAttribute('aria-pressed', String(b.dataset.value === view)));
  }

  function availableReplayRange() {
    let start = state.practiceResult?.start ?? 0;
    let end =
      state.practiceResult?.end ??
      (timelineFor(state.resultPlayer).at(-1)?.time || datasetDuration() || state.resultDuration || 30);
    const duration = state.resultAlignment?.[`player${state.resultPlayer}_duration`];
    if (duration > 0) end = Math.min(end, duration);
    for (const asset of [replayReferenceAsset(), playerAsset()]) {
      if (!asset) continue;
      const off = asset.offset || 0;
      start = Math.max(start, off);
      end = Math.min(end, off + asset.duration);
    }
    return { start, end };
  }

  function selectLoop(time, autoplay = true, index = -1, listedBounds = null) {
    const range = availableReplayRange();
    if (range.end <= range.start) {
      toast('함께 재생할 영상 구간이 없습니다.');
      return;
    }
    let bounds;
    if (listedBounds) {
      bounds = { start: clamp(listedBounds.start, range.start, range.end), end: clamp(listedBounds.end, range.start, range.end) };
    } else {
      const rel = getLoopBounds(clamp(time, range.start, range.end) - range.start, range.end - range.start);
      bounds = { start: range.start + rel.start, end: range.start + rel.end };
    }
    pauseReplay();
    state.replay = { ...state.replay, ...bounds, time: bounds.start, loops: 0, selected: index, playing: false, pending: false };
    document.querySelectorAll('.weak-item').forEach((b) => b.classList.toggle('active', Number(b.dataset.index) === index));
    $('#replay-caption').textContent = `${formatTime(bounds.start, true)} — ${formatTime(bounds.end, true)} · 이 순간에 집중해 보세요.`;
    $('#loop-tag').textContent = `↻ ${(bounds.end - bounds.start).toFixed(1)} SECOND LOOP`;
    updateReplayUI();
    if (autoplay) startReplay();
    else seekReplay(bounds.start).catch(() => {});
  }

  function replayVideos() {
    return [...document.querySelectorAll('#replay-reference,#replay-player')];
  }

  function mediaOffset(video) {
    return Number(video.dataset.offset) || 0;
  }

  function pauseReplay() {
    replayGeneration++;
    state.replay.playing = false;
    state.replay.pending = false;
    replayVideos().forEach((v) => v.pause());
  }

  registerViewCleanup(() => {
    clearTimeout(transitionTimer);
    pauseReplay();
  });

  function seekReplay(time) {
    const gen = replayGeneration;
    return Promise.all(
      replayVideos().map(
        (video) =>
          new Promise((resolve, reject) => {
            let timer;
            const cleanup = () => {
              clearTimeout(timer);
              video.removeEventListener('loadedmetadata', seek);
              video.removeEventListener('seeked', done);
              video.removeEventListener('error', fail);
            };
            const done = () => {
              cleanup();
              resolve();
            };
            const fail = () => {
              cleanup();
              reject(new Error('영상 구간을 읽지 못했어요.'));
            };
            function seek() {
              if (gen !== replayGeneration || state.view !== 'results') {
                done();
                return;
              }
              const target = Math.max(0, time - mediaOffset(video));
              video.playbackRate = state.replay.rate;
              if (Math.abs(video.currentTime - target) < 0.005 && !video.seeking) {
                done();
                return;
              }
              video.addEventListener('seeked', done, { once: true });
              try {
                video.currentTime = target;
              } catch {
                fail();
              }
            }
            video.addEventListener('error', fail, { once: true });
            timer = setTimeout(fail, 5000);
            if (video.readyState >= 1) seek();
            else video.addEventListener('loadedmetadata', seek, { once: true });
          })
      )
    );
  }

  async function startReplay() {
    pauseReplay();
    const gen = replayGeneration;
    state.replay.pending = true;
    updateReplayUI();
    try {
      await seekReplay(state.replay.time);
      if (state.view !== 'results' || gen !== replayGeneration) return;
      const videos = replayVideos();
      const ok = await Promise.all(videos.map(playSafe));
      if (state.view !== 'results' || gen !== replayGeneration) {
        if (!state.replay.pending && !state.replay.playing) videos.forEach((v) => v.pause());
        return;
      }
      state.replay.pending = false;
      state.replay.playing = ok.every(Boolean);
      if (!state.replay.playing) videos.forEach((v) => v.pause());
      updateReplayUI();
    } catch (err) {
      if (gen === replayGeneration && state.view === 'results') {
        pauseReplay();
        updateReplayUI();
        toast(err.message);
      }
    }
  }

  function toggleReplay() {
    if (state.replay.playing || state.replay.pending) {
      pauseReplay();
      updateReplayUI();
    } else startReplay();
  }

  function restartReplay() {
    const resume = state.replay.playing || state.replay.pending;
    pauseReplay();
    state.replay.time = state.replay.start;
    updateReplayUI();
    if (resume) startReplay();
    else seekReplay(state.replay.start).catch((e) => toast(e.message));
  }

  function updateReplayUI() {
    if (state.view !== 'results') return;
    $('#replay-toggle').textContent = state.replay.pending ? '…' : state.replay.playing ? 'Ⅱ' : '▶';
    $('#replay-time').textContent = `${formatTime(state.replay.time, true)} / ${formatTime(state.replay.end, true)}`;
    $('#loop-progress').style.width = `${Math.max(0, Math.min(100, ((state.replay.time - state.replay.start) / (state.replay.end - state.replay.start || 1)) * 100))}%`;
  }

  function animateScores() {
    if (reduced) return;
    const nodes = [...document.querySelectorAll('[data-count]')].filter((n) => n.dataset.count !== '');
    const start = performance.now();
    function frame(now) {
      if (state.view !== 'results') return;
      const p = Math.min(1, (now - start) / 750);
      for (const node of nodes) {
        if (node.isConnected) node.firstChild.textContent = (Number(node.dataset.count) * (1 - Math.pow(1 - p, 3))).toFixed(1);
      }
      if (p < 1) requestAnimationFrame(frame);
    }
    requestAnimationFrame(frame);
  }

  function openSettings() {
    pauseReplay();
    if (state.view === 'stage') home();
    settingsApplyResults = false;
    syncFileLabels();
    syncInputSourceUI();
    $('#setup-dialog').showModal();
  }

  function syncFileLabels() {
    for (const name of ['reference', 'player1', 'player2']) {
      $(`#${name}-name`).textContent =
        state.assets[name]?.name ||
        { reference: 'MP4 · WebM · MOV', player1: '촬영한 영상을 선택하세요', player2: '2인 결과 비교용 · 선택 사항' }[name];
    }
    const canAlign = Boolean(state.assets.reference && state.assets.player1);
    $('#btn-align').disabled = !canAlign;
    const off = state.uploadAlignment;
    const selectedPart = (key) => `${off[key].toFixed(2)}초${off[key + '_duration'] ? '부터 ' + off[key + '_duration'].toFixed(2) + '초간' : ''}`;
    $('#alignment-status').textContent = !canAlign ? '기준 영상과 플레이어 1 영상을 선택하면 시작점을 맞출 수 있어요.'
      : off.enabled === false ? '시작점 보정 끔 · 각 영상의 처음부터 채점해요.'
      : `선택한 시작점 · 기준 ${selectedPart('reference')} / P1 ${selectedPart('player1')}${state.assets.player2 ? ' / P2 ' + selectedPart('player2') : ''}`;
    $('#csv-status').textContent =
      [1, 2]
        .filter((p) => state.csv[p])
        .map((p) => `P${p}: ${state.csvNames[p]} (${state.csv[p].length}개 샘플)`)
        .join(' / ') || '아직 불러온 결과가 없습니다.';
  }

  async function loadVideo(source, key, songButton = null) {
    if (!source) return;
    const gen = fileGeneration;
    const ver = (fileVersions[key] || 0) + 1;
    fileVersions[key] = ver;
    const libraryName = source.libraryName;
    const url = libraryName ? `/api/dance/library/${encodeURIComponent(libraryName)}/video` : URL.createObjectURL(source);
    const isCurrent = () => gen === fileGeneration && ver === fileVersions[key] &&
      (!songButton || (songButton === pendingSongButton && songButton.isConnected && !$('#setup-dialog').open && !$('#help-dialog').open));
    const video = document.createElement('video');
    video.preload = 'metadata';
    try {
      await new Promise((resolve, reject) => {
        const t = setTimeout(() => reject(new Error('영상 정보를 읽는 데 시간이 오래 걸려요.')), 12000);
        video.onloadedmetadata = () => {
          clearTimeout(t);
          resolve();
        };
        video.onerror = () => {
          clearTimeout(t);
          reject(new Error(libraryName ? '서버 영상을 열 수 없어요. 저장된 파일과 영상 형식을 확인해 주세요.' : '브라우저에서 읽을 수 없는 영상입니다.'));
        };
        video.src = url;
      });
      if (!isCurrent()) {
        if (!libraryName) URL.revokeObjectURL(url);
        return;
      }
      if (!Number.isFinite(video.duration) || video.duration <= 0) throw new Error('영상 길이를 확인할 수 없어요.');
      if (state.assets[key]?.file) URL.revokeObjectURL(state.assets[key].url);
      invalidateAnalysis();
      const asset = { url, name: source.name, duration: video.duration };
      if (libraryName) {
        asset.libraryName = libraryName;
        $('#file-reference').value = '';
      } else asset.file = source;
      state.assets[key] = asset;
      state.uploadAlignment[key] = 0;
      for (const player of ['player1','player2']) {
        if (key !== 'reference' && key !== player) continue;
        state.uploadAlignment[player + '_duration'] = null;
        state.uploadAlignment[player + '_mirror'] = null;
        state.uploadAlignment[player + '_length_mode'] = 'all';
      }
      state.custom = true;
      syncFileLabels();
      if (!songButton) {
        toast(`${asset.name} 연결 완료`);
        if (!$('#setup-dialog').open) refreshAfterFiles();
      }
      return asset;
    } catch (err) {
      if (!libraryName) URL.revokeObjectURL(url);
      if (isCurrent()) toast(err.message);
    } finally {
      video.onloadedmetadata = null;
      video.onerror = null;
      video.removeAttribute('src');
      video.load();
    }
  }

  async function loadCSV(file, p) {
    if (!file) return;
    const gen = fileGeneration;
    const key = `csv${p}`;
    const ver = (fileVersions[key] || 0) + 1;
    fileVersions[key] = ver;
    try {
      const rows = parseTimelineCSV(await file.text());
      if (gen !== fileGeneration || ver !== fileVersions[key]) return;
      analysisRevision++;
      clearPracticeResult();
      state.csv[p] = rows;
      state.csvNames[p] = file.name;
      state.custom = true;
      state.resultReady = true;
      if (p === 2) state.players = 2;
      syncFileLabels();
      toast(`P${p} 결과 ${rows.length}개 불러옴`);
      if (!$('#setup-dialog').open) refreshAfterFiles();
    } catch (err) {
      if (gen === fileGeneration) toast(err.message);
    }
  }

  function applyAlignment(offsets) {
    const next = { ...defaultAlignment, ...offsets };
    const changed = Object.keys(defaultAlignment).some((key) => state.uploadAlignment[key] !== next[key]);
    if (changed && !state.practiceResult) invalidateAnalysis();
    state.uploadAlignment = next;
    syncFileLabels();
  }

  const alignmentDialog = createVideoAlignment({
    onApply: applyAlignment,
    onAnalyze: (offsets) => {
      applyAlignment(offsets);
      runServerAnalysis();
    },
  });

  async function runServerAnalysis() {
    const assets = { ...state.assets };
    const refFile = trackSource(assets.reference);
    const p1File = assets.player1?.file;
    const p2File = assets.player2?.file;
    if (!refFile || !p1File) {
      toast('기준 안무와 플레이어 1 영상을 선택하세요.');
      return;
    }
    const btn = $('#btn-analyze');
    if (btn.disabled) return;
    const offsets = { ...state.uploadAlignment };
    const mirror = Boolean($('#chk-mirror')?.checked);
    const revision = analysisRevision;
    btn.disabled = true;
    btn.textContent = '채점 중...';

    const csvStatus = $('#csv-status');
    if (csvStatus) {
      csvStatus.innerHTML = `
        <div>채점 중 · 관절 추출 및 동작 비교 중입니다.</div>
        <div class="scoring-progress-box" style="margin:8px 0 0; width:100%;">
          <div class="scoring-progress-top">
            <span>채점 진행 중</span>
            <span id="dance-upload-score-pct">0% · 00:00</span>
          </div>
          <div class="scoring-progress-bar"><i id="dance-upload-score-bar"></i></div>
        </div>
      `;
    }

    const startedAt = performance.now();
    const timer = setInterval(() => {
      const elapsedSec = Math.max(0, Math.floor((performance.now() - startedAt) / 1000));
      const pct = Math.min(95, Math.round((1 - Math.exp(-elapsedSec / 12)) * 95));
      if ($('#dance-upload-score-bar')) $('#dance-upload-score-bar').style.width = `${pct}%`;
      if ($('#dance-upload-score-pct')) $('#dance-upload-score-pct').textContent = `${pct}% · ${formatTime(elapsedSec)}`;
    }, 200);

    try {
      const formData = new FormData();
      for (const k of ['reference', 'player1', 'player2']) if (assets[k]) formData.append(`${k}_start`, String(offsets[k]));
      for (const k of ['player1', 'player2']) {
        const duration = offsets[`${k}_duration`];
        if (assets[k] && Number.isFinite(duration) && duration > 0) formData.append(`${k}_duration`, String(duration));
        const pairMirror = offsets[`${k}_mirror`];
        if (assets[k] && typeof pairMirror === 'boolean') formData.append(`${k}_mirror`, String(pairMirror));
      }
      formData.append('mirror', String(mirror));
      formData.append('animation', 'true');
      const res = await postWithTracks('/api/analyze', { reference: refFile, player1: p1File, player2: p2File }, formData);
      const data = await res.json();
      if (!res.ok) throw new Error(data.error || '서버 분석 실패');
      if (revision !== analysisRevision || mirror !== Boolean($('#chk-mirror')?.checked) || Object.keys(assets).some((key) => state.assets[key] !== assets[key]) ||
        Object.keys(defaultAlignment).some((key) => state.uploadAlignment[key] !== offsets[key])) {
        toast('영상이나 시작점이 바뀌었어요. 현재 설정으로 다시 채점해 주세요.');
        return;
      }
      if ($('#dance-upload-score-bar')) $('#dance-upload-score-bar').style.width = '100%';
      clearPracticeResult();
      let poseError = false;
      if (data.animation_tracks) {
        try {
          state.avatarReplay = {
            referencePoses: decodeUploadedPoses(data.animation_tracks.reference),
            players: { 1: decodeUploadedPoses(data.animation_tracks.p1), 2: data.animation_tracks.p2 && decodeUploadedPoses(data.animation_tracks.p2) },
            view: state.referenceView,
          };
        } catch {
          poseError = true;
        }
      }
      state.resultAlignment = offsets;
      state.csv[1] = parseTimelineCSV(data.p1_csv);
      state.csv[2] = data.p2_csv ? parseTimelineCSV(data.p2_csv) : null;
      state.csvNames = { 1: 'AI_자동분석_P1.csv', ...(state.csv[2] ? { 2: 'AI_자동분석_P2.csv' } : {}) };
      state.players = state.csv[2] ? 2 : 1;
      state.resultPlayer = 1;
      state.custom = true;
      state.resultReady = true;
      state.replayMode = 'dance';
      syncFileLabels();
      $('#setup-dialog').close();
      openDanceResults();
      if (poseError) toast('점수를 계산했어요. 관절 기록을 읽을 수 없어 원본 영상으로 복습합니다.');
    } catch (err) {
      toast(err.message);
      if ($('#csv-status')) $('#csv-status').textContent = `오류: ${err.message}`;
    } finally {
      clearInterval(timer);
      if (btn) {
        btn.disabled = false;
        btn.textContent = '현재 설정으로 바로 채점';
      }
    }
  }

  function clearFiles() {
    fileGeneration++;
    analysisRevision++;
    alignmentDialog.close();
    pauseReplay();
    stopStage();
    clearPracticeResult();
    for (const a of Object.values(state.assets)) if (a?.file) URL.revokeObjectURL(a.url);
    state.assets = { reference: null, player1: null, player2: null };
    state.song = '';
    state.uploadAlignment = { ...defaultAlignment };
    state.csv = { 1: null, 2: null };
    state.csvNames = {};
    state.custom = false;
    state.resultDuration = 30;
    state.demoDuration = 30;
    state.resultReady = false;
    demoCache.clear();
    document.querySelectorAll('#setup-dialog input[type=file]').forEach((i) => (i.value = ''));
    syncFileLabels();
    toast('초기화 완료');
  }

  function refreshAfterFiles() {
    if (settingsApplyResults && (state.csv[1] || state.csv[2])) openDanceResults();
    else if (state.view === 'home') home();
    else if (state.view === 'results' && state.replayMode === 'dance') renderDanceReplay();
    settingsApplyResults = false;
  }

  function setSound() {
    state.sound = !state.sound;
    if (state.sound && !state.audio) {
      try {
        state.audio = new (window.AudioContext || window.webkitAudioContext)();
      } catch {
        state.sound = false;
      }
    }
    state.audio?.resume();
    const ref = $('#stage-reference');
    if (ref) ref.muted = !state.sound;
    if ($('#sound-toggle')) $('#sound-toggle').textContent = state.sound ? '♪ 사운드 켜짐' : '♪ 사운드 끄기';
  }

  function playBeat() {
    if (!state.sound || state.assets.reference || !state.audio) return;
    const beat = Math.floor((state.stageTime * getSong().bpm) / 60);
    if (beat === state.audioBeat) return;
    state.audioBeat = beat;
    const osc = state.audio.createOscillator();
    const gain = state.audio.createGain();
    const now = state.audio.currentTime;
    osc.type = beat % 4 === 0 ? 'sine' : 'triangle';
    osc.frequency.setValueAtTime(beat % 4 === 0 ? 110 : [220, 277.18, 329.63, 277.18][beat % 4], now);
    osc.frequency.exponentialRampToValueAtTime(beat % 4 === 0 ? 45 : 220, now + 0.12);
    gain.gain.setValueAtTime(0.06, now);
    gain.gain.exponentialRampToValueAtTime(0.001, now + 0.13);
    osc.connect(gain).connect(state.audio.destination);
    osc.start(now);
    osc.stop(now + 0.15);
  }

  let songPickVersion = 0;

  function syncDanceSessionUI() {
    const reference = state.assets.reference;
    const serverSong = catalogItems.get(reference?.libraryName || state.song);
    const isCam = state.inputSource === 'camera';

    document.querySelectorAll('.dance-song-row').forEach((row) => {
      row.setAttribute('aria-current', String(Boolean(reference?.libraryName && row.dataset.value === reference.libraryName)));
    });

    if ($('#d-side-cover')) $('#d-side-cover').textContent = reference ? '↗' : '♪';
    if ($('#d-side-title')) {
      $('#d-side-title').textContent = serverSong ? serverSong.title : reference ? reference.name : '안무를 선택하세요';
    }
    if ($('#d-side-meta')) {
      $('#d-side-meta').textContent = serverSong
        ? (serverSong.artist || '기준 안무')
        : reference
          ? '직접 선택한 안무 영상'
          : '아래 목록에서 안무를 눌러주세요';
    }
    if ($('#d-side-details')) {
      const durText = reference ? formatTime(reference.duration) : Number.isFinite(serverSong?.duration) ? formatTime(serverSong.duration) : '--:--';
      const fpsHtml = serverSong?.fps ? `<span>${Math.round(serverSong.fps)} FPS</span>` : '';
      const statusText = serverSong ? (serverSong.has_csv ? '관절 추출 완료' : '첫 실행 시 추출') : reference ? 'MY TRACK' : '선택 전';
      $('#d-side-details').innerHTML = `<span>${durText}</span>${fpsHtml}<span class="difficulty">${statusText}</span>`;
    }
    const enterBtn = $('#d-enter-stage');
    if (enterBtn) {
      enterBtn.disabled = isCam ? !reference : (!reference && !state.assets.player1 && !state.csv[1]);
    }
  }

  async function chooseSong(name, button) {
    const song = catalogItems.get(name);
    if (!song) return;
    const token = ++songPickVersion;
    if (pendingSongButton && pendingSongButton !== button) {
      pendingSongButton.disabled = false;
      pendingSongButton.removeAttribute('aria-busy');
    }
    button.disabled = true;
    button.setAttribute('aria-busy', 'true');
    pendingSongButton = button;
    const asset = await loadVideo({ libraryName: name, name: song.title }, 'reference', button);
    if (token !== songPickVersion) {
      if (button.isConnected) {
        button.disabled = false;
        button.removeAttribute('aria-busy');
      }
      return;
    }
    pendingSongButton = null;
    button.disabled = false;
    button.removeAttribute('aria-busy');
    if (!asset || !button.isConnected) return;
    state.song = name;
    syncInputSourceUI();
    syncDanceSessionUI();
  }

  function handleDanceAction(action, value, button, tabSwitchHTML = '') {
    if (pendingSongButton) {
      pendingSongButton.disabled = false;
      pendingSongButton.removeAttribute('aria-busy');
      pendingSongButton = null;
    }
    switch (action) {
      case 'home':
        home();
        return true;
      case 'help':
        $('#help-dialog').showModal();
        return true;
      case 'close-help':
        $('#help-dialog').close();
        return true;
      case 'settings':
        if (state.practiceMode && state.view === 'stage') home();
        openSettings();
        return true;
      case 'close-dialog':
        $('#setup-dialog').close();
        return true;
      case 'apply-files':
        settingsApplyResults = true;
        $('#setup-dialog').close();
        return true;
      case 'clear-files':
        clearFiles();
        return true;
      case 'run-analysis':
        runServerAnalysis();
        return true;
      case 'dance-prepare':
        runDancePrepare();
        return true;
      case 'align-videos':
        alignmentDialog.open(state.assets, state.uploadAlignment, { mirror: Boolean($('#chk-mirror')?.checked) });
        return true;
      case 'input-source':
        state.inputSource = value;
        syncInputSourceUI();
        if (state.view === 'home') home();
        return true;
      case 'song':
        chooseSong(value, button);
        return true;
      case 'mode':
        state.players = Number(value);
        home();
        return true;
      case 'refresh-dance-library':
        catalogLoaded = false;
        loadSongList($('#dance-song-list'), true);
        return true;
      case 'start':
        stage();
        return true;
      case 'preview':
        openDanceResults(true);
        return true;
      case 'stage-pause':
        toggleStage();
        return true;
      case 'finish':
        finish();
        return true;
      case 'pose-settings':
        openPoseSettingsModal();
        return true;
      case 'avatar-check':
        openAvatarStage(true);
        return true;
      case 'avatar-play':
        avatar.togglePlayback();
        return true;
      case 'avatar-force':
        avatar.toggleForceStart();
        return true;
      case 'avatar-preview': {
        const box = $('#avatar-preview-box');
        const enabled = box.hidden;
        box.hidden = !enabled;
        button.setAttribute('aria-pressed', String(enabled));
        button.textContent = enabled ? '카메라 원본 닫기' : '카메라 원본 보기';
        avatar.showPreview(enabled);
        return true;
      }
      case 'avatar-retry':
        if (!avatar.retryCamera()) openAvatarStage(state.practiceMode === 'check');
        return true;
      case 'avatar-toggle-self': {
        state.hidePlayerAvatar = !state.hidePlayerAvatar;
        const box = $('.avatar-player-box');
        if (box) box.hidden = Boolean(state.hidePlayerAvatar || box.dataset.guideOnly === '1');
        button.setAttribute('aria-pressed', String(state.hidePlayerAvatar));
        button.textContent = state.hidePlayerAvatar ? '내 아바타 보기' : '내 아바타 숨기기';
        return true;
      }
      case 'avatar-reference-view':
        state.referenceView = value;
        updateReferenceButtons('avatar-reference-view', value);
        avatar.setView(value);
        return true;
      case 'replay-reference-view':
        setReplayReferenceView(value);
        return true;
      case 'upload-stage-view':
        state.referenceView = value;
        drawRecordedPair(false);
        updateReferenceButtons(action, value);
        return true;
      case 'camera':
        state.inputSource = 'camera';
        syncInputSourceUI();
        stage();
        return true;
      case 'sound':
        setSound();
        return true;
      case 'fullscreen':
        if (document.fullscreenElement) document.exitFullscreen?.();
        else $('#arena')?.requestFullscreen?.().catch(() => {});
        return true;
      case 'result-player':
        state.resultPlayer = Number(value);
        renderDanceReplay(tabSwitchHTML);
        return true;
      case 'weak':
        selectLoop(Number(value), true, Number(button.dataset.index), {
          start: Number(button.dataset.start),
          end: Number(button.dataset.end),
        });
        return true;
      case 'chart-point':
        selectLoop(Number(value), true);
        return true;
      case 'replay-toggle':
        toggleReplay();
        return true;
      case 'replay-restart':
        restartReplay();
        return true;
      case 'replay-sound':
        state.replay.sound = state.replay.sound === false;
        $('#replay-reference').muted = !state.replay.sound;
        button.setAttribute('aria-pressed', String(state.replay.sound));
        button.textContent = state.replay.sound ? '기준 음원 켜짐' : '기준 음원 꺼짐';
        return true;
      case 'speed':
        state.replay.rate = Number(value);
        replayVideos().forEach((v) => (v.playbackRate = state.replay.rate));
        document.querySelectorAll('[data-action=speed]').forEach((b) => b.classList.toggle('active', b === button));
        return true;
      default:
        return false;
    }
  }

  function tickDanceFrame(now, dt, paintFrame) {
    if (state.view === 'stage' && state.stageRunning && (!state.practiceMode || now - lastAvatarHud >= 100)) {
      if (state.practiceMode) lastAvatarHud = now;
      const ref = $('#stage-reference');
      if (ref) state.stageTime = Math.max(0, ref.currentTime + mediaOffset(ref));
      else state.stageTime += dt;
      const filePlayer = $('#stage-player1');
      if (state.avatarReplay && filePlayer && ref && !ref.seeking && !filePlayer.seeking) {
        const target = state.stageTime - mediaOffset(filePlayer);
        if (filePlayer.readyState >= 2 && Math.abs(filePlayer.currentTime - target) > 0.12) filePlayer.currentTime = Math.max(0, target);
      }
      $('#stage-timer').textContent = `${formatTime(state.stageTime)} / ${formatTime(state.stageDuration)}`;
      $('#stage-progress').style.width = `${Math.min(100, (state.stageTime / state.stageDuration) * 100)}%`;
      for (const p of [1, 2]) {
        const n = $(`#hud-p${p}`);
        if (n) n.textContent = scoreText(scoreAt(timelineFor(p), state.stageTime));
      }
      const score = scoreAt(timelineFor(1), state.stageTime);
      const judge = $('#stage-judge');
      if (judge) {
        judge.innerHTML = state.custom
          ? `FIND YOUR FLOW<small>${state.csv[1] ? 'AI RECORD' : 'MOVE WITH THE MUSIC'}</small>`
          : `${score >= 90 ? 'PERFECT!' : score >= 80 ? 'GREAT!' : score >= 60 ? 'KEEP IT UP!' : 'FEEL THE BEAT'}<small>${Math.floor(state.stageTime * 2)} MOVES · DEMO</small>`;
      }
      playBeat();
      if (!state.practiceMode && (ref?.ended || state.stageTime >= state.stageDuration - 0.03)) finish();
    }

    if (state.view === 'results' && state.replayMode === 'dance' && state.replay.playing) {
      const r = state.replay;
      const media = replayVideos();
      const master = media[0];
      if (master) {
        if (!master.seeking) r.time = master.currentTime + mediaOffset(master);
        for (const v of media.slice(1)) {
          const target = r.time - mediaOffset(v);
          if (v.readyState >= 2 && !v.seeking && !master.seeking && Math.abs(v.currentTime - target) > 0.12) {
            v.currentTime = Math.max(0, target);
          }
        }
      } else {
        r.time += dt * r.rate;
      }
      if (r.time >= r.end || master?.ended) {
        r.time = r.start;
        r.loops++;
        startReplay();
      }
      updateReplayUI();
    }

    if (paintFrame) {
      const motionTime = reduced ? 1 : now / 1000;
      if (state.view === 'home') {
        const c = $('#hero-canvas');
        if (c) drawStage(c, motionTime, { players: 2, variant: 'hero', theme: getSong().theme });
      } else if (state.view === 'stage' && !state.practiceMode && state.avatarReplay) {
        drawRecordedPair(false);
      } else if (state.view === 'stage' && !state.practiceMode) {
        const c = $('#stage-canvas');
        if (c && !state.assets.reference) drawStage(c, state.stageTime, { players: state.players, variant: 'stage', theme: getSong().theme });
        const cam = $('#camera-demo');
        if (cam && !state.assets.player1) drawStage(cam, state.stageTime + 0.2, { players: state.players, variant: 'stage', theme: 'cyan' });
      } else if (state.view === 'results' && state.replayMode === 'dance') {
        if (state.avatarReplay?.players[state.resultPlayer]) {
          drawRecordedPair(true);
        } else {
          if (!state.assets.reference) drawStage($('#replay-reference-canvas'), state.replay.time, { players: 1, variant: 'replay', theme: getSong().theme });
          if (!playerAsset()) {
            drawStage($('#replay-player-canvas'), state.replay.time, {
              players: 1,
              variant: 'replay',
              theme: 'cyan',
              player: state.resultPlayer,
              error: !state.custom && scoreAt(timelineFor(state.resultPlayer), state.replay.time) < 60,
            });
          }
        }
      }
    }
  }

  function bindDanceEvents() {
    $('#chk-mirror')?.addEventListener('change', () => {
      alignmentDialog.clearMirrors();
      state.uploadAlignment.player1_mirror = state.uploadAlignment.player2_mirror = null;
      if (!state.practiceResult) invalidateAnalysis();
      syncFileLabels();
    });
    for (const key of ['reference', 'player1', 'player2']) $(`#file-${key}`)?.addEventListener('change', (e) => loadVideo(e.target.files[0], key));
    for (const p of [1, 2]) $(`#file-csv${p}`)?.addEventListener('change', (e) => loadCSV(e.target.files[0], p));
    $('#setup-dialog')?.addEventListener('close', refreshAfterFiles);
  }

  function cleanupDance() {
    stopStage();
    for (const a of Object.values(state.assets)) if (a?.file) URL.revokeObjectURL(a.url);
  }

  return {
    home,
    stopStage,
    toggleStage,
    toggleReplay,
    renderDanceReplay,
    handleDanceAction,
    tickDanceFrame,
    bindDanceEvents,
    cleanupDance,
  };
}
