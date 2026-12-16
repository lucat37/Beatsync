/* ==========================================================================
   SyncStage Common — 공통 유틸리티, 상태, 내비게이션 컨트롤러
   ========================================================================== */
export const $ = (s) => document.querySelector(s);

export const esc = (s) =>
  String(s).replace(/[&<>"']/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));

export const reduced = matchMedia('(prefers-reduced-motion: reduce)').matches;

export const icon = (name) => {
  const paths = {
    person: '<circle cx="12" cy="6" r="3"/><path d="M6 21v-5a6 6 0 0 1 12 0v5M9 21v-5m6 5v-5"/>',
    duo: '<circle cx="8" cy="6" r="2.5"/><circle cx="17" cy="7" r="2.5"/><path d="M3 20v-5a5 5 0 0 1 10 0v5m1-8a4.5 4.5 0 0 1 7 4v4"/>',
    spark: '<path d="m12 2 3 7 7 3-7 3-3 7-3-7-7-3 7-3z"/>',
    camera: '<path d="M23 19a2 2 0 0 1-2 2H3a2 2 0 0 1-2-2V8a2 2 0 0 1 2-2h4l2-3h6l2 3h4a2 2 0 0 1 2 2z"/><circle cx="12" cy="13" r="4"/>',
    loop: '<path d="M19 7H7a4 4 0 0 0-4 4m16-4-4-4m4 4-4 4M5 17h12a4 4 0 0 0 4-4M5 17l4 4m-4-4 4-4"/>',
  };
  return `<svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">${paths[name] || paths.spark}</svg>`;
};

export function formatTime(seconds, decimals = false) {
  const safe = Number.isFinite(seconds) ? Math.max(0, seconds) : 0;
  const units = decimals ? Math.floor((safe + 1e-8) * 10) : Math.floor(safe);
  const whole = decimals ? Math.floor(units / 10) : units;
  const minutes = Math.floor(whole / 60);
  const remainder = whole % 60;
  return `${String(minutes).padStart(2, '0')}:${String(remainder).padStart(2, '0')}${decimals ? `.${units % 10}` : ''}`;
}

export const defaultAlignment = Object.freeze({
  enabled: true, reference: 0, player1: 0, player2: 0,
  player1_duration: null, player2_duration: null, player1_mirror: null, player2_mirror: null,
});

export const state = {
  view: 'home',
  replayMode: 'dance', // 'dance' | 'karaoke'
  song: 'barbarbar',
  players: 1,
  inputSource: 'camera',
  filter: 'all',
  assets: { reference: null, player1: null, player2: null },
  csv: { 1: null, 2: null },
  csvNames: {},
  custom: false,
  resultDuration: 30,
  demoDuration: 30,
  resultReady: false,
  resultPlayer: 1,
  stageTime: 0,
  stageDuration: 30,
  stageRunning: false,
  countdown: 0,
  practiceMode: null,
  avatarScoring: false,
  avatarReplay: null,
  referenceView: 'avatar',
  practiceResult: null,
  uploadAlignment: { ...defaultAlignment },
  resultAlignment: null,
  replay: { playing: false, pending: false, time: 0, start: 0, end: 3, rate: 1, loops: 0, selected: 0 },
  sound: false,
  audio: null,
  audioBeat: -1,
  karaoke: {
    songs: [],
    selected: null,
    previewing: null,
    previewTimer: null,
    search: '',
    sortBy: 'added',
    sortDir: 'desc',
    vocalVolume: 0, // 0 ~ 100 (%)
    pitchShift: 0, // -6.0 ~ +6.0 (0.5 반음 단위)
    tempoRate: 1.0, // 0.50 ~ 1.50 (0.05 배속 단위)
    lyrics: [],
    playing: false,
    scoring: false,
    timer: null,
    ctx: null,
    playCtx: null,
    pitchNode: null,
    vocalGainNode: null,
    stream: null,
    node: null,
    chunks: [],
    sampleRate: 44100,
    lastResult: null,
    replay: {
      playing: false,
      time: 0,
      start: 0,
      end: 3,
      rate: 1,
      selected: 0,
      source: 'both',
    },
  },
};

let toastTimer = null;
const cleanupHooks = [];

export function registerViewCleanup(fn) {
  cleanupHooks.push(fn);
}

export function toast(text) {
  const el = $('#toast');
  if (!el) return;
  el.textContent = text;
  el.classList.add('show');
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => el.classList.remove('show'), 3600);
}

export function setNav() {
  const activeAction =
    state.view === 'results'
      ? 'results'
      : state.view === 'karaoke' || state.view === 'karaoke-room'
        ? 'karaoke'
        : 'home';
  document.querySelectorAll('.nav-link').forEach((b) => b.classList.toggle('active', b.dataset.action === activeAction));
}

let restoringHistory = false;

export function withRestoringHistory(fn) {
  restoringHistory = true;
  try {
    return fn();
  } finally {
    restoringHistory = false;
  }
}

export function changeView(view) {
  for (const fn of cleanupHooks) fn();
  document.querySelectorAll('#app video').forEach((v) => v.pause());
  state.view = view;
  setNav();
  window.scrollTo({ top: 0, behavior: 'instant' });
  if (!restoringHistory && typeof history !== 'undefined') {
    const targetHash = `#${view}`;
    if (!history.state?.view) {
      history.replaceState({ view }, '', targetHash);
    } else if (history.state.view !== view) {
      history.pushState({ view }, '', targetHash);
    }
  }
}
