/* ==========================================================================
   SyncStage Frontend Entry — 공통 / 댄스방 / 노래방 모듈 통합 라우터
   ========================================================================== */
import { state, toast, changeView, withRestoringHistory } from './common.js';
import { createDanceModule } from './dance/dance_room.js';
import { createKaraokeModule } from './karaoke/karaoke_room.js';

export function bootApp(deps) {
  const dance = createDanceModule(deps);
  const karaoke = createKaraokeModule({
    stopDanceStage: dance.stopStage,
    openResultsView: () => openResultsPage(),
  });

  let lastTick = performance.now();
  let lastPaint = 0;

  function buildReplayTabHTML() {
    return `
      <div class="result-tabs" role="group" aria-label="리플레이 모드 선택" style="margin-top:0; margin-bottom:18px;">
        <button class="${state.replayMode === 'dance' ? 'active' : ''}" data-action="replay-mode" data-value="dance">댄스방 리플레이</button>
        <button class="p2 ${state.replayMode === 'karaoke' ? 'active' : ''}" data-action="replay-mode" data-value="karaoke">노래방 리플레이</button>
      </div>
    `;
  }

  function openResultsPage() {
    dance.stopStage();

    changeView('results');
    const tabHTML = buildReplayTabHTML();
    if (state.replayMode === 'karaoke') {
      karaoke.renderKaraokeReplaySection(tabHTML);
    } else {
      state.resultPlayer = Math.min(state.resultPlayer, state.players);
      dance.renderDanceReplay(tabHTML);
    }
  }

  function handleAction(button, event) {
    const action = button.dataset.action;
    const value = button.dataset.value;
    if (state.view === 'loading' && state.avatarScoring) {
      toast('자동 채점이 진행 중입니다.');
      return;
    }
    if (action === 'results') {
      openResultsPage();
      return;
    }
    if (action === 'replay-mode') {
      state.replayMode = value;
      openResultsPage();
      return;
    }
    if (karaoke.handleKaraokeAction(action, value, button, event)) return;
    dance.handleDanceAction(action, value, button, buildReplayTabHTML());
  }

  document.addEventListener('click', (e) => {
    const btn = e.target.closest('[data-action]');
    if (btn && !btn.disabled) handleAction(btn, e);
  });

  document.addEventListener('keydown', (e) => {
    const point = e.target.closest('g[data-action], .kr-song-card[data-action]');
    if (point && (e.key === 'Enter' || e.key === ' ')) {
      e.preventDefault();
      handleAction(point, e);
      return;
    }
    if (e.code === 'Space' && !e.target.closest('button,input,dialog,select')) {
      if (state.view === 'stage') {
        e.preventDefault();
        dance.toggleStage();
      } else if (state.view === 'results') {
        e.preventDefault();
        if (state.replayMode === 'karaoke') karaoke.toggleKaraokeReplay();
        else dance.toggleReplay();
      }
    }
  });

  dance.bindDanceEvents();

  window.addEventListener('popstate', (e) => {
    const target = e.state?.view || 'home';
    if (state.view === 'loading' && state.avatarScoring) {
      history.pushState({ view: 'loading' }, '', '#loading');
      toast('자동 채점이 진행 중입니다.');
      return;
    }
    withRestoringHistory(() => {
      if (target === 'karaoke' || (state.view === 'karaoke-room' && target !== 'home' && target !== 'results')) {
        karaoke.handleKaraokeAction('karaoke');
      } else if (target === 'results') {
        openResultsPage();
      } else {
        dance.home();
      }
    });
  });
  fetch('/api/system/hello', { method: 'POST', keepalive: true }).catch(() => {});
  window.addEventListener('pagehide', () => {
    try { navigator.sendBeacon('/api/system/bye'); } catch {}
  });

  let metricsTimer = null;
  async function pollRpiMetrics() {
    const badge = document.getElementById('rpi-metrics');
    if (!badge) return false;
    try {
      const res = await fetch('/api/system/metrics', { cache: 'no-store' });
      if (!res.ok) return false;
      const data = await res.json();
      if (!data.is_rpi) return false;
      const cpu = typeof data.cpu_percent === 'number' ? `${Math.round(data.cpu_percent)}%` : '-';
      const temp = typeof data.temp_c === 'number' ? `${data.temp_c.toFixed(1)}°C` : '-';
      badge.textContent = `Pi CPU ${cpu} · ${temp}`;
      badge.classList.toggle('is-warm', typeof data.temp_c === 'number' && data.temp_c >= 70 && data.temp_c < 80);
      badge.classList.toggle('is-hot', typeof data.temp_c === 'number' && data.temp_c >= 80);
      badge.hidden = false;
      return true;
    } catch {
      return false;
    }
  }
  pollRpiMetrics().then((isRpi) => {
    if (isRpi) metricsTimer = setInterval(pollRpiMetrics, 3000);
  });

  window.addEventListener('beforeunload', () => {
    dance.cleanupDance();
    karaoke.cleanupKaraoke();
    if (metricsTimer) clearInterval(metricsTimer);
  });

  document.addEventListener('visibilitychange', () => {
    if (document.hidden && state.view === 'stage' && state.stageRunning) dance.toggleStage();
    lastTick = performance.now();
  });

  function tick(now) {
    const dt = Math.min(0.1, (now - lastTick) / 1000);
    lastTick = now;

    const paintFrame = now - lastPaint >= 1000 / 30 && !document.hidden;
    if (paintFrame) lastPaint = now;

    dance.tickDanceFrame(now, dt, paintFrame);
    karaoke.tickKaraokeFrame(dt);
    requestAnimationFrame(tick);
  }

  dance.home();
  requestAnimationFrame(tick);
}