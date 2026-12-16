import { postWithTracks, trackSource } from './upload_tracks.js';
const CSS_URL = new URL('../../css/video_alignment.css', import.meta.url).href;
const LABELS = { reference: '기준 안무', player1: '플레이어 1', player2: '플레이어 2' };
const EMPTY_OFFSETS = { reference: 0, player1: 0, player2: 0 };

function displayTime(seconds) {
  const centiseconds = Math.round(seconds * 100);
  const minutes = Math.floor(centiseconds / 6000);
  const remainder = ((centiseconds % 6000) / 100).toFixed(2).padStart(5, '0');
  return `${minutes}:${remainder}`;
}

export function createVideoAlignment({ onApply = () => {}, onAnalyze = () => {} } = {}) {
  let dialog;
  let assets;
  let offsets;
  let player = 'player1';
  let preview = null;
  let enabled = true;
  let globalMirror = false;
  let generation = 0;
  let pending = false;
  let candidates = [];
  let remembered;

  function buildDialog() {
    if (!document.querySelector('link[data-video-alignment]')) {
      const stylesheet = document.createElement('link');
      stylesheet.rel = 'stylesheet';
      stylesheet.href = CSS_URL;
      stylesheet.dataset.videoAlignment = '';
      document.head.append(stylesheet);
    }

    const modal = document.createElement('dialog');
    modal.className = 'upload-sync-dialog';
    modal.setAttribute('aria-labelledby', 'upload-sync-title');
    modal.setAttribute('aria-describedby', 'upload-sync-guide');
    modal.innerHTML = `
      <header class="upload-sync-head">
        <h2 id="upload-sync-title">시작점 맞추기</h2>
        <button type="button" class="icon-btn" data-sync-command="close" aria-label="시작점 맞추기 닫기">×</button>
      </header>
      <p id="upload-sync-guide" class="upload-sync-guide">같은 노래라면 <strong>음악으로 찾기</strong>, 다른 커버에서 같은 안무를 찾으려면 <strong>동작으로 찾기</strong>를 눌러요. 직접 맞추려면 양쪽 영상을 같은 동작에 멈추고 각각 <strong>여기를 시작점으로</strong>를 누르세요.</p>
      <div class="upload-sync-methods">
        <label><input type="checkbox" data-sync-enabled checked> 시작점 보정 사용</label>
        <button type="button" class="button secondary small" data-sync-command="audio">음악으로 찾기</button>
        <button type="button" class="button secondary small" data-sync-command="motion">동작으로 찾기</button>
      </div>
      <div class="upload-sync-player" data-sync-player-picker role="group" aria-label="비교할 플레이어">
        <button type="button" class="button secondary" data-sync-player="player1">플레이어 1</button>
        <button type="button" class="button secondary" data-sync-player="player2">플레이어 2</button>
      </div>
      <div class="upload-sync-pair" data-sync-pair></div>
      <div class="upload-sync-options" data-sync-options></div>
      <label class="upload-sync-length">비교 길이
        <select data-sync-length>
          <option value="all">각 영상 끝까지</option><option value="common">두 영상이 겹치는 만큼</option>
          <option value="5">5초</option><option value="10">10초</option><option value="20">20초</option>
          <option value="chosen" hidden>선택한 후보 구간</option>
        </select>
      </label>
      <p class="upload-sync-summary" data-sync-summary></p>
      <p class="upload-sync-status" data-sync-status role="status"></p>
      <p data-sync-trial-result class="upload-sync-summary" role="status"></p>
      <footer class="upload-sync-controls">
        <button type="button" class="button ghost" data-sync-command="reset">시작점 초기화</button>
        <div>
          <button type="button" class="button secondary" data-sync-command="preview" aria-pressed="false">맞춰서 재생</button>
          <button type="button" class="button secondary" data-sync-command="trial">보정 전·후 점수 비교</button>
          <button type="button" class="button secondary" data-sync-command="apply">시작점 적용</button>
          <button type="button" class="button primary" data-sync-command="analyze">이 시작점으로 채점</button>
        </div>
      </footer>`;
    modal.addEventListener('click', handleClick);
    modal.addEventListener('change', event => {
      if (event.target.matches('[data-sync-length]')) {
        const value = event.target.value;
        invalidate();
        pausePair();
        offsets[player + '_length_mode'] = value;
        if (value !== 'chosen') offsets[player + '_duration'] = effectiveLength(player);
        updateControls();
        return;
      }
      if (!event.target.matches('[data-sync-enabled]')) return;
      enabled = event.target.checked;
      invalidate();
      pausePair();
      renderPair();
      message(enabled ? '선택해 둔 시작점과 구간을 불러왔어요.' : '두 영상의 처음부터 비교해요. 다시 켜면 선택한 시작점으로 돌아가요.');
    });
    modal.addEventListener('close', () => {
      if (!modal.open) { invalidate(); releaseVideos(); }
    });
    document.body.append(modal);
    return modal;
  }

  const pair = () => dialog.querySelector('[data-sync-pair]');
  const videoFor = (key) => pair().querySelector(`video[data-sync-video="${key}"]`);
  const previewButton = () => dialog.querySelector('[data-sync-command="preview"]');

  function message(value) {
    dialog.querySelector('[data-sync-status]').textContent = value;
  }

  function invalidate() {
    generation++;
    pending = false;
    dialog.querySelector('[data-sync-trial-result]').textContent = '';
    updateControls();
  }

  function selectedStart(key) { return enabled ? offsets[key] : 0; }

  function commonLength(key = player) {
    return Math.max(0, Math.min(assets.reference.duration - selectedStart('reference'), assets[key].duration - selectedStart(key)));
  }

  function effectiveLength(key) {
    if (!enabled) return null;
    const mode = offsets[key + '_length_mode'];
    if (mode === 'all') return null;
    if (mode === 'common') return commonLength(key);
    const length = ['5','10','20'].includes(mode) ? Number(mode) : offsets[key + '_duration'];
    return Number.isFinite(length) && length > 0 ? Math.min(length, commonLength(key)) : null;
  }

  function updateControls() {
    if (!dialog || !assets) return;
    for (const btn of dialog.querySelectorAll('[data-sync-command]')) {
      const cmd = btn.dataset.syncCommand;
      if (['audio','motion','earlier','later','mark','candidate','whole','trial'].includes(cmd)) btn.disabled = !enabled || (pending && ['audio','motion','trial'].includes(cmd));
    }
    const summary = dialog.querySelector('[data-sync-summary]');
    const length = effectiveLength(player);
    const lengthSelect = dialog.querySelector('[data-sync-length]');
    lengthSelect.disabled = !enabled;
    const chosenOption = lengthSelect.querySelector('[value=chosen]');
    const mode = enabled && (offsets[player + '_length_mode'] || (length ? 'chosen' : 'all'));
    chosenOption.hidden = mode !== 'chosen';
    chosenOption.textContent = length ? `선택 구간 ${length.toFixed(2)}초` : '선택한 후보 구간';
    lengthSelect.value = mode || 'all';
    summary.textContent = enabled
      ? `기준 ${displayTime(selectedStart('reference'))} ↔ ${LABELS[player]} ${displayTime(selectedStart(player))} · ${length ? displayTime(length) + ' 구간만 채점' : '각 시작점부터 끝까지 채점'} · 함께 볼 수 있는 길이 ${displayTime(commonLength())}`
      : '보정 끔 · 두 영상 모두 0초부터 끝까지 채점';
  }

  function showCandidates(items) {
    candidates = items;
    const host = dialog.querySelector('[data-sync-options]');
    host.replaceChildren();
    for (const [index, item] of items.entries()) {
      const btn = document.createElement('button');
      btn.type = 'button';
      btn.className = 'button secondary small';
      btn.dataset.syncCommand = 'candidate';
      btn.dataset.index = String(index);
      const where = `기준 ${displayTime(item.reference_start)} ↔ 내 영상 ${displayTime(item.player_start)}`;
      btn.textContent = item.duration
        ? `후보 ${index + 1} · ${where} · ${item.duration.toFixed(1)}초${Number.isFinite(item.score) ? ' · 구간 ' + item.score.toFixed(1) + '점' : ''}${item.mirror ? ' · 좌우 반전' : ''}`
        : `이 음악 시작점 사용 · ${where}`;
      host.append(btn);
    }
    updateControls();
  }

  function choose(item) {
    if (!item) return;
    invalidate();
    pausePair();
    const sharedNote = moveReference(item.reference_start);
    offsets[player] = normalizedStart(player, item.player_start);
    offsets[player + '_duration'] = item.duration || null;
    offsets[player + '_length_mode'] = item.duration ? 'chosen' : 'all';
    offsets[player + '_mirror'] = typeof item.mirror === 'boolean' ? item.mirror : null;
    for (const key of ['reference', player]) {
      if (videoFor(key).readyState >= 1) videoFor(key).currentTime = offsets[key];
      showOffset(key);
    }
    updateControls();
    message(sharedNote || '시작점을 선택했어요. 맞춰서 재생으로 확인하고 필요하면 0.1초씩 조정하세요.');
  }

  function moveReference(value) {
    const start = normalizedStart('reference', value);
    const shift = start - offsets.reference;
    offsets.reference = start;
    const other = player === 'player1' ? 'player2' : 'player1';
    if (!assets[other] || Math.abs(shift) < 0.0005) return '';
    const target = offsets[other] + shift;
    offsets[other] = normalizedStart(other, target);
    return Math.abs(target - offsets[other]) >= .001
      ? `${LABELS[other]} 시작점이 영상 범위를 벗어나 가장 가까운 위치로 옮겼어요. ${LABELS[other]}도 선택해서 구간을 확인하세요.`
      : `기준 시작점을 공유하므로 ${LABELS[other]}도 같은 시간만큼 옮겼어요.`;
  }

  async function requestMatch(method) {
    pausePair();
    invalidate();
    const token = generation;
    const files = { reference: trackSource(assets.reference), player: assets[player].file };
    pending = true;
    showCandidates([]);
    message(method === 'audio' ? '두 영상의 음악을 비교하고 있어요…' : '처음에는 두 영상의 관절을 추출해요. 준비된 관절은 다른 후보를 시험할 때 다시 사용해요…');
    try {
      let response;
      if (method === 'audio') {
        const fields = new FormData();
        if (files.reference.libraryName) fields.append('library_name', files.reference.libraryName);
        else fields.append('reference', files.reference);
        fields.append('player', files.player);
        response = await fetch('/api/dance/align-audio', {method:'POST', body: fields});
      } else {
        response = await postWithTracks('/api/dance/align-motion', files);
      }
      const data = await response.json();
      if (generation !== token) return;
      if (!response.ok) throw new Error(data.error || '비교할 구간을 찾지 못했어요.');
      showCandidates(method === 'audio' ? [data] : data.candidates);
      message(method === 'audio' ? '찾은 음악 시작점을 눌러 확인하세요.' : '비슷한 안무 후보를 실제 구간 점수가 높은 순서로 표시했어요. 후보를 눌러 두 화면을 확인하세요.');
    } catch (error) {
      if (generation === token) message(error.message);
    } finally {
      if (generation === token) { pending = false; updateControls(); }
    }
  }

  async function tryRange() {
    invalidate();
    const token = generation;
    pending = true;
    updateControls();
    message('같은 파일로 보정 전과 후를 채점하고 있어요…');
    const fields = new FormData();
    fields.set('reference_start', offsets.reference);
    fields.set('player_start', offsets[player]);
    fields.set('mirror', String(offsets[player + '_mirror'] ?? globalMirror));
    const length = effectiveLength(player);
    if (length) fields.set('duration', length);
    try {
      const response = await postWithTracks('/api/dance/try-range', {reference:trackSource(assets.reference),player:assets[player].file}, fields);
      const data = await response.json();
      if (generation !== token) return;
      if (!response.ok) throw new Error(data.error || '시험 채점이 어려워요.');
      const score = value => Number.isFinite(value) ? value.toFixed(1) + '점' : '판정 보류';
      dialog.querySelector('[data-sync-trial-result]').textContent = `0초부터 ${score(data.off)} / 선택 위치부터 ${score(data.on)} · ${data.duration ? '각각 ' + data.duration.toFixed(1) + '초 비교' : '각 시작점부터 영상 끝까지 비교'}`;
      message('같은 관절 기록으로 계산한 결과예요.');
    } catch (error) {
      if (generation === token) message(error.message);
    } finally {
      if (generation === token) { pending = false; updateControls(); }
    }
  }

  async function exportCsv(key) {
    const file = trackSource(assets[key]);
    const token = generation;
    message('원본 영상 시간 기준으로 관절 CSV를 준비하고 있어요…');
    try {
      const response = await postWithTracks('/api/dance/export-csv', {video:file});
      if (!response.ok) throw new Error((await response.json()).error || 'CSV를 준비하지 못했어요.');
      const blob = await response.blob();
      if (generation !== token || !dialog.open) return;
      const link = document.createElement('a');
      link.href = URL.createObjectURL(blob);
      link.download = file.name.replace(/\.[^.]+$/, '') + '_관절.csv';
      link.click();
      setTimeout(() => URL.revokeObjectURL(link.href), 30000);
      message('관절 CSV를 다운로드했어요.');
    } catch (error) {
      if (generation === token) message(error.message);
    }
  }

  function normalizedStart(key, value) {
    if (!assets[key]) return 0;
    const parsed = Number(value);
    const seconds = Number.isFinite(parsed) ? Math.max(0, parsed) : 0;
    const duration = Number(assets[key].duration);
    const limit = Number.isFinite(duration) ? Math.max(0, duration - 0.001) : Infinity;
    return Math.floor(Math.min(seconds, limit) * 1000 + 1e-8) / 1000;
  }

  function showOffset(key) {
    pair().querySelector(`[data-sync-value="${key}"]`).textContent = displayTime(selectedStart(key));
  }

  function stopPreview() {
    if (!preview) return;
    const run = preview;
    preview = null;
    cancelAnimationFrame(run.animation);
    run.reference.pause();
    run.player.pause();
    run.player.muted = run.wasMuted;
    previewButton().textContent = '맞춰서 재생';
    previewButton().setAttribute('aria-pressed', 'false');
  }

  function pausePair() {
    stopPreview();
    pair().querySelectorAll('video').forEach((video) => video.pause());
  }

  function releaseVideos() {
    pausePair();
    for (const video of pair().querySelectorAll('video')) {
      video.removeAttribute('src');
      video.load();
    }
    pair().replaceChildren();
  }

  function renderPair() {
    releaseVideos();
    dialog.querySelector('[data-sync-player-picker]').hidden = !assets.player2;
    for (const button of dialog.querySelectorAll('[data-sync-player]')) {
      button.setAttribute('aria-pressed', String(button.dataset.syncPlayer === player));
    }
    pair().innerHTML = ['reference', player].map((key) => `
      <section class="upload-sync-card" aria-label="${LABELS[key]} 시작점">
        <div class="upload-sync-card-title">
          <h3>${LABELS[key]}</h3>
          <span data-sync-name="${key}"></span>
        </div>
        <video controls playsinline preload="metadata" data-sync-video="${key}" aria-label="${LABELS[key]} 영상"></video>
        <div class="upload-sync-start">
          <span>시작점 <output data-sync-value="${key}"></output></span>
          <div class="upload-sync-nudge" role="group" aria-label="${LABELS[key]} 시작점 미세 조정">
            <button type="button" class="button secondary" data-sync-command="earlier" data-sync-key="${key}" aria-label="${LABELS[key]} 시작점을 0.1초 앞당기기">−0.1초</button>
            <button type="button" class="button secondary" data-sync-command="later" data-sync-key="${key}" aria-label="${LABELS[key]} 시작점을 0.1초 늦추기">+0.1초</button>
          </div>
          <button type="button" class="button ghost" data-sync-command="mark" data-sync-key="${key}">여기를 시작점으로</button>
          <button type="button" class="button ghost" data-sync-command="export" data-sync-key="${key}">관절 CSV 저장</button>
        </div>
      </section>`).join('');

    for (const key of ['reference', player]) {
      const video = videoFor(key);
      const name = pair().querySelector(`[data-sync-name="${key}"]`);
      name.textContent = assets[key].name || LABELS[key];
      name.title = name.textContent;
      showOffset(key);
      video.addEventListener('loadedmetadata', () => { video.currentTime = selectedStart(key); }, { once: true });
      video.addEventListener('play', () => {
        if (!preview && videoFor(key) === video) videoFor(key === 'reference' ? player : 'reference')?.pause();
      });
      video.addEventListener('pause', () => {
        if (preview?.started && video.paused && (video === preview.reference || video === preview.player)) stopPreview();
      });
      video.src = assets[key].url;
    }
    updateControls();
  }

  function syncPair(run) {
    if (preview !== run) return;
    if (run.reference.ended || run.player.ended || (run.length && run.reference.currentTime >= run.referenceStart + run.length)) {
      stopPreview();
      return;
    }
    const expected = run.playerStart + run.reference.currentTime - run.referenceStart;
    const duration = run.player.duration;
    if (expected >= duration) {
      stopPreview();
      return;
    }
    if (!run.reference.seeking && !run.player.seeking && run.player.readyState >= 2
      && Math.abs(run.player.currentTime - expected) > 0.12) {
      run.player.currentTime = Math.min(duration, Math.max(run.playerStart, expected));
    }
    run.animation = requestAnimationFrame(() => syncPair(run));
  }

  async function togglePreview() {
    if (preview) {
      stopPreview();
      return;
    }
    const reference = videoFor('reference');
    const playerVideo = videoFor(player);
    if (reference.readyState < 1 || playerVideo.readyState < 1) {
      message('영상이 준비되면 다시 재생을 눌러 주세요.');
      return;
    }
    pausePair();
    const run = {
      reference,
      player: playerVideo,
      referenceStart: selectedStart('reference'),
      playerStart: selectedStart(player),
      length: effectiveLength(player),
      wasMuted: playerVideo.muted,
      animation: 0,
      started: false,
    };
    preview = run;
    previewButton().textContent = '동시 재생 멈춤';
    previewButton().setAttribute('aria-pressed', 'true');
    message('선택한 시작점에서 함께 재생합니다. 소리는 기준 영상에서 나와요.');
    reference.currentTime = run.referenceStart;
    playerVideo.currentTime = run.playerStart;
    playerVideo.muted = true;
    try {
      await Promise.all([reference.play(), playerVideo.play()]);
      if (preview === run) {
        run.started = true;
        syncPair(run);
      }
    } catch {
      if (preview === run) {
        stopPreview();
        message('두 영상을 재생할 수 없어요. 각 영상이 재생되는지 확인해 주세요.');
      }
    }
  }

  function setOffset(key, operation) {
    invalidate();
    pausePair();
    const video = videoFor(key);
    if (operation === 'mark' && video.readyState < 1) {
      message('영상이 준비된 뒤 시작점을 표시해 주세요.');
      return;
    }
    const delta = operation === 'earlier' ? -0.1 : 0.1;
    const target = operation === 'mark' ? video.currentTime : offsets[key] + delta;
    const sharedNote = key === 'reference' ? moveReference(target) : '';
    if (key !== 'reference') offsets[key] = normalizedStart(key, target);
    if (video.readyState >= 1) video.currentTime = offsets[key];
    showOffset(key);
    updateControls();
    message(`${LABELS[key]} 시작점을 ${displayTime(offsets[key])}로 맞췄어요. ${sharedNote}`.trim());
  }

  function close() {
    if (!dialog?.open) return;
    invalidate();
    releaseVideos();
    dialog.close();
  }

  function handleClick(event) {
    const button = event.target.closest('button');
    if (!button) return;
    const nextPlayer = button.dataset.syncPlayer;
    if (nextPlayer && nextPlayer !== player) {
      invalidate();
      player = nextPlayer;
      renderPair();
      showCandidates([]);
      message('기준 안무 시작점은 두 플레이어에 공통으로 적용돼요.');
      return;
    }
    const command = button.dataset.syncCommand;
    if (command === 'audio' || command === 'motion') requestMatch(command);
    if (command === 'export') exportCsv(button.dataset.syncKey);
    if (command === 'candidate') choose(candidates[Number(button.dataset.index)]);
    if (command === 'trial') tryRange();
    if (command === 'close') close();
    if (command === 'preview') togglePreview();
    if (command === 'reset') {
      offsets = { ...EMPTY_OFFSETS };
      invalidate();
      showCandidates([]);
      renderPair();
      message('모든 시작점을 0초로 되돌렸어요.');
    }
    if (command === 'mark' || command === 'earlier' || command === 'later') {
      setOffset(button.dataset.syncKey, command);
    }
    if (command === 'apply' || command === 'analyze') {
      remembered = { assets: [assets.reference, assets.player1, assets.player2], offsets: { ...offsets } };
      const selected = enabled ? { ...offsets, enabled: true } : { ...EMPTY_OFFSETS, enabled: false };
      if (enabled) {
        for (const key of ['player1','player2']) {
          if (assets[key]) selected[key + '_duration'] = effectiveLength(key);
        }
      }
      close();
      (command === 'apply' ? onApply : onAnalyze)(selected);
    }
  }

  return {
    open(files, values = EMPTY_OFFSETS, options = {}) {
      if (!files?.reference?.url || !files?.player1?.url) return false;
      if (!dialog) dialog = buildDialog();
      assets = files;
      player = 'player1';
      globalMirror = Boolean(options.mirror);
      enabled = values.enabled !== false;
      const restore = !enabled && remembered && remembered.assets.every((asset, i) => asset === [assets.reference, assets.player1, assets.player2][i]);
      offsets = { ...(restore ? remembered.offsets : values) };
      for (const key of Object.keys(EMPTY_OFFSETS)) offsets[key] = normalizedStart(key, offsets[key]);
      dialog.querySelector('[data-sync-enabled]').checked = enabled;
      renderPair();
      showCandidates([]);
      message('');
      if (!dialog.open) dialog.showModal();
      return true;
    },
    close,
    clearMirrors() {
      for (const previous of [offsets, remembered?.offsets]) {
        if (previous) previous.player1_mirror = previous.player2_mirror = null;
      }
    },
  };
}
