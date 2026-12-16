/* ==========================================================================
   SyncStage Karaoke Room — 곡 선택 / 전처리 / 키(0.5)·속도(0.05)·보컬 조절 / 리플레이
   ========================================================================== */
import { $, esc, formatTime, state, toast, changeView, registerViewCleanup } from '../common.js';

export function createKaraokeModule({ stopDanceStage, openResultsView }) {
  const karaokeAudio = $('#karaoke-inst');
  const karaokeVocal = $('#karaoke-vocal');
  let mic = null;
  let micCheckUrl = null;
  let roomVersion = 0;
  let replayVersion = 0;
  let graphPromise = null;
  let scoreRequest = null;
  let preloadedTrack = null;
  const replaySources = new Map();

  /* 실시간 듀얼 딜레이 라인 피치 시프터 Worklet (속도와 독립적으로 음정만 반음 단위 변환) */
  const PITCH_WORKLET_CODE = `
    class KaraokePitchShifterProcessor extends AudioWorkletProcessor {
      static get parameterDescriptors() {
        return [{ name: 'pitchRatio', defaultValue: 1.0, minValue: 0.5, maxValue: 2.0, automationRate: 'k-rate' }];
      }
      constructor() {
        super();
        this.bufSize = 16384;
        this.mask = this.bufSize - 1;
        this.buffers = [new Float32Array(this.bufSize), new Float32Array(this.bufSize)];
        this.writePos = 0;
        this.phase = 0;
        this.grainLen = Math.round(sampleRate * 0.045);
      }
      process(inputs, outputs, parameters) {
        const input = inputs[0];
        const output = outputs[0];
        if (!output || !output.length) return true;
        const ratio = parameters.pitchRatio[0];
        const step = (1.0 - ratio) / this.grainLen;
        const numSamples = output[0].length;

        for (let i = 0; i < numSamples; i++) {
          this.phase += step;
          if (this.phase >= 1.0) this.phase -= 1.0;
          else if (this.phase < 0.0) this.phase += 1.0;

          const p1 = this.phase;
          const p2 = p1 + 0.5 >= 1.0 ? p1 - 0.5 : p1 + 0.5;
          const d1 = p1 * this.grainLen;
          const d2 = p2 * this.grainLen;
          const w1 = 1.0 - Math.abs(2.0 * p1 - 1.0);
          const w2 = 1.0 - Math.abs(2.0 * p2 - 1.0);

          for (let ch = 0; ch < output.length; ch++) {
            const inCh = input && input[ch] ? input[ch] : (input && input[0] ? input[0] : null);
            const buf = this.buffers[ch] || (this.buffers[ch] = new Float32Array(this.bufSize));
            const sample = inCh ? inCh[i] : 0.0;
            buf[this.writePos] = sample;

            if (Math.abs(ratio - 1.0) < 1e-4) {
              output[ch][i] = sample;
            } else {
              const r1 = (this.writePos - d1 + this.bufSize) % this.bufSize;
              const r1i = r1 | 0;
              const r1f = r1 - r1i;
              const s1 = buf[r1i] * (1.0 - r1f) + buf[(r1i + 1) & this.mask] * r1f;

              const r2 = (this.writePos - d2 + this.bufSize) % this.bufSize;
              const r2i = r2 | 0;
              const r2f = r2 - r2i;
              const s2 = buf[r2i] * (1.0 - r2f) + buf[(r2i + 1) & this.mask] * r2f;

              output[ch][i] = s1 * w1 + s2 * w2;
            }
          }
          this.writePos = (this.writePos + 1) & this.mask;
        }
        return true;
      }
    }
    registerProcessor('karaoke-pitch-shifter', KaraokePitchShifterProcessor);
  `;

  const SECTION_TAG_RE = /\[(?:intro|outro|verse(?:\s*\d+)?|pre-?chorus|chorus|bridge|hook|rap|refrain|inst|instrumental|interlude|solo|ending|파트\s*\d*|간주|전주|후주)[^\]]*\]/gi;
  const ANY_BRACKET_TAG_RE = /\[[^\]]{1,40}\]/g;

  function stripBracketTags(raw) {
    if (!raw) return '';
    return String(raw)
      .replace(/\r\n?/g, '\n')
      .replace(SECTION_TAG_RE, ' ')
      .replace(ANY_BRACKET_TAG_RE, (match) => {
        const inner = match.slice(1, -1).trim();
        if (!inner || inner.length <= 24) return ' ';
        return match;
      })
      .replace(/\n{2,}/g, ' ')
      .replace(/\n+/g, ' ')
      .replace(/[ \t]{2,}/g, ' ')
      .trim();
  }

  function normalizeLyrics(rawLyrics) {
    if (!Array.isArray(rawLyrics)) return [];
    const normalized = [];

    for (const item of rawLyrics) {
      if (!item || typeof item !== 'object') continue;
      const start = Number(item.start);
      const end = Number(item.end);
      const safeStart = Number.isFinite(start) ? start : 0;
      const safeEnd = Number.isFinite(end) ? Math.max(safeStart, end) : safeStart + 3;

      const rawText = String(item.text ?? '');
      const cleanText = stripBracketTags(rawText);
      const rawScoreText = item.score_text !== undefined ? String(item.score_text) : rawText;
      const cleanScoreText = stripBracketTags(rawScoreText);

      const isInterlude = cleanScoreText === '' && (cleanText === '' || cleanText.includes('간주'));
      if (!isInterlude && !cleanText && !cleanScoreText) continue;

      const rawWords = Array.isArray(item.words) ? item.words : null;
      const cleanWords = rawWords
        ? rawWords
            .map((w) => {
              if (!w || typeof w !== 'object') return null;
              const wt = String(w.word ?? w.text ?? '').trim();
              const ws = Number(w.start);
              const we = Number(w.end);
              if (!wt || !Number.isFinite(ws)) return null;
              return { word: wt, start: ws, end: Number.isFinite(we) ? Math.max(ws, we) : ws + 0.25 };
            })
            .filter(Boolean)
        : null;

      normalized.push({
        ...item,
        start: safeStart,
        end: safeEnd,
        text: isInterlude ? (cleanText || '간주 중') : cleanText,
        score_text: isInterlude ? '' : cleanScoreText,
        words: cleanWords && cleanWords.length ? cleanWords : null,
      });
    }

    return normalized;
  }

  function clearPreloadedTrack() {
    if (!preloadedTrack) return;
    if (preloadedTrack.instUrl) URL.revokeObjectURL(preloadedTrack.instUrl);
    if (preloadedTrack.vocalUrl) URL.revokeObjectURL(preloadedTrack.vocalUrl);
    preloadedTrack = null;
  }

  async function fetchBlobWithRetry(url, signal, retries = 2) {
    let lastErr = null;
    for (let attempt = 0; attempt <= retries; attempt += 1) {
      try {
        const res = await fetch(url, { signal, cache: 'no-store' });
        if (!res.ok) return { ok: false, status: res.status, blob: null };
        const blob = await res.blob();
        return { ok: true, status: res.status, blob };
      } catch (err) {
        if (err?.name === 'AbortError') throw err;
        lastErr = err;
        if (attempt < retries) {
          await new Promise((r) => setTimeout(r, 250 * (attempt + 1)));
        }
      }
    }
    throw lastErr || new Error('네트워크 연결이 끊겼습니다.');
  }

  async function preloadSongBuffers(songName, signal) {
    if (preloadedTrack && preloadedTrack.songName === songName) {
      return preloadedTrack;
    }
    clearPreloadedTrack();
    const encoded = encodeURIComponent(songName);
    // 대용량 오디오 2개를 순차로 받아 개발 서버(Werkzeug)의 동시 스트림 연결 끊김(ERR_CONNECTION_RESET) 방지
    const inst = await fetchBlobWithRetry(`/api/karaoke/songs/${encoded}/inst`, signal);
    if (!inst.ok || !inst.blob) throw new Error('반주 파일을 내려받지 못했습니다.');
    const instUrl = URL.createObjectURL(inst.blob);

    let vocalUrl = null;
    try {
      const vocal = await fetchBlobWithRetry(`/api/karaoke/songs/${encoded}/vocals`, signal);
      if (vocal.ok && vocal.blob) {
        vocalUrl = URL.createObjectURL(vocal.blob);
      }
    } catch (err) {
      if (err?.name === 'AbortError') {
        URL.revokeObjectURL(instUrl);
        throw err;
      }
    }

    preloadedTrack = { songName, instUrl, vocalUrl };
    return preloadedTrack;
  }

  function waitMediaReady(audioEl) {
    if (!audioEl || !audioEl.src) return Promise.resolve();
    if (audioEl.readyState >= 4) return Promise.resolve();
    return new Promise((resolve) => {
      const onReady = () => {
        audioEl.removeEventListener('canplaythrough', onReady);
        audioEl.removeEventListener('error', onReady);
        resolve();
      };
      audioEl.addEventListener('canplaythrough', onReady, { once: true });
      audioEl.addEventListener('error', onReady, { once: true });
      audioEl.load();
    });
  }

  function parseSongMeta(rawName) {
    const str = String(rawName || '').trim();
    const sepIdx = str.indexOf(' - ');
    if (sepIdx > 0) {
      return {
        artist: str.slice(0, sepIdx).trim(),
        title: str.slice(sepIdx + 3).trim() || str,
      };
    }
    return { artist: '', title: str };
  }

  function formatPitchLabel(semitones) {
    const val = Math.round((Number(semitones) || 0) * 2) / 2;
    if (val === 0) return '0.0 키';
    return `${val > 0 ? '+' : ''}${val.toFixed(1)} 키`;
  }

  function formatTempoLabel(rate) {
    const val = Math.round((Number(rate) || 1) * 20) / 20;
    return `${val.toFixed(2)}×`;
  }

  async function ensurePlaybackGraph() {
    if (!graphPromise) {
      graphPromise = buildPlaybackGraph().catch(error => {
        graphPromise = null;
        throw error;
      });
    }
    await graphPromise;
    if (state.karaoke.playCtx?.state === 'suspended') await state.karaoke.playCtx.resume();
  }

  async function buildPlaybackGraph() {
    if (state.karaoke.playCtx && state.karaoke.pitchNode) {
      if (state.karaoke.playCtx.state === 'suspended') {
        await state.karaoke.playCtx.resume();
      }
      return;
    }
    if (!karaokeAudio) return;

    const playCtx = new (window.AudioContext || window.webkitAudioContext)();
    const blob = new Blob([PITCH_WORKLET_CODE], { type: 'application/javascript' });
    const url = URL.createObjectURL(blob);
    try {
      await playCtx.audioWorklet.addModule(url);
    } catch (error) {
      await playCtx.close().catch(() => {});
      throw error;
    } finally {
      URL.revokeObjectURL(url);
    }

    const pitchNode = new AudioWorkletNode(playCtx, 'karaoke-pitch-shifter', {
      numberOfInputs: 1,
      numberOfOutputs: 1,
      outputChannelCount: [2],
    });

    karaokeAudio.preservesPitch = true;
    const instSrc = playCtx.createMediaElementSource(karaokeAudio);
    instSrc.connect(pitchNode);

    let vocalGainNode = null;
    if (karaokeVocal) {
      karaokeVocal.preservesPitch = true;
      karaokeVocal.muted = false;
      karaokeVocal.volume = 1;
      vocalGainNode = playCtx.createGain();
      vocalGainNode.gain.value = Math.max(0, Math.min(1, (Number(state.karaoke.vocalVolume) || 0) / 100));
      const vocalSrc = playCtx.createMediaElementSource(karaokeVocal);
      vocalSrc.connect(vocalGainNode);
      vocalGainNode.connect(pitchNode);
    }
    pitchNode.connect(playCtx.destination);

    state.karaoke.playCtx = playCtx;
    state.karaoke.pitchNode = pitchNode;
    state.karaoke.vocalGainNode = vocalGainNode;
  }

  function applyVocalVolume() {
    const slider = $('#kr-vocal-slider');
    const rawVol = slider ? Number(slider.value) : Number(state.karaoke.vocalVolume);
    const vol = Math.max(0, Math.min(100, Number.isFinite(rawVol) ? rawVol : 0));
    state.karaoke.vocalVolume = vol;
    if (slider && Number(slider.value) !== vol) {
      slider.value = String(vol);
    }
    if (state.karaoke.vocalGainNode && state.karaoke.playCtx) {
      state.karaoke.vocalGainNode.gain.setValueAtTime(vol / 100, state.karaoke.playCtx.currentTime);
      if (karaokeVocal) {
        karaokeVocal.muted = false;
        karaokeVocal.volume = 1;
      }
    } else if (karaokeVocal) {
      karaokeVocal.muted = vol === 0;
      karaokeVocal.volume = vol / 100;
    }
    if (state.karaoke.playing && karaokeVocal && karaokeVocal.src && karaokeVocal.paused && vol > 0) {
      if (Number.isFinite(karaokeAudio?.currentTime)) {
        karaokeVocal.currentTime = karaokeAudio.currentTime;
      }
      karaokeVocal.play().catch(() => {});
    }
    const label = $('#kr-vocal-val');
    if (label) label.textContent = `${vol}%`;
  }

  function applyKeyAndTempo() {
    const pitch = Math.max(-6.0, Math.min(6.0, Math.round((Number(state.karaoke.pitchShift) || 0) * 2) / 2));
    const tempo = Math.max(0.5, Math.min(2.0, Math.round((Number(state.karaoke.tempoRate) || 1) * 20) / 20));
    state.karaoke.pitchShift = pitch;
    state.karaoke.tempoRate = tempo;

    for (const el of [karaokeAudio, karaokeVocal]) {
      if (!el) continue;
      el.preservesPitch = true;
      el.playbackRate = tempo;
    }

    if (state.karaoke.pitchNode && state.karaoke.playCtx) {
      state.karaoke.pitchNode.parameters
        .get('pitchRatio')
        ?.setValueAtTime(2 ** (pitch / 12), state.karaoke.playCtx.currentTime);
    }

    const pitchEl = $('#kr-pitch-val');
    if (pitchEl) pitchEl.textContent = formatPitchLabel(pitch);
    const tempoEl = $('#kr-tempo-val');
    if (tempoEl) tempoEl.textContent = formatTempoLabel(tempo);
  }

  function adjustPitch(delta) {
    state.karaoke.pitchShift = Math.max(-6.0, Math.min(6.0, Math.round((state.karaoke.pitchShift + delta) * 2) / 2));
    applyKeyAndTempo();
  }

  function adjustTempo(delta) {
    state.karaoke.tempoRate = Math.max(0.5, Math.min(2.0, Math.round((state.karaoke.tempoRate + delta) * 20) / 20));
    applyKeyAndTempo();
  }

  function isInterludeLine(line) {
    if (!line) return false;
    const scoreText = stripBracketTags(line.score_text ?? '');
    const text = stripBracketTags(line.text ?? '');
    return scoreText === '' && (text === '' || text.includes('간주'));
  }

  function findNextSingableLine(cur) {
    const lyrics = state.karaoke.lyrics;
    if (!lyrics.length) return null;

    if (cur < lyrics[0].start) {
      const first = lyrics.find((l) => !isInterludeLine(l)) || null;
      return first && first.start - cur > 0 ? first : null;
    }

    for (let i = 0; i < lyrics.length; i += 1) {
      const line = lyrics[i];
      if (cur >= line.start && cur <= line.end) {
        if (!isInterludeLine(line)) return null;
        for (let j = i + 1; j < lyrics.length; j += 1) {
          if (!isInterludeLine(lyrics[j]) && lyrics[j].start - cur > 0) {
            return lyrics[j];
          }
        }
        return null;
      }
      if (cur < line.start) {
        const target = !isInterludeLine(line)
          ? line
          : lyrics.slice(i + 1).find((l) => !isInterludeLine(l));
        if (target && target.start - cur > 0) return target;
        return null;
      }
    }
    return null;
  }

  function findNextSingableStart(cur) {
    const nextLine = findNextSingableLine(cur);
    return nextLine ? nextLine.start : null;
  }

  function getCountdownValue(cur, nextLine) {
    if (!nextLine || typeof nextLine.start !== 'number') return null;
    const remaining = nextLine.start - cur;
    if (remaining > 0 && remaining <= 3.0) {
      return Math.min(3, Math.max(1, Math.ceil(remaining)));
    }
    return null;
  }

  function renderCountdownHtml(count) {
    return `<span class="kr-countdown-big" role="status" aria-live="polite">${count}</span>`;
  }

  let skippingInterlude = false;

  function waitAudioSeeked(el, timeoutMs = 350) {
    return new Promise((resolve) => {
      if (!el || !el.seeking) {
        resolve();
        return;
      }
      let done = false;
      const finish = () => {
        if (done) return;
        done = true;
        el.removeEventListener('seeked', finish);
        clearTimeout(timer);
        resolve();
      };
      el.addEventListener('seeked', finish, { once: true });
      const timer = setTimeout(finish, timeoutMs);
    });
  }

  async function skipInterlude() {
    if (!state.karaoke.playing || state.view !== 'karaoke-room' || !karaokeAudio || skippingInterlude) return;
    const cur = karaokeAudio.currentTime;
    const nextStart = findNextSingableStart(cur);
    if (nextStart == null) {
      const active = state.karaoke.lyrics.find((l) => cur >= l.start && cur <= l.end);
      const dur = Number.isFinite(karaokeAudio.duration) ? karaokeAudio.duration : 0;
      if ((!active || isInterludeLine(active)) && dur - cur > 1.2) {
        finishKaraokeSing();
      }
      return;
    }

    const targetTime = Math.max(cur, Math.max(0, nextStart - 3.0));
    const skippedSongSec = targetTime - cur;
    if (skippedSongSec <= 0.15) return;

    skippingInterlude = true;
    try {
      const realSkippedSec = skippedSongSec / (state.karaoke.tempoRate || 1.0);
      const padSamples = Math.round(realSkippedSec * state.karaoke.sampleRate);
      if (padSamples > 0) {
        state.karaoke.chunks.push(new Float32Array(padSamples));
      }

      const hasVocal = Boolean(karaokeVocal && karaokeVocal.src && karaokeVocal.readyState >= 1);
      karaokeAudio.pause();
      if (hasVocal) karaokeVocal.pause();

      karaokeAudio.currentTime = targetTime;
      if (hasVocal) karaokeVocal.currentTime = targetTime;

      await Promise.all([
        waitAudioSeeked(karaokeAudio),
        hasVocal ? waitAudioSeeked(karaokeVocal) : Promise.resolve(),
      ]);

      if (!state.karaoke.playing || state.view !== 'karaoke-room') return;
      if (hasVocal && Math.abs(karaokeVocal.currentTime - karaokeAudio.currentTime) > 0.03) {
        karaokeVocal.currentTime = karaokeAudio.currentTime;
        await waitAudioSeeked(karaokeVocal, 180);
      }

      await Promise.all([
        karaokeAudio.play().catch(() => {}),
        hasVocal ? karaokeVocal.play().catch(() => {}) : Promise.resolve(),
      ]);
      updateKaraokeLyrics();
    } finally {
      skippingInterlude = false;
    }
  }

  function stopKaraokeRoom() {
    state.karaoke.playing = false;
    clearInterval(state.karaoke.timer);
    state.karaoke.timer = null;
    if (sweepRafId !== null) {
      cancelAnimationFrame(sweepRafId);
      sweepRafId = null;
    }
    if (karaokeAudio) karaokeAudio.pause();
    if (karaokeVocal) karaokeVocal.pause();
    closeMic();
    if (karaokeAudio) karaokeAudio.onended = null;
  }

  function stopPreviewAudio() {
    clearInterval(state.karaoke.previewTimer);
    state.karaoke.previewTimer = null;
    if (state.karaoke.previewing) {
      if (karaokeAudio) {
        karaokeAudio.pause();
        karaokeAudio.currentTime = 0;
      }
      state.karaoke.previewing = null;
      if (state.view === 'karaoke') renderKaraokeSongGrid();
    }
  }

  function pauseKaraokeReplay() {
    replayVersion++;
    state.karaoke.replay.playing = false;
    $('#kr-rep-inst')?.pause();
    $('#kr-rep-vocal')?.pause();
    $('#kr-rep-user')?.pause();
  }

  function syncFullscreenButton() {
    const btn = $('#kr-fullscreen');
    if (!btn) return;
    const isFs = Boolean(document.fullscreenElement);
    btn.textContent = isFs ? '✕ 전체화면 종료' : '⛶ 전체화면';
    btn.title = isFs ? '전체화면 나가기 (Esc)' : '전체화면 전환';
  }

  function toggleKaraokeFullscreen() {
    const shell = $('.kr-room-shell');
    if (!shell) return;
    if (document.fullscreenElement) {
      document.exitFullscreen?.().catch(() => {});
    } else if (shell.requestFullscreen) {
      shell.requestFullscreen().catch(() => {});
    }
  }

  document.addEventListener('fullscreenchange', syncFullscreenButton);

  registerViewCleanup(() => {
    if (document.fullscreenElement) {
      document.exitFullscreen?.().catch(() => {});
    }
    roomVersion++;
    scoreRequest?.abort();
    state.karaoke.scoring = false;
    stopKaraokeRoom();
    clearPreloadedTrack();
    if (micCheckUrl) URL.revokeObjectURL(micCheckUrl);
    micCheckUrl = null;
    const checkAudio = $('#kr-mic-audio');
    if (checkAudio) checkAudio.pause();
    for (const source of replaySources.values()) source.disconnect();
    replaySources.clear();
    stopPreviewAudio();
    pauseKaraokeReplay();
  });

  function updatePreviewProgress() {
    if (!state.karaoke.previewing || !karaokeAudio) return;
    const bar = $('#kr-preview-bar');
    const timeEl = $('#kr-preview-time');
    const cur = karaokeAudio.currentTime || 0;
    const dur = Number.isFinite(karaokeAudio.duration) ? karaokeAudio.duration : 0;
    if (bar && dur > 0) bar.style.width = `${Math.min(100, (cur / dur) * 100)}%`;
    if (timeEl) timeEl.textContent = `${formatTime(cur)} / ${formatTime(dur)}`;
  }

  function seekPreviewAudio(event, seekEl) {
    if (event) event.stopPropagation();
    if (!karaokeAudio) return;
    const dur = karaokeAudio.duration;
    if (!Number.isFinite(dur) || dur <= 0) return;
    const rect = seekEl.getBoundingClientRect();
    const ratio = Math.max(0, Math.min(1, ((event?.clientX ?? rect.left) - rect.left) / (rect.width || 1)));
    karaokeAudio.currentTime = dur * ratio;
    updatePreviewProgress();
  }

  async function togglePreviewSong(songName) {
    if (state.karaoke.previewing === songName) {
      stopPreviewAudio();
      return;
    }
    stopPreviewAudio();
    state.karaoke.previewing = songName;
    renderKaraokeSongGrid();
    try {
      if (state.karaoke.pitchNode && state.karaoke.playCtx) {
        state.karaoke.pitchNode.parameters.get('pitchRatio')?.setValueAtTime(1.0, state.karaoke.playCtx.currentTime);
      }
      karaokeAudio.playbackRate = 1.0;
      karaokeAudio.src = `/api/karaoke/songs/${encodeURIComponent(songName)}/preview`;
      karaokeAudio.onloadedmetadata = () => updatePreviewProgress();
      karaokeAudio.onended = () => stopPreviewAudio();
      if (state.karaoke.playCtx?.state === 'suspended') await state.karaoke.playCtx.resume();
      await karaokeAudio.play();
      state.karaoke.previewTimer = setInterval(updatePreviewProgress, 150);
    } catch {
      stopPreviewAudio();
      toast('미리듣기를 재생하지 못했습니다.');
    }
  }

  let sweepRafId = null;

  function renderSweepLineHtml(line) {
    if (!line) return '';
    if (Array.isArray(line.words) && line.words.length) {
      return line.words
        .map((w, idx) => {
          const sep = idx < line.words.length - 1 && !/[가-힣ㄱ-ㅎㅏ-ㅣ]$/.test(w.word) ? ' ' : '';
          return `<span class="kr-word" data-start="${w.start}" data-end="${w.end}">${esc(w.word)}</span>${sep}`;
        })
        .join('');
    }
    return formatLyricText(line.text);
  }

  function updateWordSweepProgress(cur) {
    const scope = $('#kr-lyric-stage');
    if (!scope || scope.hidden) return;
    const words = scope.querySelectorAll('.kr-line.is-active .kr-word');
    if (!words.length) return;
    for (const el of words) {
      const ws = Number(el.dataset.start);
      const we = Number(el.dataset.end);
      let pct = 0;
      if (cur >= we) pct = 100;
      else if (cur > ws) pct = Math.min(100, Math.max(0, ((cur - ws) / Math.max(0.05, we - ws)) * 100));
      el.style.setProperty('--p', `${pct.toFixed(1)}%`);
    }
  }

  function startSweepLoop() {
    if (sweepRafId !== null) cancelAnimationFrame(sweepRafId);
    const tick = () => {
      if (!state.karaoke.playing || state.karaoke.scoring || state.view !== 'karaoke-room' || !karaokeAudio) {
        sweepRafId = null;
        return;
      }
      updateWordSweepProgress(karaokeAudio.currentTime);
      sweepRafId = requestAnimationFrame(tick);
    };
    sweepRafId = requestAnimationFrame(tick);
  }

  function formatLyricText(raw) {
    const cleaned = stripBracketTags(raw);
    if (!cleaned) return '';
    return esc(cleaned).replace(/(\([^)]*\)|（[^）]*）)/g, '<span class="kr-chorus">$1</span>');
  }

  function karaokeLobby() {
    stopDanceStage();
    changeView('karaoke');
    const current = state.karaoke.songs.find((s) => s.name === state.karaoke.selected) || null;
    const currentMeta = current ? parseSongMeta(current.name) : null;

    $('#app').innerHTML = `
      <div class="intro">
        <div>
          <span class="eyebrow">KARAOKE LOUNGE · YOUR STAGE</span>
          <h1>오늘의 노래방, 너의 것.</h1>
          <p>좋아하는 노래를 고르고, 나만의 리듬을 시작해 보세요.</p>
        </div>
        <button class="text-button" data-action="karaoke-refresh">목록 새로고침 ↻</button>
      </div>

      <div class="kr-lobby">
        <section aria-label="전처리된 노래 목록">
          <div class="kr-toolbar">
            <input
              type="search"
              id="k-search-input"
              class="kr-search-input"
              placeholder="곡 제목 또는 가수 검색..."
              value="${esc(state.karaoke.search)}"
              aria-label="곡 찾기 검색"
            >
            <div class="kr-sort-group">
              <select id="k-sort-by" class="kr-select" aria-label="정렬 기준">
                <option value="added" ${state.karaoke.sortBy === 'added' ? 'selected' : ''}>추가 순서</option>
                <option value="title" ${state.karaoke.sortBy === 'title' ? 'selected' : ''}>곡 제목</option>
                <option value="artist" ${state.karaoke.sortBy === 'artist' ? 'selected' : ''}>가수</option>
              </select>
              <button type="button" class="button secondary small" id="k-sort-dir" data-action="karaoke-sort-dir">
                ${state.karaoke.sortDir === 'asc' ? '오름차순 ↑' : '내림차순 ↓'}
              </button>
            </div>
          </div>

          <div id="karaoke-song-grid" class="kr-song-grid">
            <div class="empty-data">
              <strong>곡 목록을 불러오는 중...</strong>
              <p>잠시만 기다려 주세요.</p>
            </div>
          </div>
        </section>

        <div style="display:flex; flex-direction:column; gap:18px;">
          <aside class="session-panel" aria-label="선택한 노래 정보">
            <div class="session-top">
              <span class="micro-label">SELECTED TRACK</span>
              <span class="mini-wave"><i></i><i></i><i></i><i></i></span>
            </div>
            <div class="track-selected" style="margin-bottom:16px;">
              <span class="mini-cover cyan" id="k-side-cover" style="overflow:hidden;">${currentMeta && state.karaoke.songs.find((s) => s.name === currentMeta.name)?.has_cover ? `<img src="/api/karaoke/songs/${encodeURIComponent(currentMeta.name)}/cover" alt="" style="width:100%;height:100%;object-fit:cover;display:block;">` : '♪'}</span>
              <div style="min-width:0;">
                <h3 id="k-side-title" style="overflow:hidden;text-overflow:ellipsis;white-space:nowrap;">
                  ${currentMeta ? esc(currentMeta.title) : '곡을 선택하세요'}
                </h3>
                <p id="k-side-meta" style="overflow:hidden;text-overflow:ellipsis;white-space:nowrap;">
                  ${currentMeta ? esc(currentMeta.artist || '반주 준비됨') : '왼쪽 목록에서 곡을 눌러주세요'}
                </p>
              </div>
            </div>
            <hr>
            <p class="position-note">이어폰이나 헤드셋을 착용하면 반주 소리가 마이크에 섞이지 않아 더 정확하게 채점됩니다.</p>
            <div style="display:flex; flex-direction:column; gap:8px;">
              <button type="button" class="button primary full" id="k-enter-room" data-action="karaoke-enter" ${current ? '' : 'disabled'}>
                노래방 입장 ↗
              </button>
              <button type="button" class="button ghost small full" id="k-edit-lyrics-lobby" data-action="karaoke-edit-lyrics" ${current ? '' : 'disabled'}>
                ✎ 가사 · 싱크 편집
              </button>
              <button type="button" class="button ghost small full" id="k-stt-settings-btn" data-action="karaoke-stt-settings">
                ⚙ 음성 인식 · AI 모델 설정
              </button>
              <p id="k-stt-summary" class="position-note" style="margin:2px 0 0; font-size:11px; color:var(--cyan);">음성 인식 모델 확인 중...</p>
            </div>
          </aside>

          <aside class="session-panel" aria-label="노래 전처리">
            <div class="session-top">
              <span class="micro-label">PREPROCESS TRACK</span>
              <span class="status-pill" id="k-prep-badge">MR · 가사 분리</span>
            </div>
            <h3 style="font-size:16px; margin-bottom:6px;">노래 전처리</h3>
            <p class="position-note" style="margin-top:0;">음원 파일을 올리면 보컬·반주를 분리하고 가사 싱크를 맞춰 목록에 등록합니다.</p>
            <div style="display:flex; flex-direction:column; gap:8px; margin-bottom:12px;">
              <label class="button secondary small full" style="justify-content:space-between;">
                <span id="k-prep-audio-label" style="overflow:hidden;text-overflow:ellipsis;white-space:nowrap;">음원 선택 (MP3 · WAV · M4A)</span>
                <span>↗</span>
                <input type="file" id="k-prep-audio" accept=".mp3,.wav,.flac,.m4a,.ogg,audio/*" hidden>
              </label>
              <label class="button ghost small full" style="justify-content:space-between;">
                <span id="k-prep-lyric-label" style="overflow:hidden;text-overflow:ellipsis;white-space:nowrap;">가사 파일 선택 (선택 · LRC / TXT)</span>
                <span>＋</span>
                <input type="file" id="k-prep-lyric" accept=".lrc,.txt,text/plain" hidden>
              </label>
            </div>

            <div id="k-prep-progress-wrap" hidden style="margin-bottom:12px;">
              <div style="display:flex; justify-content:space-between; font-size:11px; color:var(--lime); font-weight:700; margin-bottom:5px;">
                <span id="k-prep-stage">준비 중...</span>
                <span id="k-prep-pct">0%</span>
              </div>
              <div class="kr-gauge"><i id="k-prep-bar" style="width:0%;"></i></div>
              <div style="display:flex; justify-content:space-between; font-size:10px; color:var(--muted); margin-top:5px;">
                <span id="k-prep-elapsed">경과 00:00</span>
                <span id="k-prep-remain">예상 남은 시간 계산 중</span>
              </div>
            </div>

            <label class="kr-prep-check">
              <input type="checkbox" id="k-prep-precision">
              <span>정밀 동기화 (단어별 싱크 · 지원 API / AI 정렬)</span>
            </label>
            <p id="k-prep-status" class="position-note" style="margin:0 0 12px; color:var(--cyan);">기본은 LRC·내장 가사를 사용하며, 없으면 LRCLIB·KuGou에서 자동 조회합니다.</p>
            <button type="button" class="button primary full" id="k-prep-submit" data-action="karaoke-prepare">
              ⚡ 노래 전처리 실행
            </button>
          </aside>
        </div>
      </div>
    `;
    bindKaraokeLobbyControls();
    fetchKaraokeSongs();
    refreshSttSummary();
  }

  function bindKaraokeLobbyControls() {
    const searchInput = $('#k-search-input');
    const sortBySelect = $('#k-sort-by');
    if (searchInput) {
      searchInput.oninput = () => {
        state.karaoke.search = searchInput.value;
        renderKaraokeSongGrid();
      };
    }
    if (sortBySelect) {
      sortBySelect.onchange = () => {
        state.karaoke.sortBy = sortBySelect.value;
        renderKaraokeSongGrid();
      };
    }

    const audioInput = $('#k-prep-audio');
    const lyricInput = $('#k-prep-lyric');
    if (audioInput) {
      audioInput.onchange = () => {
        const file = audioInput.files?.[0];
        $('#k-prep-audio-label').textContent = file ? file.name : '음원 선택 (MP3 · WAV · M4A)';
      };
    }
    if (lyricInput) {
      lyricInput.onchange = () => {
        const file = lyricInput.files?.[0];
        $('#k-prep-lyric-label').textContent = file ? file.name : '가사 파일 선택 (선택 · LRC / TXT)';
      };
    }
  }

  function getFilteredSortedSongs() {
    const query = state.karaoke.search.trim().toLowerCase();
    const { sortBy, sortDir } = state.karaoke;
    const dir = sortDir === 'asc' ? 1 : -1;

    const list = state.karaoke.songs
      .map((song, idx) => ({ ...song, _idx: idx, ...parseSongMeta(song.name) }))
      .filter((item) => !query || item.name.toLowerCase().includes(query));

    list.sort((a, b) => {
      if (sortBy === 'title') return a.title.localeCompare(b.title, 'ko') * dir;
      if (sortBy === 'artist') {
        const aKey = a.artist || '\uffff';
        const bKey = b.artist || '\uffff';
        const cmp = aKey.localeCompare(bKey, 'ko');
        return (cmp !== 0 ? cmp : a.title.localeCompare(b.title, 'ko')) * dir;
      }
      const timeDiff = (a.added_at ?? a._idx) - (b.added_at ?? b._idx);
      return (timeDiff !== 0 ? timeDiff : a._idx - b._idx) * dir;
    });

    return list;
  }

  function renderKaraokeSongGrid() {
    const grid = $('#karaoke-song-grid');
    if (!grid) return;

    if (!state.karaoke.songs.length) {
      grid.innerHTML = `<div class="empty-data"><strong>등록된 노래가 없습니다.</strong><p>오른쪽 노래 전처리 블록에서 음원을 등록하거나 새로고침을 눌러주세요.</p></div>`;
      syncKaraokeSelectionUI();
      return;
    }

    const filtered = getFilteredSortedSongs();
    if (!filtered.length) {
      grid.innerHTML = `<div class="empty-data"><strong>검색 결과가 없습니다.</strong><p>다른 검색어를 입력해 보세요.</p></div>`;
      return;
    }

    grid.innerHTML = filtered
      .map((song) => {
        const isSelected = state.karaoke.selected === song.name;
        const isPreviewing = state.karaoke.previewing === song.name;
        return `
          <div
            class="kr-song-card ${isSelected ? 'selected' : ''}"
            role="button"
            tabindex="0"
            data-action="karaoke-pick"
            data-value="${esc(song.name)}"
          >
            <div class="kr-song-row">
              ${song.has_cover ? `<img class="kr-song-cover" src="/api/karaoke/songs/${encodeURIComponent(song.name)}/cover" alt="" loading="lazy">` : `<span class="kr-song-cover-fallback" aria-hidden="true">♪</span>`}
              <div class="kr-song-info">
                <div class="kr-song-title">${esc(song.title)}</div>
                ${(song.artist || Number.isFinite(song.duration)) ? `<div class="kr-song-artist">${esc(song.artist || '')}${song.artist && Number.isFinite(song.duration) ? ' · ' : ''}${Number.isFinite(song.duration) ? formatTime(song.duration) : ''}</div>` : ''}
              </div>
              <button
                type="button"
                class="kr-preview-btn ${isPreviewing ? 'playing' : ''}"
                data-action="karaoke-preview"
                data-value="${esc(song.name)}"
              >${isPreviewing ? '■ 정지' : '▶ 듣기'}</button>
            </div>
            ${
              isPreviewing
                ? `
              <div class="kr-preview-bar-wrap" data-action="karaoke-preview-seek">
                <div class="kr-preview-seek"><i id="kr-preview-bar"></i></div>
                <span class="kr-preview-time" id="kr-preview-time">00:00 / 00:00</span>
              </div>
            `
                : ''
            }
          </div>
        `;
      })
      .join('');

    if (state.karaoke.previewing) updatePreviewProgress();
    syncKaraokeSelectionUI();
  }

  async function submitKaraokePrepare() {
    const audioFile = $('#k-prep-audio')?.files?.[0];
    const lyricFile = $('#k-prep-lyric')?.files?.[0];
    if (!audioFile) {
      toast('전처리할 음원 파일을 먼저 선택해 주세요.');
      return;
    }
    const btn = $('#k-prep-submit');
    const statusEl = $('#k-prep-status');
    const wrapEl = $('#k-prep-progress-wrap');
    if (btn.disabled) return;

    btn.disabled = true;
    btn.textContent = '⏳ 전처리 진행 중...';
    if (wrapEl) wrapEl.hidden = false;
    if (statusEl) statusEl.textContent = '음원 업로드 및 AI 모델 준비 중...';

    try {
      const fd = new FormData();
      fd.append('audio_file', audioFile);
      if (lyricFile) fd.append('lyric_file', lyricFile);
      fd.append('precision_sync', $('#k-prep-precision')?.checked ? '1' : '0');

      const res = await fetch('/api/karaoke/prepare', { method: 'POST', body: fd });
      const startData = await res.json();
      if (!res.ok) throw new Error(startData.detail || '노래 전처리 시작에 실패했습니다.');

      while (true) {
        await new Promise((r) => setTimeout(r, 500));
        const stRes = await fetch('/api/karaoke/prepare/status');
        const st = await stRes.json();

        if ($('#k-prep-stage')) $('#k-prep-stage').textContent = st.stage || '처리 중';
        if ($('#k-prep-pct')) $('#k-prep-pct').textContent = `${st.percent ?? 0}%`;
        if ($('#k-prep-bar')) $('#k-prep-bar').style.width = `${st.percent ?? 0}%`;
        if ($('#k-prep-elapsed')) $('#k-prep-elapsed').textContent = `경과 ${st.wall_elapsed || st.elapsed || '00:00'}`;
        if ($('#k-prep-remain')) {
          $('#k-prep-remain').textContent =
            st.remaining && st.remaining !== '?' ? `남은 시간 약 ${st.remaining}` : '남은 시간 계산 중';
        }
        if (statusEl) statusEl.textContent = `'${st.song_name}' 처리 중입니다...`;

        if (!st.running) {
          if (st.error) throw new Error(st.error);
          if (st.done) {
            state.karaoke.selected = st.song_name;
            toast(`'${st.song_name}' 전처리 완료!`);
            karaokeLobby();
            return;
          }
          break;
        }
      }
    } catch (err) {
      toast(err.message);
      if (statusEl) statusEl.textContent = `오류: ${err.message}`;
    } finally {
      if (btn) {
        btn.disabled = false;
        btn.textContent = '⚡ 노래 전처리 실행';
      }
    }
  }

  async function fetchKaraokeSongs() {
    const grid = $('#karaoke-song-grid');
    if (!grid) return;
    try {
      const res = await fetch('/api/karaoke/songs');
      const data = await res.json();
      const songs = data.songs || [];
      state.karaoke.songs = songs;
      if (state.karaoke.selected && !songs.some((s) => s.name === state.karaoke.selected)) state.karaoke.selected = null;
      renderKaraokeSongGrid();
    } catch (err) {
      grid.innerHTML = `<div class="empty-data"><strong>노래 목록을 불러오지 못했습니다.</strong><p>${esc(err.message)}</p></div>`;
    }
  }

  function syncKaraokeSelectionUI() {
    const song = state.karaoke.songs.find((s) => s.name === state.karaoke.selected) || null;
    const meta = song ? parseSongMeta(song.name) : null;
    document
      .querySelectorAll('.kr-song-card')
      .forEach((el) => el.classList.toggle('selected', Boolean(song && el.dataset.value === song.name)));
    const coverEl = $('#k-side-cover');
    if (coverEl) {
      coverEl.innerHTML = song?.has_cover
        ? `<img src="/api/karaoke/songs/${encodeURIComponent(song.name)}/cover" alt="" style="width:100%;height:100%;object-fit:cover;display:block;">`
        : '♪';
    }
    if ($('#k-side-title')) $('#k-side-title').textContent = meta ? meta.title : '곡을 선택하세요';
    if ($('#k-side-meta')) $('#k-side-meta').textContent = meta ? meta.artist || '반주 준비됨' : '왼쪽 목록에서 곡을 눌러주세요';
    if ($('#k-enter-room')) $('#k-enter-room').disabled = !song;
    if ($('#k-edit-lyrics-lobby')) $('#k-edit-lyrics-lobby').disabled = !song;
  }

  function pickKaraokeTrack(name) {
    state.karaoke.selected = name;
    syncKaraokeSelectionUI();
  }


  function ensureLyricsEditorDialog() {
    let dlg = $('#karaoke-lyrics-editor-dialog');
    if (dlg) return dlg;
    dlg = document.createElement('dialog');
    dlg.id = 'karaoke-lyrics-editor-dialog';
    dlg.className = 'kr-editor-dialog';
    dlg.setAttribute('aria-labelledby', 'kr-editor-title');
    dlg.innerHTML = `
      <div class="kr-editor-head">
        <div>
          <span class="micro-label">LYRICS &amp; SYNC EDITOR</span>
          <h3 id="kr-editor-title" style="margin:2px 0 0; font-size:16px;">가사 · 싱크 편집</h3>
        </div>
        <div class="kr-editor-toolbar">
          <span style="font-size:11px; color:var(--muted);">전체 싱크 이동:</span>
          <button type="button" class="button ghost small" data-shift="-0.5">-0.5초</button>
          <button type="button" class="button ghost small" data-shift="-0.1">-0.1초</button>
          <button type="button" class="button ghost small" data-shift="0.1">+0.1초</button>
          <button type="button" class="button ghost small" data-shift="0.5">+0.5초</button>
          <button type="button" class="button secondary small" id="kr-edit-add">+ 행 추가</button>
        </div>
      </div>
      <div class="kr-editor-body">
        <table class="kr-editor-table">
          <thead>
            <tr>
              <th style="width:36px;">#</th>
              <th style="width:92px;">시작(초)</th>
              <th style="width:92px;">종료(초)</th>
              <th>화면 가사</th>
              <th>채점 가사 (비우면 간주)</th>
              <th style="width:108px;">작업</th>
            </tr>
          </thead>
          <tbody id="kr-edit-tbody"></tbody>
        </table>
      </div>
      <div class="kr-editor-foot">
        <span id="kr-edit-status" style="font-size:11px; color:var(--muted);">수정 후 저장하면 바로 노래방과 채점에 반영됩니다.</span>
        <div style="display:flex; gap:8px;">
          <button type="button" class="button ghost small" id="kr-edit-cancel">취소</button>
          <button type="button" class="button primary small" id="kr-edit-save">저장하기</button>
        </div>
      </div>
    `;
    document.body.appendChild(dlg);
    return dlg;
  }

  async function openLyricsEditor() {
    if (state.karaoke.playing || state.karaoke.scoring) {
      toast('노래 재생·채점 중에는 편집할 수 없습니다.');
      return;
    }
    const songName = state.karaoke.selected;
    if (!songName) {
      toast('먼저 곡을 선택해 주세요.');
      return;
    }
    const dlg = ensureLyricsEditorDialog();
    $('#kr-editor-title').textContent = `${songName} · 가사 · 싱크 편집`;
    const tbody = $('#kr-edit-tbody');
    const statusEl = $('#kr-edit-status');
    tbody.innerHTML = '<tr><td colspan="6" style="text-align:center; padding:24px; color:var(--muted);">불러오는 중...</td></tr>';
    dlg.showModal();

    let rows = [];
    try {
      const res = await fetch(`/api/karaoke/songs/${encodeURIComponent(songName)}/lyrics`, { cache: 'no-store' });
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || '가사를 불러오지 못했습니다.');
      rows = (data.lyrics || []).map((item) => ({ ...item }));
    } catch (err) {
      tbody.innerHTML = `<tr><td colspan="6" style="text-align:center; padding:24px; color:var(--pink);">${esc(err.message)}</td></tr>`;
      return;
    }

    const renderRows = () => {
      tbody.innerHTML = rows
        .map(
          (r, idx) => `
          <tr data-idx="${idx}">
            <td class="kr-ed-idx">${idx + 1}</td>
            <td><input type="number" step="0.01" min="0" class="kr-ed-start" value="${Number(r.start ?? 0).toFixed(3)}"></td>
            <td><input type="number" step="0.01" min="0" class="kr-ed-end" value="${Number(r.end ?? 0).toFixed(3)}"></td>
            <td><input type="text" class="kr-ed-text" value="${esc(r.text ?? '')}"></td>
            <td><input type="text" class="kr-ed-score" value="${esc(r.score_text ?? '')}" placeholder="비우면 간주 중"></td>
            <td class="kr-ed-actions">
              <button type="button" class="kr-ed-btn" data-ed-action="interlude" title="간주 구간으로 설정">간주</button>
              <button type="button" class="kr-ed-btn is-del" data-ed-action="delete">삭제</button>
            </td>
          </tr>
        `
        )
        .join('');
    };

    const syncRowsFromDom = () => {
      const trs = Array.from(tbody.querySelectorAll('tr[data-idx]'));
      trs.forEach((tr) => {
        const idx = Number(tr.dataset.idx);
        const r = rows[idx];
        if (!r) return;
        const newStart = Math.max(0, Number(tr.querySelector('.kr-ed-start')?.value ?? r.start) || 0);
        const newEnd = Math.max(newStart, Number(tr.querySelector('.kr-ed-end')?.value ?? r.end) || newStart);
        const newText = String(tr.querySelector('.kr-ed-text')?.value ?? '').trim();
        const newScore = String(tr.querySelector('.kr-ed-score')?.value ?? '').trim();
        const delta = newStart - Number(r.start || 0);
        if (newText !== String(r.text || '').trim()) {
          delete r.words;
        } else if (Array.isArray(r.words) && Math.abs(delta) > 1e-4) {
          r.words = r.words.map((w) => ({
            ...w,
            start: Math.max(0, Number((Number(w.start) + delta).toFixed(3))),
            end: Math.max(0, Number((Number(w.end) + delta).toFixed(3))),
          }));
        }
        r.start = Number(newStart.toFixed(3));
        r.end = Number(newEnd.toFixed(3));
        r.text = newText || '간주 중';
        r.score_text = newScore;
      });
    };

    renderRows();

    dlg.querySelectorAll('[data-shift]').forEach((btn) => {
      btn.onclick = () => {
        syncRowsFromDom();
        const delta = Number(btn.dataset.shift || 0);
        rows.forEach((r) => {
          r.start = Number(Math.max(0, Number(r.start || 0) + delta).toFixed(3));
          r.end = Number(Math.max(r.start, Number(r.end || 0) + delta).toFixed(3));
          if (Array.isArray(r.words)) {
            r.words = r.words.map((w) => ({
              ...w,
              start: Number(Math.max(0, Number(w.start || 0) + delta).toFixed(3)),
              end: Number(Math.max(0, Number(w.end || 0) + delta).toFixed(3)),
            }));
          }
        });
        renderRows();
        if (statusEl) statusEl.textContent = `전체 싱크를 ${delta > 0 ? '+' : ''}${delta}초 이동했습니다. 저장하기를 눌러 반영하세요.`;
      };
    });

    $('#kr-edit-add').onclick = () => {
      syncRowsFromDom();
      const last = rows[rows.length - 1];
      const st = last ? Number(last.end || 0) : 0;
      rows.push({ start: st, end: Number((st + 3).toFixed(3)), text: '', score_text: '' });
      renderRows();
      tbody.lastElementChild?.scrollIntoView({ block: 'nearest' });
    };

    tbody.onclick = (e) => {
      const btn = e.target.closest('button[data-ed-action]');
      if (!btn) return;
      const tr = btn.closest('tr[data-idx]');
      if (!tr) return;
      syncRowsFromDom();
      const idx = Number(tr.dataset.idx);
      if (btn.dataset.edAction === 'delete') {
        rows.splice(idx, 1);
      } else if (btn.dataset.edAction === 'interlude') {
        rows[idx].text = '간주 중';
        rows[idx].score_text = '';
        delete rows[idx].words;
      }
      renderRows();
    };

    $('#kr-edit-cancel').onclick = () => dlg.close();
    $('#kr-edit-save').onclick = async () => {
      syncRowsFromDom();
      const saveBtn = $('#kr-edit-save');
      saveBtn.disabled = true;
      saveBtn.textContent = '저장 중...';
      try {
        const res = await fetch(`/api/karaoke/songs/${encodeURIComponent(songName)}/lyrics`, {
          method: 'PUT',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ lyrics: rows }),
        });
        const data = await res.json();
        if (!res.ok) throw new Error(data.detail || '가사 저장에 실패했습니다.');
        if (state.karaoke.selected === songName) {
          state.karaoke.lyrics = normalizeLyrics(data.lyrics || []);
          const guide = $('#kr-lyric-guide');
          if (state.view === 'karaoke-room' && !state.karaoke.playing && guide) {
            guide.textContent = `수정된 가사(${state.karaoke.lyrics.length}소절)가 적용되었습니다.`;
          }
        }
        toast('가사 및 싱크를 저장했습니다.');
        dlg.close();
      } catch (err) {
        toast(err.message);
        if (statusEl) statusEl.textContent = `오류: ${err.message}`;
      } finally {
        saveBtn.disabled = false;
        saveBtn.textContent = '저장하기';
      }
    };
  }

  function formatSttSummary(data) {
    if (!data) return '음성 인식: 로컬 Faster-Whisper';
    const langMap = { auto: '자동', ko: '한국어', en: '영어', ja: '일본어', zh: '중국어' };
    const langLabel = langMap[data.language] || data.language;
    if (data.provider === 'openai') return `현재: OpenAI (${data.openai_model}) · ${langLabel}`;
    if (data.provider === 'gemini') return `현재: Google AI (${data.gemini_model}) · ${langLabel}`;
    return `현재: 로컬 (${data.local_model}) · ${langLabel}`;
  }

  async function refreshSttSummary() {
    const el = $('#k-stt-summary');
    if (!el) return;
    try {
      const res = await fetch('/api/karaoke/stt-settings', { cache: 'no-store' });
      if (!res.ok) return;
      const data = await res.json();
      el.textContent = formatSttSummary(data);
    } catch {}
  }

  async function openSttSettingsModal() {
    let data;
    try {
      const res = await fetch('/api/karaoke/stt-settings', { cache: 'no-store' });
      data = await res.json();
      if (!res.ok) throw new Error(data.detail || '설정을 불러오지 못했습니다.');
    } catch (err) {
      toast(err.message);
      return;
    }

    const old = document.getElementById('kr-stt-modal');
    if (old) old.remove();

    const dlg = document.createElement('dialog');
    dlg.id = 'kr-stt-modal';
    dlg.className = 'kr-stt-modal';

    let selectedProvider = data.provider || 'local';
    let selectedModels = {
      local: data.local_model || data.recommended_local_model || 'small',
      openai: data.openai_model || 'gpt-4o-transcribe',
      gemini: data.gemini_model || 'gemini-2.5-flash',
    };
    let selectedLang = data.language || 'auto';
    let clearOpenAi = false;
    let clearGemini = false;

    const providerCards = Object.entries(data.providers || {}).map(([id, info]) => `
      <button type="button" class="kr-stt-card ${selectedProvider === id ? 'is-active' : ''}" data-provider="${esc(id)}">
        <strong>${esc(info.label)}</strong>
        <span>${esc(info.sub || '')}</span>
      </button>
    `).join('');

    const langPills = (data.languages || []).map((item) => `
      <button type="button" class="kr-stt-pill ${selectedLang === item.id ? 'is-active' : ''}" data-lang="${esc(item.id)}">
        ${esc(item.label)}
      </button>
    `).join('');

    dlg.innerHTML = `
      <div class="kr-stt-head">
        <div>
          <span class="micro-label">SPEECH &amp; AI SETTINGS</span>
          <h3 style="margin:3px 0 0; font-size:18px;">음성 인식 · AI 모델 설정</h3>
        </div>
        <button type="button" class="button ghost small" id="kr-stt-close" aria-label="닫기">✕ 닫기</button>
      </div>

      <div class="kr-stt-section">
        <span class="kr-stt-label">음성 인식 엔진</span>
        <div class="kr-stt-cards" id="kr-stt-providers">${providerCards}</div>
      </div>

      <div class="kr-stt-section">
        <span class="kr-stt-label">사용 모델</span>
        <div class="kr-stt-models" id="kr-stt-models"></div>
        <p id="kr-stt-rec-hint" class="position-note" style="margin:8px 0 0; font-size:11px; color:var(--cyan);"></p>
      </div>

      <div class="kr-stt-section">
        <span class="kr-stt-label">인식 언어</span>
        <div class="kr-stt-pills" id="kr-stt-langs">${langPills}</div>
      </div>

      <div class="kr-stt-section" id="kr-stt-key-wrap" hidden>
        <label for="kr-stt-apikey" id="kr-stt-key-label" class="kr-stt-label">API 키</label>
        <div style="display:flex; gap:8px; align-items:center;">
          <input type="password" id="kr-stt-apikey" class="kr-stt-input" placeholder="새 API 키 입력 (기존 키 유지 시 비워두세요)">
          <button type="button" class="button ghost small" id="kr-stt-clear-key" hidden style="white-space:nowrap;">키 삭제</button>
        </div>
        <p id="kr-stt-key-status" class="position-note" style="margin:6px 0 0; font-size:11px;"></p>
      </div>

      <div class="kr-stt-foot">
        <span id="kr-stt-status" style="font-size:12px; color:var(--muted);"></span>
        <div style="display:flex; gap:8px;">
          <button type="button" class="button ghost small" id="kr-stt-cancel">취소</button>
          <button type="button" class="button primary small" id="kr-stt-save">저장하기</button>
        </div>
      </div>
    `;

    document.body.appendChild(dlg);
    dlg.showModal();
    dlg.addEventListener('close', () => dlg.remove());

    const modelsBox = dlg.querySelector('#kr-stt-models');
    const recHint = dlg.querySelector('#kr-stt-rec-hint');
    const keyWrap = dlg.querySelector('#kr-stt-key-wrap');
    const keyLabel = dlg.querySelector('#kr-stt-key-label');
    const keyInput = dlg.querySelector('#kr-stt-apikey');
    const keyClearBtn = dlg.querySelector('#kr-stt-clear-key');
    const keyStatus = dlg.querySelector('#kr-stt-key-status');
    const statusEl = dlg.querySelector('#kr-stt-status');
    const saveBtn = dlg.querySelector('#kr-stt-save');

    function renderModels() {
      const models = (data.providers[selectedProvider] && data.providers[selectedProvider].models) || [];
      const curModel = selectedModels[selectedProvider];
      modelsBox.innerHTML = models.map((m) => `
        <button type="button" class="kr-stt-model-btn ${curModel === m.id ? 'is-active' : ''}" data-model="${esc(m.id)}">
          <div class="kr-stt-model-top">
            <strong>${esc(m.label)}</strong>
            ${m.recommended ? '<span class="kr-stt-rec">추천</span>' : ''}
          </div>
          <span class="kr-stt-model-desc">${esc(m.desc || '')}</span>
        </button>
      `).join('');

      modelsBox.querySelectorAll('[data-model]').forEach((btn) => {
        btn.onclick = () => {
          selectedModels[selectedProvider] = btn.dataset.model;
          renderModels();
        };
      });

      const hw = data.hardware || {};
      if (selectedProvider === 'local') {
        const rec = data.recommended_local_model || hw.recommended_local_model || 'small';
        const reason = hw.recommended_reason ? `${hw.recommended_reason} → ` : '';
        recHint.textContent = `${reason}${rec} 모델을 추천합니다.`;
        keyWrap.hidden = true;
      } else if (selectedProvider === 'openai') {
        keyWrap.hidden = false;
        keyLabel.textContent = 'OpenAI API 키';
        recHint.textContent = '추천: gpt-4o-transcribe';
        keyClearBtn.hidden = !data.has_openai_key || clearOpenAi;
        keyStatus.textContent = (!clearOpenAi && data.has_openai_key)
          ? `저장된 키: ${data.openai_key_masked} (유지하려면 입력란을 비워두세요)`
          : 'OpenAI Platform(platform.openai.com)에서 발급한 API 키를 입력하세요.';
      } else {
        keyWrap.hidden = false;
        keyLabel.textContent = 'Google AI Studio (Gemini) API 키';
        recHint.textContent = '추천: gemini-2.5-flash';
        keyClearBtn.hidden = !data.has_gemini_key || clearGemini;
        keyStatus.textContent = (!clearGemini && data.has_gemini_key)
          ? `저장된 키: ${data.gemini_key_masked} (유지하려면 입력란을 비워두세요)`
          : 'Google AI Studio(aistudio.google.com)에서 발급한 API 키를 입력하세요.';
      }
      keyInput.value = '';
    }

    dlg.querySelectorAll('#kr-stt-providers [data-provider]').forEach((btn) => {
      btn.onclick = () => {
        selectedProvider = btn.dataset.provider;
        dlg.querySelectorAll('#kr-stt-providers [data-provider]').forEach((b) =>
          b.classList.toggle('is-active', b.dataset.provider === selectedProvider)
        );
        renderModels();
      };
    });

    dlg.querySelectorAll('#kr-stt-langs [data-lang]').forEach((btn) => {
      btn.onclick = () => {
        selectedLang = btn.dataset.lang;
        dlg.querySelectorAll('#kr-stt-langs [data-lang]').forEach((b) =>
          b.classList.toggle('is-active', b.dataset.lang === selectedLang)
        );
      };
    });

    keyClearBtn.onclick = () => {
      if (selectedProvider === 'openai') clearOpenAi = true;
      if (selectedProvider === 'gemini') clearGemini = true;
      renderModels();
    };

    renderModels();
    dlg.querySelector('#kr-stt-close').onclick = () => dlg.close();
    dlg.querySelector('#kr-stt-cancel').onclick = () => dlg.close();

    saveBtn.onclick = async () => {
      const body = {
        provider: selectedProvider,
        language: selectedLang,
        clear_openai_key: clearOpenAi,
        clear_gemini_key: clearGemini,
      };
      if (selectedProvider === 'local') body.local_model = selectedModels.local;
      if (selectedProvider === 'openai') {
        body.openai_model = selectedModels.openai;
        if (keyInput.value.trim()) body.openai_api_key = keyInput.value.trim();
      }
      if (selectedProvider === 'gemini') {
        body.gemini_model = selectedModels.gemini;
        if (keyInput.value.trim()) body.gemini_api_key = keyInput.value.trim();
      }

      saveBtn.disabled = true;
      saveBtn.textContent = '저장 중...';
      try {
        const res = await fetch('/api/karaoke/stt-settings', {
          method: 'PUT',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify(body),
        });
        const updated = await res.json();
        if (!res.ok) throw new Error(updated.detail || '설정 저장에 실패했습니다.');
        const sumEl = $('#k-stt-summary');
        if (sumEl) sumEl.textContent = formatSttSummary(updated);
        toast('음성 인식 · AI 모델 설정을 저장했습니다.');
        dlg.close();
      } catch (err) {
        if (statusEl) statusEl.textContent = `오류: ${err.message}`;
        toast(err.message);
      } finally {
        saveBtn.disabled = false;
        saveBtn.textContent = '저장하기';
      }
    };
  }

  async function openKaraokeRoom() {
    const songName = state.karaoke.selected;
    if (!songName) {
      toast('먼저 부를 노래를 선택해 주세요.');
      return;
    }
    stopDanceStage();
    changeView('karaoke-room');
    const version = roomVersion;
    state.karaoke.lyrics = [];

    $('#app').innerHTML = `
      <section class="kr-room-shell" aria-label="노래방 가사 화면">
        <div class="kr-room-header">
          <div class="kr-header-left">
            <button type="button" class="back-link" data-action="karaoke-back">← 곡 선택으로</button>
          </div>
          <div class="kr-header-center">
            <h1 class="kr-song-heading">${esc(songName)}</h1>
            <span class="status-pill" id="kr-status">가사 · 반주 로딩 중</span>
          </div>
          <div class="kr-header-right">
            <span class="position-note" style="margin:0;">이어폰 착용 권장</span>
            <button type="button" class="button ghost small kr-fs-btn" id="kr-edit-lyrics-room" data-action="karaoke-edit-lyrics" title="가사 및 싱크 편집">✎ 가사 편집</button>
            <button type="button" class="button ghost small kr-fs-btn" id="kr-fullscreen" data-action="karaoke-fullscreen" title="전체화면 전환">⛶ 전체화면</button>
          </div>
        </div>
        <div class="kr-tv-screen">
          <div id="kr-countdown-wrap" class="kr-countdown-wrap" hidden></div>
          <div id="kr-lyric-stage" class="kr-lyric-stage" hidden></div>
          <div id="kr-lyric-now" class="kr-lyric-main">♪ 반주와 가사를 불러오는 중입니다 ♪</div>
          <div id="kr-lyric-next" class="kr-lyric-sub"></div>
          <p id="kr-lyric-guide" class="kr-lyric-guide">노래 시작을 누르면 반주 재생과 동시에 마이크 녹음이 시작됩니다.</p>
        </div>
        <div class="kr-deck">
          <div class="kr-timeline">
            <span id="kr-cur">00:00</span>
            <div class="kr-gauge"><i id="kr-bar"></i></div>
            <span id="kr-tot">00:00</span>
          </div>
          <div class="kr-controls">
            <div class="kr-controls-left">
              <button type="button" class="button secondary small" id="kr-mic-check" data-action="karaoke-mic-check">3초 마이크 점검</button>
              <label>입력 음량 <meter id="kr-mic-level" min="0" max="1" value="0">0</meter></label>
              <span id="kr-mic-status" role="status">노래 시작 전 내 목소리를 확인할 수 있어요.</span>
              <audio id="kr-mic-audio" aria-label="방금 점검한 내 목소리" controls hidden></audio>
            </div>
            <div class="kr-controls-left">
              <button type="button" class="button primary" id="kr-start" data-action="karaoke-sing-start" disabled>노래 시작 ↗</button>
              <button type="button" class="button secondary" id="kr-skip" data-action="karaoke-skip-interlude" disabled>간주 건너뛰기 ⏭</button>
              <button type="button" class="button secondary" id="kr-finish" data-action="karaoke-sing-finish" disabled>종료 및 채점</button>
            </div>
            <div class="kr-controls-right">
              <div class="kr-tune-group" aria-label="음정 및 속도 조절">
                <div class="kr-stepper" title="0.5 반음 단위로 키 조절 (클릭 시 0.0 초기화)">
                  <span class="kr-stepper-label">키</span>
                  <button type="button" class="kr-step-btn" data-action="karaoke-pitch-down" aria-label="키 0.5 내리기">−</button>
                  <button type="button" class="kr-step-val" id="kr-pitch-val" data-action="karaoke-pitch-reset" aria-label="원래 키로">${formatPitchLabel(state.karaoke.pitchShift)}</button>
                  <button type="button" class="kr-step-btn" data-action="karaoke-pitch-up" aria-label="키 0.5 올리기">＋</button>
                </div>

                <div class="kr-stepper" title="0.05배속 단위로 속도 조절 (클릭 시 1.00× 초기화)">
                  <span class="kr-stepper-label">속도</span>
                  <button type="button" class="kr-step-btn" data-action="karaoke-tempo-down" aria-label="속도 0.05 낮추기">−</button>
                  <button type="button" class="kr-step-val is-cyan" id="kr-tempo-val" data-action="karaoke-tempo-reset" aria-label="원래 속도로">${formatTempoLabel(state.karaoke.tempoRate)}</button>
                  <button type="button" class="kr-step-btn" data-action="karaoke-tempo-up" aria-label="속도 0.05 높이기">＋</button>
                </div>

                <label class="kr-vocal-ctrl" aria-label="원곡 보컬 볼륨 조절">
                  <span>보컬</span>
                  <input type="range" id="kr-vocal-slider" min="0" max="100" step="1" value="${state.karaoke.vocalVolume}">
                  <strong id="kr-vocal-val">${state.karaoke.vocalVolume}%</strong>
                </label>
              </div>
            </div>
          </div>
        </div>
      </section>
    `;

    const vocalSlider = $('#kr-vocal-slider');
    if (vocalSlider) {
      vocalSlider.oninput = () => {
        state.karaoke.vocalVolume = Number(vocalSlider.value);
        applyVocalVolume();
      };
    }

    try {
      const res = await fetch(`/api/karaoke/songs/${encodeURIComponent(songName)}/lyrics`);
      const data = await res.json();
      if (roomVersion !== version) return;
      if (!res.ok) throw new Error(data.detail || '가사를 불러오지 못했습니다.');
      state.karaoke.lyrics = normalizeLyrics(data.lyrics || []);
      karaokeAudio.preload = 'metadata';
      karaokeAudio.src = `/api/karaoke/songs/${encodeURIComponent(songName)}/inst`;
      if (karaokeVocal) {
        karaokeVocal.removeAttribute('src');
        applyVocalVolume();
      }
      karaokeAudio.onloadedmetadata = () => {
        if (roomVersion !== version || state.view !== 'karaoke-room') return;
        $('#kr-tot').textContent = formatTime(karaokeAudio.duration);
        $('#kr-status').textContent = '노래 준비 완료';
        $('#kr-start').dataset.ready = '1';
        lockTakeSettings(Boolean(mic) || state.karaoke.scoring);
        const firstSingable = state.karaoke.lyrics.find((l) => !isInterludeLine(l));
        $('#kr-lyric-now').innerHTML = firstSingable
          ? formatLyricText(firstSingable.text)
          : (state.karaoke.lyrics[0] ? formatLyricText(state.karaoke.lyrics[0].text || '간주 중') : '♪ 노래 시작을 눌러주세요 ♪');
        const nextAfterFirst = firstSingable
          ? state.karaoke.lyrics.find((l) => !isInterludeLine(l) && l.start > firstSingable.start)
          : state.karaoke.lyrics[1];
        $('#kr-lyric-next').innerHTML = nextAfterFirst ? formatLyricText(nextAfterFirst.text || '') : '';
      };
    } catch (err) {
      if (version !== roomVersion) return;
      toast(err.message);
      if (state.view === 'karaoke-room') $('#kr-status').textContent = '불러오기 실패';
    }
  }

  function updateKaraokeLyrics() {
    if (!state.karaoke.playing || state.karaoke.scoring || state.view !== 'karaoke-room' || !karaokeAudio) return;
    const cur = karaokeAudio.currentTime;
    const dur = karaokeAudio.duration || 1;
    const curEl = $('#kr-cur');
    const barEl = $('#kr-bar');
    if (curEl) curEl.textContent = formatTime(cur);
    if (barEl) barEl.style.width = `${Math.min(100, (cur / dur) * 100)}%`;

    if (state.karaoke.playCtx && state.karaoke.playCtx.state === 'suspended') {
      state.karaoke.playCtx.resume().catch(() => {});
    }
    if (!skippingInterlude && state.karaoke.playing && !state.karaoke.scoring && karaokeAudio.paused && !karaokeAudio.ended) {
      karaokeAudio.play().catch(() => {});
    }
    if (
      !skippingInterlude &&
      karaokeVocal &&
      karaokeVocal.src &&
      !karaokeAudio.paused &&
      !karaokeAudio.seeking &&
      !karaokeVocal.seeking
    ) {
      if (karaokeVocal.paused && !karaokeVocal.ended) {
        karaokeVocal.currentTime = karaokeAudio.currentTime;
        karaokeVocal.play().catch(() => {});
      } else if (Math.abs(karaokeVocal.currentTime - karaokeAudio.currentTime) > 0.08) {
        karaokeVocal.currentTime = karaokeAudio.currentTime;
      }
    }

    let activeLine = null;
    let activeIdx = -1;
    for (let i = 0; i < state.karaoke.lyrics.length; i += 1) {
      const line = state.karaoke.lyrics[i];
      if (cur >= line.start && cur <= line.end) {
        activeLine = line;
        activeIdx = i;
        break;
      }
    }

    const upcomingSingable = findNextSingableLine(cur);
    const isSingingNow = Boolean(activeLine && !isInterludeLine(activeLine));
    const countdown = !isSingingNow ? getCountdownValue(cur, upcomingSingable) : null;

    const stageEl = $('#kr-lyric-stage');
    const cdWrap = $('#kr-countdown-wrap');
    const nowEl = $('#kr-lyric-now');
    const nextEl = $('#kr-lyric-next');
    if (nowEl) nowEl.hidden = true;
    if (nextEl) nextEl.hidden = true;
    if (stageEl) stageEl.hidden = false;

    const singable = state.karaoke.lyrics.filter((l) => !isInterludeLine(l));
    let renderKey = '';
    let stageHTML = '';
    let cdHTML = '';

    if (isSingingNow) {
      const sIdx = singable.indexOf(activeLine);
      renderKey = `sing:${sIdx}:${activeLine.start}`;
      const winStart = Math.max(0, sIdx - 2);
      const winEnd = Math.min(singable.length, sIdx + 4);
      stageHTML = singable
        .slice(winStart, winEnd)
        .map((line, offset) => {
          const idx = winStart + offset;
          if (idx < sIdx) return `<div class="kr-line is-past">${formatLyricText(line.text)}</div>`;
          if (idx === sIdx) return `<div class="kr-line is-active">${renderSweepLineHtml(line)}</div>`;
          return `<div class="kr-line is-upcoming">${formatLyricText(line.text)}</div>`;
        })
        .join('');
    } else {
      const nextSIdx = upcomingSingable ? singable.indexOf(upcomingSingable) : singable.length;
      renderKey = `inter:${countdown ?? 'wait'}:${nextSIdx}`;
      cdHTML = countdown !== null
        ? renderCountdownHtml(countdown)
        : '<span class="kr-interlude-pill">♪ 간주 중 ♪</span>';
      const winStart = Math.max(0, nextSIdx - 1);
      const winEnd = Math.min(singable.length, nextSIdx + 4);
      stageHTML = singable
        .slice(winStart, winEnd)
        .map((line, offset) => {
          const idx = winStart + offset;
          if (idx < nextSIdx) return `<div class="kr-line is-past">${formatLyricText(line.text)}</div>`;
          if (idx === nextSIdx) return `<div class="kr-line is-next-up">${formatLyricText(line.text)}</div>`;
          return `<div class="kr-line is-upcoming">${formatLyricText(line.text)}</div>`;
        })
        .join('');
    }

    if (cdWrap) {
      cdWrap.hidden = !cdHTML;
      if (cdWrap.innerHTML !== cdHTML) cdWrap.innerHTML = cdHTML;
    }
    if (stageEl && stageEl.dataset.renderKey !== renderKey) {
      stageEl.dataset.renderKey = renderKey;
      stageEl.innerHTML = stageHTML;
    }
    updateWordSweepProgress(cur);

    const skipBtn = $('#kr-skip');
    if (skipBtn) {
      const nextTarget = upcomingSingable ? upcomingSingable.start : null;
      const dur = Number.isFinite(karaokeAudio.duration) ? karaokeAudio.duration : 0;
      const inFinalOutro = (!activeLine || isInterludeLine(activeLine)) && !upcomingSingable && dur - cur > 1.5;
      skipBtn.disabled = !(inFinalOutro || (nextTarget != null && nextTarget - cur > 1.2));
    }
  }

  function lockTakeSettings(locked, { allowTuneDuringSing = false } = {}) {
    document.querySelectorAll('.kr-stepper button').forEach(button => {
      button.disabled = allowTuneDuringSing ? false : locked;
    });
    const test = $('#kr-mic-check');
    if (test) test.disabled = locked;
    const start = $('#kr-start');
    if (start) start.disabled = locked || start.dataset.ready !== '1';
    const editBtn = $('#kr-edit-lyrics-room');
    if (editBtn) editBtn.disabled = locked;
  }

  function closeMic() {
    const run = mic;
    mic = null;
    if (!run) return;
    clearTimeout(run.timer);
    if (run.node) {
      run.node.port.onmessage = null;
      run.node.disconnect();
    }
    if (run.stream) run.stream.getTracks().forEach(track => { track.onended = null; track.stop(); });
    if (run.ctx) run.ctx.close().catch(() => {});
    const meter = $('#kr-mic-level');
    if (meter) meter.value = 0;
  }

  function micMessage(error) {
    if (error.name === 'NotAllowedError') return '브라우저의 마이크 사용을 허용해 주세요.';
    if (error.name === 'NotFoundError') return '연결된 마이크를 찾지 못했어요. USB 입력 장치를 확인해 주세요.';
    if (error.name === 'NotReadableError') return '마이크를 열 수 없어요. 다른 녹음 앱을 닫고 다시 시도해 주세요.';
    return error.message || '마이크 녹음 또는 반주를 시작하지 못했어요.';
  }

  async function startMic(testOnly) {
    if (state.view !== 'karaoke-room' || mic || state.karaoke.scoring || state.karaoke.playing) return;
    const run = { testOnly, chunks: [], peak: 0 };
    mic = run;
    const status = $('#kr-mic-status');
    const checkAudio = $('#kr-mic-audio');
    if (checkAudio) {
      checkAudio.pause();
      checkAudio.hidden = true;
    }
    lockTakeSettings(true);
    try {
      if (!navigator.mediaDevices?.getUserMedia) throw new Error('같은 네트워크 기기에서 마이크를 쓰려면 HTTPS가 필요합니다. PC에서 start_win_https.bat(또는 start.sh --https)로 실행 후 https://<서버_IP>:5000 으로 접속해 주세요.');
      const stream = await navigator.mediaDevices.getUserMedia({
        audio: { echoCancellation: true, noiseSuppression: true, autoGainControl: false },
      });
      if (mic !== run) {
        stream.getTracks().forEach(track => track.stop());
        return;
      }
      run.stream = stream;
      const device = stream.getAudioTracks()[0];
      if (!device) throw new Error('연결된 마이크를 찾지 못했어요.');
      const inputName = (device.label || '기본 마이크').replace(/\s*\([0-9a-fA-F]{4}:[0-9a-fA-F]{4}\)\s*$/, '').trim() || '기본 마이크';
      device.onended = () => {
        if (mic !== run) return;
        stopKaraokeRoom();
        lockTakeSettings(false);
        $('#kr-finish').disabled = true;
        $('#kr-skip').disabled = true;
        status.textContent = '마이크 연결이 끊겼어요. 다시 연결한 뒤 3초 점검을 눌러 주세요.';
      };
      const ctx = new (window.AudioContext || window.webkitAudioContext)();
      run.ctx = ctx;
      await ctx.resume();
      if (mic !== run) return;
      const code = `
        class Recorder extends AudioWorkletProcessor {
          constructor() {
            super();
            this.block = new Float32Array(1024);
            this.used = 0;
          }
          process(inputs) {
            const data = inputs[0]?.[0];
            if (!data) return true;
            for (let i = 0; i < data.length; i++) {
              this.block[this.used++] = data[i];
              if (this.used === this.block.length) {
                this.port.postMessage(this.block, [this.block.buffer]);
                this.block = new Float32Array(1024);
                this.used = 0;
              }
            }
            return true;
          }
        }
        registerProcessor('karaoke-recorder', Recorder);
      `;
      const url = URL.createObjectURL(new Blob([code], { type: 'application/javascript' }));
      try { await ctx.audioWorklet.addModule(url); } finally { URL.revokeObjectURL(url); }
      if (mic !== run) return;
      const node = new AudioWorkletNode(ctx, 'karaoke-recorder');
      run.node = node;
      const silent = ctx.createGain();
      silent.gain.value = 0;
      ctx.createMediaStreamSource(stream).connect(node);
      node.connect(silent);
      silent.connect(ctx.destination);
      node.port.onmessage = ({ data }) => {
        if (mic !== run || (!testOnly && !state.karaoke.playing)) return;
        run.chunks.push(data);
        let peak = 0;
        for (const sample of data) peak = Math.max(peak, Math.abs(sample));
        run.peak = Math.max(peak, run.peak);
        const meter = $('#kr-mic-level');
        if (meter) meter.value = Math.min(1, peak * 3);
      };
      if (testOnly) {
        status.textContent = inputName + ' · 3초 동안 말해 주세요.';
        run.timer = setTimeout(() => {
          if (mic !== run) return;
          closeMic();
          lockTakeSettings(false);
          if (micCheckUrl) URL.revokeObjectURL(micCheckUrl);
          micCheckUrl = URL.createObjectURL(encodeKaraokeWav(run.chunks, ctx.sampleRate));
          checkAudio.src = micCheckUrl;
          checkAudio.hidden = false;
          status.textContent = run.peak >= 0.008
            ? inputName + ' · 재생 버튼을 눌러 내 목소리를 들어보세요.'
            : inputName + ' · 소리가 너무 작아요. 입력 장치와 마이크 거리를 확인해 주세요.';
        }, 3000);
        return;
      }

      status.textContent = inputName + ' · 반주와 보컬을 불러오는 중입니다...';
      const prepared = await preloadSongBuffers(state.karaoke.selected, scoreRequest?.signal);
      if (mic !== run) return;

      await ensurePlaybackGraph();
      if (mic !== run) return;

      state.karaoke.chunks = run.chunks;
      state.karaoke.sampleRate = ctx.sampleRate;

      karaokeAudio.preload = 'auto';
      karaokeAudio.src = prepared.instUrl;
      karaokeAudio.currentTime = 0;
      karaokeAudio.load();
      if (karaokeVocal) {
        if (prepared.vocalUrl) {
          karaokeVocal.src = prepared.vocalUrl;
          karaokeVocal.currentTime = 0;
          karaokeVocal.load();
        } else {
          karaokeVocal.removeAttribute('src');
        }
      }

      await Promise.all([
        waitMediaReady(karaokeAudio),
        prepared.vocalUrl ? waitMediaReady(karaokeVocal) : Promise.resolve(),
      ]);
      if (mic !== run) return;

      applyVocalVolume();
      applyKeyAndTempo();
      karaokeAudio.onended = () => finishKaraokeSing();
      state.karaoke.playing = true;
      await karaokeAudio.play();
      if (karaokeVocal && prepared.vocalUrl) {
        try {
          karaokeVocal.muted = false;
          karaokeVocal.volume = state.karaoke.vocalGainNode ? 1 : state.karaoke.vocalVolume / 100;
          await state.karaoke.playCtx?.resume();
          await karaokeVocal.play();
        } catch (err) {
          if (state.karaoke.vocalVolume > 0) toast(`보컬 재생 실패: ${err.message || err}`);
        }
      }
      if (mic !== run) return;
      status.textContent = inputName;
      lockTakeSettings(true, { allowTuneDuringSing: true });
      $('#kr-finish').disabled = false;
      $('#kr-status').hidden = true;
      $('#kr-lyric-guide').hidden = true;
      updateKaraokeLyrics();
      state.karaoke.timer = setInterval(updateKaraokeLyrics, 100);
      startSweepLoop();
    } catch (error) {
      if (mic !== run) return;
      stopKaraokeRoom();
      lockTakeSettings(false);
      status.textContent = micMessage(error);
      toast(status.textContent);
    }
  }

  function encodeKaraokeWav(chunks, sampleRate) {
    const total = chunks.reduce((acc, c) => acc + c.length, 0);
    const buffer = new ArrayBuffer(44 + total * 2);
    const view = new DataView(buffer);
    const writeStr = (pos, s) => {
      for (let i = 0; i < s.length; i += 1) view.setUint8(pos + i, s.charCodeAt(i));
    };
    writeStr(0, 'RIFF');
    view.setUint32(4, 36 + total * 2, true);
    writeStr(8, 'WAVE');
    writeStr(12, 'fmt ');
    view.setUint32(16, 16, true);
    view.setUint16(20, 1, true);
    view.setUint16(22, 1, true);
    view.setUint32(24, sampleRate, true);
    view.setUint32(28, sampleRate * 2, true);
    view.setUint16(32, 2, true);
    view.setUint16(34, 16, true);
    writeStr(36, 'data');
    view.setUint32(40, total * 2, true);
    let idx = 44;
    for (const chunk of chunks) {
      for (const sample of chunk) {
        const clamped = Math.max(-1, Math.min(1, sample));
        view.setInt16(idx, clamped < 0 ? clamped * 0x8000 : clamped * 0x7fff, true);
        idx += 2;
      }
    }
    return new Blob([view], { type: 'audio/wav' });
  }

  async function finishKaraokeSing() {
    if (!state.karaoke.playing || state.karaoke.scoring) return;
    state.karaoke.scoring = true;
    const chunks = state.karaoke.chunks;
    state.karaoke.chunks = [];
    const sr = state.karaoke.sampleRate;
    const songName = state.karaoke.selected;
    const pitchShift = state.karaoke.pitchShift;
    const tempoRate = state.karaoke.tempoRate;
    const version = roomVersion;
    const submit = new AbortController();
    scoreRequest = submit;
    stopKaraokeRoom();

    const totalSamples = chunks.reduce((acc, c) => acc + c.length, 0);
    const unitSize = Math.max(1, Math.floor((sr || 16000) * 0.25));
    const initTotalUnits = Math.max(1, Math.ceil(totalSamples / unitSize));
    const karaokeSteps = [
      '1. 녹음 파형 정리 및 원곡 보컬과의 오디오 딜레이 보정',
      '2. 피치(음정 40점) 및 온셋(박자 30점) 일치도 계산',
      '3. 음성 인식(STT)으로 발음(30점) 및 소절별 타임라인 산출',
    ];

    if ($('#kr-countdown-wrap')) $('#kr-countdown-wrap').hidden = true;
    if ($('#kr-lyric-stage')) $('#kr-lyric-stage').hidden = true;
    if ($('#kr-lyric-now')) {
      $('#kr-lyric-now').hidden = false;
      $('#kr-lyric-now').textContent = '채점 중';
    }
    if ($('#kr-lyric-next')) $('#kr-lyric-next').hidden = false;
    if ($('#kr-lyric-next')) {
      $('#kr-lyric-next').innerHTML = `
        <div class="scoring-progress-box" role="status" aria-live="polite">
          <div class="scoring-progress-top">
            <span id="kr-score-label">채점 중 · ${esc(karaokeSteps[0])}</span>
            <span id="kr-score-pct">0/${initTotalUnits} (0%) · 00:00</span>
          </div>
          <div class="scoring-progress-bar"><i id="kr-score-bar"></i></div>
          <button type="button" class="scoring-detail-toggle" id="kr-score-detail-btn" aria-expanded="false">
            자세히 보기 ▾
          </button>
          <div class="scoring-detail-panel" id="kr-score-detail-panel" hidden>
            <div id="kr-score-detail-summary">진행: 0/${initTotalUnits} · 경과 00:00</div>
            <ol class="scoring-detail-steps" id="kr-score-detail-steps">
              ${karaokeSteps.map((st, idx) => `<li data-step="${idx}">${esc(st)}</li>`).join('')}
            </ol>
          </div>
        </div>
      `;
      const detailBtn = $('#kr-score-detail-btn');
      const detailPanel = $('#kr-score-detail-panel');
      if (detailBtn && detailPanel) {
        detailBtn.onclick = () => {
          const nextOpen = detailPanel.hidden;
          detailPanel.hidden = !nextOpen;
          detailBtn.setAttribute('aria-expanded', String(nextOpen));
          detailBtn.textContent = nextOpen ? '자세히 닫기 ▴' : '자세히 보기 ▾';
        };
      }
    }
    if ($('#kr-skip')) $('#kr-skip').disabled = true;
    const finishBtn = $('#kr-finish');
    if (finishBtn) {
      finishBtn.disabled = true;
      finishBtn.textContent = '채점 중...';
    }

    const scoreStartedAt = performance.now();
    const progressTimer = setInterval(async () => {
      if (version !== roomVersion) return;
      const fallbackElapsed = Math.max(0, Math.floor((performance.now() - scoreStartedAt) / 1000));
      let cur = 0;
      let tot = initTotalUnits;
      let pct = 0;
      let stageText = karaokeSteps[0];
      let elapsedStr = formatTime(fallbackElapsed);

      try {
        const stRes = await fetch('/api/karaoke/score/status', { cache: 'no-store', signal: submit.signal });
        if (stRes.ok) {
          const st = await stRes.json();
          if (typeof st.current === 'number') cur = st.current;
          if (typeof st.total === 'number' && st.total > 0) tot = st.total;
          if (typeof st.percent === 'number') pct = st.percent;
          if (st.stage) stageText = st.stage;
          if (st.elapsed) elapsedStr = st.elapsed;
        }
      } catch { }

      const stepIdx = stageText.startsWith('2.') ? 1 : stageText.startsWith('3.') ? 2 : 0;
      const bar = $('#kr-score-bar');
      const pctEl = $('#kr-score-pct');
      const labelEl = $('#kr-score-label');
      const summaryEl = $('#kr-score-detail-summary');
      if (bar) bar.style.width = `${pct}%`;
      if (pctEl) pctEl.textContent = `${cur}/${tot} (${pct}%) · ${elapsedStr}`;
      if (labelEl) labelEl.textContent = `채점 중 · ${stageText}`;
      if (summaryEl) {
        summaryEl.textContent = `진행 ${cur}/${tot} · 경과 ${elapsedStr} · ${stageText} (키 ${formatPitchLabel(pitchShift)}, 속도 ${formatTempoLabel(tempoRate)})`;
      }
      document.querySelectorAll('#kr-score-detail-steps li').forEach((li, i) => {
        li.classList.toggle('is-done', i < stepIdx);
        li.classList.toggle('is-active', i === stepIdx);
      });
    }, 400);

    try {
      const wav = encodeKaraokeWav(chunks, sr);
      const fd = new FormData();
      fd.append('song_name', songName);
      fd.append('pitch_shift', String(pitchShift));
      fd.append('tempo_rate', String(tempoRate));
      fd.append('total_units', String(initTotalUnits));
      fd.append('audio_file', wav, 'recording.wav');
      const res = await fetch('/api/karaoke/score', { method: 'POST', body: fd, signal: submit.signal });
      const data = await res.json();
      if (version !== roomVersion) return;
      if (!res.ok) throw new Error(data.detail || '채점에 실패했습니다.');

      if ($('#kr-score-bar')) $('#kr-score-bar').style.width = '100%';
      if ($('#kr-score-pct')) {
        const elapsedSec = Math.max(0, Math.floor((performance.now() - scoreStartedAt) / 1000));
        $('#kr-score-pct').textContent = `${initTotalUnits}/${initTotalUnits} (100%) · ${formatTime(elapsedSec)}`;
      }

      if (state.karaoke.lastResult?.userAudioUrl) {
        URL.revokeObjectURL(state.karaoke.lastResult.userAudioUrl);
      }
      const userAudioUrl = URL.createObjectURL(wav);
      state.karaoke.lastResult = {
        songName,
        total: data.total,
        pitch: data.pitch,
        rhythm: data.rhythm,
        pronunciation: data.pronunciation,
        delaySec: data.detected_delay_sec,
        pitchShift,
        tempoRate,
        recognizedText: data.recognized_text || '(인식된 음성 없음)',
        timeline: Array.isArray(data.timeline) ? data.timeline : [],
        lyrics: [...state.karaoke.lyrics],
        userAudioUrl,
        duration: Number(data.duration) || karaokeAudio.duration || 30,
      };
      state.replayMode = 'karaoke';

      $('#k-res-total').innerHTML = `${data.total}<small style="font:500 13px var(--sans); color:var(--muted);"> / 100</small>`;
      $('#k-res-delay').textContent = `자동 보정된 오디오 딜레이: ${data.detected_delay_sec}초 · 설정 (${formatPitchLabel(pitchShift)} / ${formatTempoLabel(tempoRate)})`;
      $('#k-res-pitch').innerHTML = `${data.pitch}<em>점</em>`;
      $('#k-res-rhythm').innerHTML = `${data.rhythm}<em>점</em>`;
      $('#k-res-pron').innerHTML = `${data.pronunciation}<em>점</em>`;
      $('#k-res-text').textContent = data.recognized_text || '(인식된 음성 없음)';
      $('#karaoke-score-dialog').showModal();
    } catch (err) {
      if (version === roomVersion && err.name !== 'AbortError') toast(`채점 실패: ${err.message}`);
    } finally {
      clearInterval(progressTimer);
      if (scoreRequest === submit) scoreRequest = null;
      if (version === roomVersion) state.karaoke.scoring = false;
      if (version === roomVersion && state.view === 'karaoke-room') {
        lockTakeSettings(false);
        if ($('#kr-mic-status')) $('#kr-mic-status').textContent = '다시 시작하거나 마이크를 점검할 수 있어요.';
        if ($('#kr-status')) {
          $('#kr-status').hidden = false;
          $('#kr-status').textContent = '노래 준비 완료';
          $('#kr-status').classList.remove('real');
        }
        if ($('#kr-lyric-guide')) $('#kr-lyric-guide').hidden = false;
        const firstSingable = state.karaoke.lyrics.find((l) => !isInterludeLine(l));
        if ($('#kr-lyric-now')) {
          $('#kr-lyric-now').innerHTML = firstSingable
            ? formatLyricText(firstSingable.text)
            : (state.karaoke.lyrics[0] ? formatLyricText(state.karaoke.lyrics[0].text || '간주 중') : '♪ 노래 시작을 눌러주세요 ♪');
        }
        if ($('#kr-lyric-next')) {
          const nextAfterFirst = firstSingable
            ? state.karaoke.lyrics.find((l) => !isInterludeLine(l) && l.start > firstSingable.start)
            : state.karaoke.lyrics[1];
          $('#kr-lyric-next').innerHTML = nextAfterFirst ? formatLyricText(nextAfterFirst.text || '') : '';
        }
        if ($('#kr-start')) $('#kr-start').disabled = false;
        if ($('#kr-skip')) $('#kr-skip').disabled = true;
        if (finishBtn) {
          finishBtn.disabled = true;
          finishBtn.textContent = '종료 및 채점';
        }
      }
    }
  }

  /* ==========================================================================
     노래방 리플레이 (소절 단위 약점 추출 + 정확한 소절 구간 반복)
     ========================================================================== */
  function findKaraokeWeakSegments(timeline, lyrics = []) {
    const singableLines = (Array.isArray(lyrics) ? lyrics : []).filter(
      (line) => stripBracketTags(line.score_text ?? '') !== ''
    );

    if (singableLines.length) {
      const weakLines = [];
      for (const line of singableLines) {
        const start = Number(line.start);
        const end = Number(line.end);
        const samples = timeline.filter(
          (r) => r.scored && typeof r.score === 'number' && r.time >= start - 1e-6 && r.time <= end + 1e-6
        );
        if (!samples.length) continue;
        const avgScore = samples.reduce((acc, s) => acc + s.score, 0) / samples.length;
        const minScore = Math.min(...samples.map((s) => s.score));
        if (avgScore < 60) {
          weakLines.push({
            start,
            end,
            text: stripBracketTags(line.text || line.score_text),
            avgScore: Math.round(avgScore * 10) / 10,
            minScore,
            peakTime: start,
          });
        }
      }
      return weakLines;
    }

    const valid = timeline.filter((r) => r.scored && typeof r.score === 'number');
    if (!valid.length) return [];
    const duration = timeline.at(-1)?.time || 0;
    const weak = valid.filter((r) => r.score < 60).sort((a, b) => a.score - b.score || a.time - b.time);
    const chosen = [];
    const covered = new Set();

    for (const item of weak) {
      if (covered.has(item)) continue;
      const start = Math.max(0, Math.min(duration - 3, item.time - 1.5));
      const end = Math.min(duration, start + 3);
      chosen.push({ start, end, text: '일치도가 낮아진 구간', avgScore: item.score, minScore: item.score, peakTime: item.time });
      for (const w of weak) {
        if (w.time >= start - 1e-6 && w.time <= end + 1e-6) covered.add(w);
      }
    }
    return chosen.sort((a, b) => a.start - b.start);
  }

  function renderKaraokeReplaySection(tabSwitchHTML) {
    const res = state.karaoke.lastResult;
    if (!res) {
      $('#app').innerHTML = `
        <div class="result-heading">
          <div>
            <span class="eyebrow">KARAOKE REPLAY</span>
            <h1>YOUR VOCAL REPLAY.</h1>
            <p>노래방에서 한 곡 완창 후 채점을 완료하면 구간별 복습 리플레이가 생성됩니다.</p>
          </div>
          <div class="result-actions">
            <button class="button primary" data-action="karaoke">노래방으로 이동 ↗</button>
          </div>
        </div>
        ${tabSwitchHTML}
        <div class="empty-data" style="margin-top:20px;">
          <strong>아직 노래방 채점 기록이 없어요.</strong>
          <p>노래방에서 노래를 부르고 ‘종료 및 채점’을 누르면 음정·박자 그래프와 소절별 반복 복습을 이용할 수 있어요.</p>
          <button class="button primary small" data-action="karaoke">노래방 곡 선택하기 ↗</button>
        </div>
      `;
      return;
    }

    const grade =
      res.total >= 90
        ? 'S'
        : res.total >= 80
          ? 'A'
          : res.total >= 70
            ? 'B'
            : res.total >= 60
              ? 'C'
              : res.total >= 50
                ? 'D'
                : 'F';
    const weak = findKaraokeWeakSegments(res.timeline, res.lyrics);
    const width = 760, height = 180, left = 31, right = 12, top = 9, bottom = 25;
    const dur = Math.max(1, res.duration);
    const x = (t) => left + ((width - left - right) * t) / dur;
    const y = (s) => top + (height - top - bottom) * (1 - s / 100);

    let path = '';
    let pen = false;
    for (const row of res.timeline) {
      if (!row.scored || row.score == null) { pen = false; continue; }
      path += `${pen ? 'L' : 'M'}${x(row.time).toFixed(1)},${y(row.score).toFixed(1)} `;
      pen = true;
    }
    const points = res.timeline.filter((r) => r.scored && r.score != null);
    const encodedSong = encodeURIComponent(res.songName);

    $('#app').innerHTML = `
      <div class="result-heading">
        <div>
          <span class="eyebrow">SING YOUR RHYTHM · REPLAY</span>
          <h1>${esc(res.songName)}</h1>
          <p>노래방 정밀 채점 리플레이 · <span class="status-pill real">보정 딜레이 ${res.delaySec}초 · ${formatPitchLabel(res.pitchShift)} · ${formatTempoLabel(res.tempoRate)}</span></p>
        </div>
        <div class="result-actions">
          <button class="button secondary" data-action="karaoke">다른 곡 선택</button>
          <button class="button primary" data-action="karaoke-enter">한 번 더 부르기 ↗</button>
        </div>
      </div>

      ${tabSwitchHTML}

      <div class="result-summary" style="margin-top:20px;">
        <section class="score-hero">
          <div class="grade-orbit"><span>${grade}</span></div>
          <div class="score-copy">
            <span class="eyebrow">VOCAL SYNC SCORE</span>
            <strong>${Number(res.total).toFixed(1)}<small>/ 100</small></strong>
            <p>AI 인식 가사: ${esc(res.recognizedText)}</p>
            <div class="score-stars">${res.total >= 90 ? '★ ★ ★ ★ ★' : res.total >= 80 ? '★ ★ ★ ★ ✧' : res.total >= 60 ? '★ ★ ★ ✧ ✧' : '✧ ✧ ✧ ✧ ✧'}</div>
          </div>
        </section>
        <div class="metric-grid">
          <div class="metric"><small>음정 (40점)</small><strong class="lime">${res.pitch}<em>점</em></strong><p>옥타브 보정 포함</p></div>
          <div class="metric"><small>박자 (30점)</small><strong>${res.rhythm}<em>점</em></strong><p>±0.25초 허용</p></div>
          <div class="metric"><small>발음 (30점)</small><strong class="pink">${res.pronunciation}<em>점</em></strong><p>코러스 제외 가사</p></div>
          <div class="metric"><small>복습할 소절</small><strong>${weak.length}<em>소절</em></strong><p>60점 미만 소절 단위</p></div>
        </div>
      </div>

      <div class="result-workspace">
        <div>
          <section class="chart-card">
            <div class="card-heading">
              <div>
                <h2>한눈에 보는 나의 보컬 리듬</h2>
                <p>낮은 점수의 점을 눌러 해당 소절을 반복해 들어보세요.</p>
              </div>
              <div class="chart-legend"><span>일치도</span><span class="bad">복습 구간</span></div>
            </div>
            <svg class="score-chart" viewBox="0 0 ${width} ${height}" role="group">
              ${[0, 30, 60, 100].map((s) => `<line x1="${left}" y1="${y(s)}" x2="${width - right}" y2="${y(s)}" stroke="${s === 60 ? '#ff927d40' : '#33353f'}" stroke-dasharray="3 4"/><text x="0" y="${y(s) + 3}" fill="#747887" font-size="9">${s}</text>`).join('')}
              <path d="${path}" fill="none" stroke="#6de5e7" stroke-width="2"/>
              <g>
                ${points.map((r) => `<g class="point" role="button" tabindex="0" data-action="kr-replay-point" data-value="${r.time}"><circle cx="${x(r.time)}" cy="${y(r.score)}" r="8" fill="transparent"/><circle cx="${x(r.time)}" cy="${y(r.score)}" r="${r.score < 60 ? 3.8 : 2.2}" fill="${r.score < 60 ? '#ff927d' : '#6de5e7'}"/></g>`).join('')}
              </g>
            </svg>
            <p class="chart-callout"><span>●</span> 60점 미만은 코랄색 · 점을 선택하면 해당 소절 반복 재생</p>
          </section>

          <section class="practice-card">
            <div class="card-heading">
              <div>
                <h2>이 소절, 내 것으로 만들기</h2>
                <p id="kr-rep-caption">복습할 소절을 선택해 보세요.</p>
              </div>
              <div class="reference-choice" role="group" aria-label="리플레이 오디오 비교">
                <button class="button secondary small" data-action="kr-rep-source" data-value="both" aria-pressed="true">원곡 + 내 목소리</button>
                <button class="button secondary small" data-action="kr-rep-source" data-value="user" aria-pressed="false">내 목소리만</button>
                <button class="button secondary small" data-action="kr-rep-source" data-value="ref" aria-pressed="false">원곡 보컬만</button>
              </div>
              <span class="loop-tag" id="kr-rep-tag">↻ LINE LOOP</span>
            </div>

            <div class="kr-replay-stage">
              <div id="kr-rep-lyric-now" class="kr-replay-lyric">♪ 소절을 선택하고 재생을 눌러주세요 ♪</div>
              <div id="kr-rep-lyric-next" class="kr-replay-lyric-sub"></div>
            </div>

            <audio id="kr-rep-inst" src="/api/karaoke/songs/${encodedSong}/inst" preload="auto"></audio>
            <audio id="kr-rep-vocal" src="/api/karaoke/songs/${encodedSong}/vocals" preload="auto"></audio>
            <audio id="kr-rep-user" src="${esc(res.userAudioUrl)}" preload="auto"></audio>

            <div class="replay-controls">
              <div>
                <button class="icon-btn" data-action="kr-rep-toggle" id="kr-rep-toggle" aria-label="구간 재생">▶</button>
                <button class="icon-btn" data-action="kr-rep-restart" aria-label="구간 처음으로">↶</button>
                <span class="replay-time" id="kr-rep-time">00:00.0 / 00:03.0</span>
              </div>
              <div>
                <div class="speed-group">
                  <button data-action="kr-rep-speed" data-value="0.5">0.5×</button>
                  <button data-action="kr-rep-speed" data-value="0.75">0.75×</button>
                  <button class="active" data-action="kr-rep-speed" data-value="1">1×</button>
                </div>
                <span class="loop-tag">↻ 반복</span>
              </div>
            </div>
            <div class="loop-progress"><i id="kr-rep-progress"></i></div>
            <p class="replay-hint">원곡 보컬과 내 녹음(딜레이 보정됨)을 같은 소절 위치에 맞춰 반복 재생합니다.</p>
          </section>
        </div>

        <aside class="weak-panel">
          <div class="card-heading">
            <h2>한 번 더, 이 소절</h2>
            <span class="weak-count">${weak.length}</span>
          </div>
          <div class="weak-list">
            ${
              weak.length
                ? weak
                    .map(
                      (w, i) => `
                  <button class="weak-item" data-action="kr-rep-weak" data-value="${w.peakTime}" data-start="${w.start}" data-end="${w.end}" data-index="${i}">
                    <div class="weak-item-top">
                      <span>${formatTime(w.start, true)} — ${formatTime(w.end, true)}</span>
                      <b>${w.avgScore.toFixed(0)}점</b>
                    </div>
                    <p style="overflow:hidden;text-overflow:ellipsis;white-space:nowrap;">${esc(w.text)}</p>
                    <div class="weak-item-bottom">
                      <span>↻ ${(w.end - w.start).toFixed(1)}초 소절 반복</span>
                      <span class="tiny-bars"><i></i><i></i><i></i><i></i><i></i></span>
                    </div>
                  </button>`
                    )
                    .join('')
                : `<div class="empty-data"><strong>낮은 점수 소절이 없어요.</strong><p>그래프의 원하는 지점을 눌러 다시 들어볼 수 있어요.</p></div>`
            }
          </div>
        </aside>
      </div>
    `;

    state.karaoke.replay.rate = 1;
    state.karaoke.replay.source = 'both';
    applyKaraokeReplaySource();
    if (weak.length) {
      selectKaraokeLoop(weak[0].peakTime, false, 0, weak[0]);
    } else {
      const firstLine = res.lyrics.find((l) => stripBracketTags(l.score_text ?? '') !== '');
      const fallbackBounds = firstLine
        ? { start: Number(firstLine.start), end: Number(firstLine.end) }
        : { start: 0, end: Math.min(3, dur) };
      selectKaraokeLoop(fallbackBounds.start, false, -1, fallbackBounds);
    }
  }

  function applyKaraokeReplaySource() {
    const srcMode = state.karaoke.replay.source;
    const instEl = $('#kr-rep-inst');
    const vocEl = $('#kr-rep-vocal');
    const usrEl = $('#kr-rep-user');
    if (instEl) instEl.volume = srcMode === 'both' ? 0.45 : 0;
    if (vocEl) vocEl.volume = srcMode === 'user' ? 0 : 0.85;
    if (usrEl) usrEl.volume = srcMode === 'ref' ? 0 : 1.0;

    document.querySelectorAll('[data-action="kr-rep-source"]').forEach((btn) => {
      btn.setAttribute('aria-pressed', String(btn.dataset.value === srcMode));
    });
  }

  function syncKaraokeReplayMedia(time, tolerance = 0.035) {
    const res = state.karaoke.lastResult;
    if (!res) return;
    const rate = state.karaoke.replay.rate;
    const delay = Number(res.delaySec) || 0;
    const recordedTempo = Number(res.tempoRate) || 1.0;
    const instEl = $('#kr-rep-inst');
    const vocEl = $('#kr-rep-vocal');
    const usrEl = $('#kr-rep-user');

    for (const [el, target, speed] of [
      [instEl, time, recordedTempo * rate],
      [vocEl, time, recordedTempo * rate],
      [usrEl, time / recordedTempo + delay, rate],
    ]) {
      if (!el) continue;
      el.preservesPitch = true;
      if (el === usrEl) el.muted = target < 0;
      if (el.playbackRate !== speed) el.playbackRate = speed;
      if (el.readyState >= 1 && Math.abs(el.currentTime - target) > tolerance) {
        try {
          el.currentTime = Math.max(0, Math.min(Number.isFinite(el.duration) ? el.duration : Infinity, target));
        } catch {}
      }
    }
  }

  function selectKaraokeLoop(time, autoplay = true, index = -1, listedBounds = null) {
    const res = state.karaoke.lastResult;
    if (!res) return;
    pauseKaraokeReplay();
    const dur = Math.max(0.5, res.duration);

    let bounds = listedBounds;
    if (!bounds && Array.isArray(res.lyrics)) {
      const matchedLine = res.lyrics.find(
        (l) => stripBracketTags(l.score_text ?? '') !== '' && time >= Number(l.start) - 1e-6 && time <= Number(l.end) + 1e-6
      );
      if (matchedLine) {
        bounds = { start: Number(matchedLine.start), end: Number(matchedLine.end) };
      }
    }

    const start = bounds ? bounds.start : Math.max(0, Math.min(dur - 3, time - 1.5));
    const end = bounds ? bounds.end : Math.min(dur, start + 3);

    state.karaoke.replay = {
      ...state.karaoke.replay,
      start,
      end,
      time: start,
      selected: index,
      playing: false,
    };

    document.querySelectorAll('.weak-item').forEach((b) => b.classList.toggle('active', Number(b.dataset.index) === index));
    if ($('#kr-rep-caption')) $('#kr-rep-caption').textContent = `${formatTime(start, true)} — ${formatTime(end, true)} · 소절 반복 구간`;
    if ($('#kr-rep-tag')) $('#kr-rep-tag').textContent = `↻ ${(end - start).toFixed(1)} SECOND LOOP`;

    syncKaraokeReplayMedia(start);
    updateKaraokeReplayUI();
    if (autoplay) startKaraokeReplay();
  }

  async function startKaraokeReplay() {
    const version = ++replayVersion;
    const r = state.karaoke.replay;
    try {
      await ensurePlaybackGraph();
      if (version !== replayVersion) return;
      const { playCtx, pitchNode, lastResult } = state.karaoke;
      for (const el of [$('#kr-rep-inst'), $('#kr-rep-vocal')]) {
        if (el && !replaySources.has(el)) {
          const source = playCtx.createMediaElementSource(el);
          source.connect(pitchNode);
          replaySources.set(el, source);
        }
      }
      pitchNode.parameters.get('pitchRatio').setValueAtTime(2 ** ((lastResult.pitchShift || 0) / 12), playCtx.currentTime);
      syncKaraokeReplayMedia(r.time);
      applyKaraokeReplaySource();
      await Promise.all([$('#kr-rep-inst').play(), $('#kr-rep-vocal')?.play().catch(() => {}), $('#kr-rep-user').play()]);
      if (version !== replayVersion) return;
      r.playing = true;
      updateKaraokeReplayUI();
    } catch (error) {
      if (version !== replayVersion) return;
      pauseKaraokeReplay();
      toast('복습 소리를 재생하지 못했어요. 다시 재생을 눌러 주세요.');
    }
  }

  function toggleKaraokeReplay() {
    if (state.karaoke.replay.playing) {
      pauseKaraokeReplay();
      updateKaraokeReplayUI();
    } else {
      startKaraokeReplay();
    }
  }

  function restartKaraokeReplay() {
    const wasPlaying = state.karaoke.replay.playing;
    pauseKaraokeReplay();
    state.karaoke.replay.time = state.karaoke.replay.start;
    syncKaraokeReplayMedia(state.karaoke.replay.start);
    updateKaraokeReplayUI();
    if (wasPlaying) startKaraokeReplay();
  }

  function updateKaraokeReplayUI() {
    if (state.view !== 'results' || state.replayMode !== 'karaoke') return;
    const r = state.karaoke.replay;
    const res = state.karaoke.lastResult;
    if ($('#kr-rep-toggle')) $('#kr-rep-toggle').textContent = r.playing ? 'Ⅱ' : '▶';
    if ($('#kr-rep-time')) $('#kr-rep-time').textContent = `${formatTime(r.time, true)} / ${formatTime(r.end, true)}`;
    if ($('#kr-rep-progress')) {
      const pct = ((r.time - r.start) / Math.max(0.1, r.end - r.start)) * 100;
      $('#kr-rep-progress').style.width = `${Math.max(0, Math.min(100, pct))}%`;
    }

    if (res && Array.isArray(res.lyrics)) {
      let nowText = '♪ 간주 구간 ♪';
      let nextText = '';
      for (let i = 0; i < res.lyrics.length; i += 1) {
        const line = res.lyrics[i];
        if (r.time >= line.start && r.time <= line.end) {
          nowText = isInterludeLine(line) ? '♪ 간주 구간 ♪' : formatLyricText(line.text);
          const nextSingable = res.lyrics.slice(i + 1).find((l) => !isInterludeLine(l));
          if (nextSingable) nextText = formatLyricText(nextSingable.text);
          break;
        }
        if (r.time < line.start && !isInterludeLine(line)) {
          nextText = formatLyricText(line.text);
          break;
        }
      }
      if ($('#kr-rep-lyric-now')) $('#kr-rep-lyric-now').innerHTML = nowText;
      if ($('#kr-rep-lyric-next')) $('#kr-rep-lyric-next').innerHTML = nextText;
    }
  }

  function tickKaraokeFrame(dt) {
    if (state.view !== 'results' || state.replayMode !== 'karaoke' || !state.karaoke.replay.playing) return;
    const r = state.karaoke.replay;
    const instEl = $('#kr-rep-inst');
    if (!instEl || instEl.readyState < 1) return;
    r.time = instEl.currentTime;
    if (r.time >= r.end || instEl.ended) {
      r.time = r.start;
      syncKaraokeReplayMedia(r.start);
      if (instEl.paused || $('#kr-rep-user')?.paused || $('#kr-rep-vocal')?.paused) {
        r.playing = false;
        startKaraokeReplay();
      }
    } else {
      syncKaraokeReplayMedia(r.time, 0.18);
    }
    updateKaraokeReplayUI();
  }

  function handleKaraokeAction(action, value, button, event) {
    if ((action.startsWith('karaoke-pitch-') || action.startsWith('karaoke-tempo-')) && state.karaoke.scoring) return true;
    switch (action) {
      case 'karaoke':
        karaokeLobby();
        return true;
      case 'karaoke-refresh':
        fetchKaraokeSongs();
        return true;
      case 'karaoke-sort-dir':
        state.karaoke.sortDir = state.karaoke.sortDir === 'asc' ? 'desc' : 'asc';
        if ($('#k-sort-dir')) $('#k-sort-dir').textContent = state.karaoke.sortDir === 'asc' ? '오름차순 ↑' : '내림차순 ↓';
        renderKaraokeSongGrid();
        return true;
      case 'karaoke-preview':
        togglePreviewSong(value);
        return true;
      case 'karaoke-preview-seek': {
        const seekEl = button.querySelector('.kr-preview-seek') || button;
        seekPreviewAudio(event, seekEl);
        return true;
      }
      case 'karaoke-pick':
        pickKaraokeTrack(value);
        return true;
      case 'karaoke-enter':
        openKaraokeRoom();
        return true;
      case 'karaoke-back':
        karaokeLobby();
        return true;
      case 'karaoke-fullscreen':
        toggleKaraokeFullscreen();
        return true;
      case 'karaoke-edit-lyrics':
        openLyricsEditor();
        return true;
      case 'karaoke-stt-settings':
        openSttSettingsModal();
        return true;
      case 'karaoke-prepare':
        submitKaraokePrepare();
        return true;
      case 'karaoke-sing-start':
        startMic(false);
        return true;
      case 'karaoke-mic-check':
        startMic(true);
        return true;
      case 'karaoke-skip-interlude':
        skipInterlude();
        return true;
      case 'karaoke-pitch-down':
        adjustPitch(-0.5);
        return true;
      case 'karaoke-pitch-up':
        adjustPitch(0.5);
        return true;
      case 'karaoke-pitch-reset':
        state.karaoke.pitchShift = 0;
        applyKeyAndTempo();
        return true;
      case 'karaoke-tempo-down':
        adjustTempo(-0.05);
        return true;
      case 'karaoke-tempo-up':
        adjustTempo(0.05);
        return true;
      case 'karaoke-tempo-reset':
        state.karaoke.tempoRate = 1.0;
        applyKeyAndTempo();
        return true;
      case 'karaoke-sing-finish':
        finishKaraokeSing();
        return true;
      case 'close-karaoke-modal':
        $('#karaoke-score-dialog')?.close();
        return true;
      case 'karaoke-open-replay':
        $('#karaoke-score-dialog')?.close();
        state.replayMode = 'karaoke';
        openResultsView(false);
        return true;
      case 'kr-rep-weak':
        selectKaraokeLoop(Number(value), true, Number(button.dataset.index), {
          start: Number(button.dataset.start),
          end: Number(button.dataset.end),
        });
        return true;
      case 'kr-rep-point':
        selectKaraokeLoop(Number(value), true);
        return true;
      case 'kr-rep-toggle':
        toggleKaraokeReplay();
        return true;
      case 'kr-rep-restart':
        restartKaraokeReplay();
        return true;
      case 'kr-rep-source':
        state.karaoke.replay.source = value;
        applyKaraokeReplaySource();
        return true;
      case 'kr-rep-speed':
        state.karaoke.replay.rate = Number(value);
        syncKaraokeReplayMedia(state.karaoke.replay.time);
        document.querySelectorAll('[data-action="kr-rep-speed"]').forEach((b) => b.classList.toggle('active', b === button));
        return true;
      default:
        return false;
    }
  }

  function cleanupKaraoke() {
    stopKaraokeRoom();
    stopPreviewAudio();
    pauseKaraokeReplay();
    clearPreloadedTrack();
    if (state.karaoke.lastResult?.userAudioUrl) {
      URL.revokeObjectURL(state.karaoke.lastResult.userAudioUrl);
    }
  }

  return {
    karaokeLobby,
    renderKaraokeReplaySection,
    toggleKaraokeReplay,
    handleKaraokeAction,
    tickKaraokeFrame,
    cleanupKaraoke,
  };
}