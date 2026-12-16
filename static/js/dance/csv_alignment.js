import { drawAvatar, hasAvatar } from './avatar_practice.js';
import { poseAt } from './avatar_motion.js';
import { decodeUploadedPoses } from './uploaded_poses.js';
import { postWithTracks } from './upload_tracks.js';

const SIDES = ['reference', 'player'];
const LABEL = { reference: '기준 안무', player: '플레이어' };
const timeLabel = seconds => Number(seconds).toFixed(2) + '초';
const scoreLabel = value => Number.isFinite(value) ? value.toFixed(2) + '점' : '판정 보류';
let dialog;

function card(key) {
  return `<section class="upload-sync-card csv-card" data-side="${key}">
    <h3>${LABEL[key]}</h3>
    <label class="csv-file">관절 CSV 선택<input type="file" accept=".csv,text/csv" data-csv-file="${key}"></label>
    <label class="csv-aspect">원본 화면 비율
      <select data-csv-aspect="${key}"><option value="16:9">가로 16:9</option><option value="9:16">세로 9:16</option>
        <option value="4:3">4:3</option><option value="1:1">정사각형 1:1</option></select>
    </label>
    <div class="csv-field"><canvas aria-label="${LABEL[key]} 아바타"></canvas><span data-pose-status></span></div>
    <label class="csv-scrub">재생 위치 <output data-position>0.00초</output>
      <input type="range" min="0" max="0" step="0.01" value="0" data-csv-scrub="${key}" aria-label="${LABEL[key]} 재생 위치">
    </label>
    <div class="upload-sync-start">
      <button type="button" class="button secondary small" data-op="solo">재생</button>
      <button type="button" class="button secondary small" data-op="mark">여기를 시작점으로</button>
      <span>시작점 <output data-start>0.00초</output></span>
      <button type="button" class="button ghost small" data-op="earlier" aria-label="${LABEL[key]} 시작점 0.1초 앞당기기">−0.1초</button>
      <button type="button" class="button ghost small" data-op="later" aria-label="${LABEL[key]} 시작점 0.1초 늦추기">+0.1초</button>
    </div>
  </section>`;
}

function createDialog() {
  for (const [name, flag] of [['video_alignment.css','videoAlignment'],['csv_alignment.css','csvAlignment']]) {
    const href = new URL(`../../css/${name}`, import.meta.url).href;
    if (![...document.querySelectorAll('link[rel=stylesheet]')].some(link => link.href === href)) {
      const link = document.createElement('link');
      link.rel = 'stylesheet'; link.href = href; link.dataset[flag] = ''; document.head.append(link);
    }
  }
  const modal = document.createElement('dialog');
  modal.className = 'upload-sync-dialog csv-alignment';
  modal.setAttribute('aria-labelledby','csv-align-title');
  modal.innerHTML = `<header class="upload-sync-head"><h2 id="csv-align-title">관절 CSV 두 개 비교</h2>
    <button type="button" data-op="close" class="icon-btn" aria-label="관절 CSV 비교 닫기">×</button></header>
    <p class="upload-sync-guide">기준과 플레이어의 관절 CSV를 하나씩 선택하세요. 첫 관절 기록이 0초예요. CSV에는 화면 비율이 없어 처음에는 가로 16:9로 보여줘요. 세로로 촬영한 파일은 비율을 바꿔 주세요.</p>
    <div class="upload-sync-pair">${SIDES.map(card).join('')}</div>
    <div class="upload-sync-methods">
      <label><input data-enabled type="checkbox" checked> 시작점 보정 사용</label>
      <label><input data-mirror type="checkbox"> 플레이어 좌우 반전</label>
      <button class="button secondary small" type="button" data-op="search">동작으로 구간 찾기</button>
    </div>
    <div class="upload-sync-options" data-options></div>
    <label class="upload-sync-length">비교 길이
      <select data-length><option value="all">각 기록 끝까지</option><option value="common">겹치는 만큼</option>
      <option value="5">5초</option><option value="10">10초</option><option value="20">20초</option>
      <option value="chosen" hidden>선택한 후보 구간</option></select></label>
    <p data-range class="upload-sync-summary"></p>
    <div class="csv-actions">
      <button class="button secondary small" type="button" data-op="pair">맞춰서 재생</button>
      <button class="button secondary small" type="button" data-op="trial">보정 전·후 점수 비교</button>
      <button class="button primary small" type="button" data-op="grade">구간 채점</button>
      <button class="button ghost small" type="button" data-op="download">시간별 점수 CSV 저장</button>
    </div>
    <p data-result class="upload-sync-summary" role="status"></p><p data-status class="upload-sync-status" role="status"></p>`;
  document.body.append(modal);
  const $ = selector => modal.querySelector(selector);
  const source = key => $(`[data-side="${key}"]`);
  const tracks = {reference:null, player:null};
  const errors = {reference:'',player:''};
  const loading = {reference:false,player:false};
  const versions = {reference:0, player:0};
  const starts = {reference:0, player:0};
  const cursor = {reference:0, player:0};
  let generation = 0, busy = false, candidates = [], chosenDuration = 0, resultCsv = null;
  let run = null, raf = 0;
  const enabled = () => $('[data-enabled]').checked;
  const start = key => enabled() ? starts[key] : 0;
  const ready = () => SIDES.every(key => tracks[key]);
  const alignedMirror = () => $('[data-mirror]').checked;
  function aspect(key) {
    const [w,h] = source(key).querySelector('[data-csv-aspect]').value.split(':').map(Number);
    return w/h;
  }
  const message = text => { $('[data-status]').textContent = text; };
  function common() {
    return ready() ? Math.max(0, Math.min(...SIDES.map(key => tracks[key].duration - start(key)))) : 0;
  }
  function duration() {
    const mode = $('[data-length]').value;
    if (!enabled() || mode === 'all') return null;
    if (mode === 'common') return common();
    return Math.min(common(), mode === 'chosen' ? chosenDuration : Number(mode));
  }
  function draw(key) {
    const node = source(key), track = tracks[key];
    const canvas = node.querySelector('canvas');
    const pose = track ? poseAt(track.poses, cursor[key]) : null;
    if (modal.open) drawAvatar(canvas, pose, {theme:key, aspect:aspect(key), mirror:key === 'player' && alignedMirror()});
    node.querySelector('[data-pose-status]').textContent = track ? (hasAvatar(pose) ? '' : '이 시각에 인식된 관절이 부족해요.')
      : errors[key] || (loading[key] ? '관절 기록을 읽고 있어요…' : '관절 CSV를 선택하세요.');
    node.querySelector('[data-position]').textContent = timeLabel(cursor[key]);
    node.querySelector('[data-csv-scrub]').value = cursor[key];
  }
  function controls() {
    const can = ready(), on = enabled();
    for (const key of SIDES) {
      const node = source(key), track = tracks[key];
      node.querySelector('[data-start]').textContent = timeLabel(start(key));
      node.querySelector('[data-csv-scrub]').disabled = !track;
      node.querySelector('[data-csv-scrub]').max = track?.end || 0;
      for (const button of node.querySelectorAll('[data-op]')) {
        button.disabled = !track || (!on && button.dataset.op !== 'solo');
      }
      node.querySelector('[data-op=solo]').textContent = run?.mode === key ? '일시정지' : '재생';
    }
    $('[data-op=pair]').disabled = !can;
    $('[data-op=pair]').textContent = run?.mode === 'pair' ? '동시 재생 멈춤' : '맞춰서 재생';
    $('[data-op=search]').disabled = !can || !on || busy;
    $('[data-op=trial]').disabled = !can || !on || busy;
    $('[data-op=grade]').disabled = !can || busy;
    $('[data-op=download]').disabled = !resultCsv;
    $('[data-length]').disabled = !on || !can;
    for (const btn of $('[data-options]').children) btn.disabled = !on;
    $('[data-range]').textContent = can ? `기준 ${timeLabel(start('reference'))} ↔ 플레이어 ${timeLabel(start('player'))} · ${duration() === null ? '각 기록 끝까지 채점' : timeLabel(duration()) + ' 구간 채점'}` : '';
  }
  function invalidate() {
    generation++;
    busy = false;
    resultCsv = null;
    $('[data-result]').textContent = '';
    message('');
  }
  function stop() {
    if (!run) return;
    cancelAnimationFrame(raf);
    run = null;
    controls();
  }
  function tick(now) {
    if (!run) return;
    if (document.hidden || !modal.open) { stop(); return; }
    if (now - run.paint < 1000/30) { raf = requestAnimationFrame(tick); return; }
    run.paint = now;
    const elapsed = Math.min(run.limit, (now - run.clock)/1000);
    for (const key of run.keys) { cursor[key] = run.origin[key] + elapsed; draw(key); }
    if (elapsed >= run.limit) { stop(); return; }
    raf = requestAnimationFrame(tick);
  }
  function play(mode) {
    if (run?.mode === mode) { stop(); return; }
    stop();
    const pair = mode === 'pair', keys = pair ? SIDES : [mode];
    if (!keys.every(key => tracks[key])) return;
    const origin = {};
    for (const key of keys) {
      origin[key] = pair ? start(key) : cursor[key] >= tracks[key].end ? 0 : cursor[key];
      cursor[key] = origin[key]; draw(key);
    }
    const end = Math.min(...keys.map(key => tracks[key].end - origin[key]));
    const limit = pair ? Math.min(end, duration() ?? end) : end;
    if (limit <= 0) return;
    run = {mode, keys, origin, limit, clock:performance.now(), paint:-Infinity};
    controls(); raf = requestAnimationFrame(tick);
  }
  function clearChoices() {
    candidates = [];
    $('[data-options]').replaceChildren();
  }
  function setStart(key, desired) {
    const ceiling = tracks[key].poses.at(-2).time;
    starts[key] = Math.min(ceiling, Math.max(0, Math.round(desired*1000)/1000));
    cursor[key] = starts[key]; draw(key);
  }
  async function readFile(key, file) {
    if (!file) return;
    const version = ++versions[key];
    stop(); invalidate(); clearChoices();
    $('[data-length]').value = 'all';
    $('[data-length] [value=chosen]').hidden = true;
    $('[data-mirror]').checked = false;
    source(key).querySelector('[data-csv-aspect]').value='16:9';
    tracks[key] = null; errors[key] = ''; loading[key] = true; cursor[key] = starts[key] = 0;
    controls(); draw(key);
    try {
      const response = await postWithTracks('/api/dance/pose-preview', {video:file});
      const data = await response.json();
      if (versions[key] !== version) return;
      if (!response.ok) throw new Error(data.error || '관절 기록을 열 수 없어요.');
      const poses = decodeUploadedPoses(data.poses);
      if (poses.length < 2) throw new Error('시간이 서로 다른 관절 기록이 두 개 이상 필요해요.');
      const end = poses.at(-1).time;
      tracks[key] = {file, poses, end, duration:Number(data.duration) || end};
    } catch (error) {
      if (versions[key] === version) errors[key] = error.message;
    } finally {
      if (versions[key] === version) {
        loading[key] = false; controls(); draw(key);
      }
    }
  }
  function fields() {
    const form = new FormData();
    form.set('reference_start', start('reference')); form.set('player_start', start('player'));
    form.set('mirror', String(alignedMirror()));
    form.set('reference_aspect', aspect('reference')); form.set('player_aspect', aspect('player'));
    if (duration() !== null) form.set('duration', duration());
    return form;
  }
  async function request(op) {
    if (!ready() || busy) return;
    stop(); invalidate(); const token = generation;
    busy = true;
    if (op === 'search') clearChoices();
    controls();
    message(op === 'search' ? '두 기록에서 비슷한 동작 구간을 찾고 있어요…' : '선택한 관절 기록을 채점하고 있어요…');
    const endpoint = {search:'align-motion', trial:'try-range', grade:'csv-result'}[op];
    try {
      const response = await postWithTracks('/api/dance/'+endpoint,
        {reference:tracks.reference.file, player:tracks.player.file}, fields());
      const data = await response.json();
      if (generation !== token || !modal.open) return;
      if (!response.ok) throw new Error(data.error || '비교를 완료할 수 없어요.');
      if (op === 'search') {
        candidates = data.candidates || [];
        const host = $('[data-options]');
        candidates.forEach((c,index) => {
          const b = document.createElement('button');
          b.type='button'; b.className='button secondary small'; b.dataset.candidate=String(index);
          b.textContent=`후보 ${index+1} · 기준 ${timeLabel(c.reference_start)} ↔ 플레이어 ${timeLabel(c.player_start)} · ${timeLabel(c.duration)} · ${scoreLabel(c.score)}${c.mirror ? ' · 좌우 반전' : ''}`;
          host.append(b);
        });
        message(candidates.length ? '후보를 눌러 구간을 확인하세요.' : '지속해서 비슷한 동작을 찾지 못했어요. 시작점을 직접 선택하세요.');
      } else if (op === 'trial') {
        $('[data-result]').textContent=`0초부터 ${scoreLabel(data.off)} / 선택 위치부터 ${scoreLabel(data.on)} · ${data.duration ? '각각 '+timeLabel(data.duration) : '각 기록 끝까지'}`;
        message('');
      } else {
        resultCsv = data.timeline_csv || null;
        $('[data-result]').textContent=`채점 결과 ${scoreLabel(data.score)}`;
        message(resultCsv ? '시간별 점수 CSV를 저장할 수 있어요.' : '');
      }
    } catch (error) {
      if (generation === token) message(error.message);
    } finally {
      if (generation === token) {busy = false; controls();}
    }
  }
  modal.addEventListener('change', event => {
    const e=event.target;
    if (e.dataset.csvFile) { readFile(e.dataset.csvFile, e.files[0]); return; }
    if (e.dataset.csvAspect) {
      stop(); invalidate(); clearChoices(); draw(e.dataset.csvAspect); controls(); return;
    }
    if (e.matches('[data-enabled],[data-length],[data-mirror]')) {
      stop(); invalidate();
      if (e.matches('[data-enabled]')) for (const key of SIDES) cursor[key]=start(key);
      SIDES.forEach(draw); controls();
    }
  });
  modal.addEventListener('input', event => {
    const key=event.target.dataset.csvScrub;
    if (key && tracks[key]) { stop(); cursor[key]=Number(event.target.value); draw(key); }
  });
  modal.addEventListener('click', event => {
    const button=event.target.closest('button');
    if (!button || button.disabled) return;
    const op=button.dataset.op, key=button.closest('[data-side]')?.dataset.side;
    if (op==='close') {modal.close(); return;}
    if (op==='pair' || op==='solo') {play(op==='pair'?'pair':key);return;}
    if (button.dataset.candidate!==undefined) {
      const c=candidates[Number(button.dataset.candidate)];
      if (!c || !enabled()) return;
      stop(); invalidate(); $('[data-mirror]').checked=Boolean(c.mirror);
      setStart('reference',c.reference_start); setStart('player',c.player_start);
      chosenDuration=c.duration; const option=$('[data-length] [value=chosen]');
      option.hidden=false; option.textContent='선택한 후보 '+timeLabel(c.duration);
      $('[data-length]').value='chosen'; SIDES.forEach(draw); controls(); return;
    }
    if (['mark','earlier','later'].includes(op) && tracks[key] && enabled()) {
      stop(); invalidate();
      setStart(key, op==='mark'?cursor[key]:starts[key]+(op==='later'?.1:-.1));
      controls(); return;
    }
    if (op==='download' && resultCsv) {
      const url=URL.createObjectURL(new Blob(['\ufeff',resultCsv.replace(/^\ufeff/, '')],{type:'text/csv;charset=utf-8'}));
      const a=document.createElement('a'); a.href=url; a.download='BeatSync_관절CSV_시간별점수.csv'; a.click();
      setTimeout(()=>URL.revokeObjectURL(url),30000); return;
    }
    if (['search','trial','grade'].includes(op)) request(op);
  });
  modal.addEventListener('close', () => {stop(); invalidate(); controls();});
  document.addEventListener('visibilitychange', () => {if (document.hidden) stop();});
  window.addEventListener('resize', () => {if(modal.open) SIDES.forEach(draw);});
  return () => {
    if (!modal.open) modal.showModal();
    SIDES.forEach(draw); controls();
  };
}

export function openCsvAlignment() {
  if (!dialog) dialog = createDialog();
  dialog();
}
