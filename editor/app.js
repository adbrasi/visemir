'use strict';
// Editor do visemir. A boca é composta aqui no canvas com a mesma conta da exportação:
// pixel no frame = H[f] · T(correção do tracking em f + deslocamento da boca) · pixel na referência.

const $ = (s) => document.querySelector(s);
const api = async (method, url, body, raw) => {
  const r = await fetch(url, { method, body: raw ? body : body && JSON.stringify(body),
    headers: raw ? { 'Content-Type': 'image/png' } : body ? { 'Content-Type': 'application/json' } : {} });
  const d = r.headers.get('Content-Type')?.includes('json') ? await r.json() : null;
  if (!r.ok) throw new Error(d?.error || `${r.status} em ${url}`);
  return d;
};
const loadImg = (src) => new Promise((ok, no) => { const i = new Image(); i.onload = () => ok(i); i.onerror = () => no(new Error(`não carregou ${src}`)); i.src = src; });

let I;                 // /api/info
let refImg;            // imagem de referência do set
let S, X0, Y0;         // recorte da boca na referência
const frames = [];     // Image por frame
const tiles = {};      // tiles[name][k] = Image (recorte SxS)
const masks = {};      // masks[name][k] = Uint8ClampedArray(S*S), 0..255
const sprites = {};    // sprites[name] = canvas SxS RGBA (boca ativa com a máscara como alfa)
const ui = { f: 0, sel: 'ALL', mode: 'move', brush: 'paint', playing: false, showOrig: false,
             z: 1, tx: 0, ty: 0, undo: [], dirty: false };
const view = $('#view'), vctx = view.getContext('2d');
const tl = $('#timeline'), tctx = tl.getContext('2d');

// ------------------------------------------------------------------ matemática (afim 2x3: a b c d e f, x' = a x + b y + c)
const mul = (A, B) => [A[0] * B[0] + A[1] * B[3], A[0] * B[1] + A[1] * B[4], A[0] * B[2] + A[1] * B[5] + A[2],
                       A[3] * B[0] + A[4] * B[3], A[3] * B[1] + A[4] * B[4], A[3] * B[2] + A[4] * B[5] + A[5]];
const inv = (A) => { const det = A[0] * A[4] - A[1] * A[3];
  return [A[4] / det, -A[1] / det, (A[1] * A[5] - A[4] * A[2]) / det, -A[3] / det, A[0] / det, (A[3] * A[2] - A[0] * A[5]) / det]; };
const ap = (A, x, y) => [A[0] * x + A[1] * y + A[2], A[3] * x + A[4] * y + A[5]];
const tr = (dx, dy) => [1, 0, dx, 0, 1, dy];
const V = () => [ui.z, 0, ui.tx, 0, ui.z, ui.ty];

function corr(f) {  // correção do tracking no frame f: linear entre keyframes, constante fora
  const ks = I.state.keys.slice().sort((a, b) => a.f - b.f);
  if (!ks.length) return [0, 0];
  if (f <= ks[0].f) return [ks[0].dx, ks[0].dy];
  for (let i = 1; i < ks.length; i++) if (f <= ks[i].f) {
    const a = ks[i - 1], b = ks[i], t = (f - a.f) / (b.f - a.f);
    return [a.dx + (b.dx - a.dx) * t, a.dy + (b.dy - a.dy) * t];
  }
  const l = ks[ks.length - 1]; return [l.dx, l.dy];
}
const keyAt = (f) => I.state.keys.find((k) => k.f === f);
function mouthAt(f) {  // qual boca aparece no frame f
  if (ui.sel !== 'ALL') return ui.sel;
  const seq = I.state.sequence.split(',').map((s) => s.trim().toUpperCase()).filter(Boolean);
  return seq.length ? seq[Math.floor(f / Math.max(1, +I.state.hold)) % seq.length] : I.rest;
}
function mouthM(f, name) {  // referência -> frame para a boca `name` no frame f
  const g = corr(f), o = I.state.offsets[name] || [0, 0];
  return mul(I.H[f], tr(g[0] + o[0], g[1] + o[1]));
}

// ------------------------------------------------------------------ carga
async function boot() {
  I = await api('GET', '/api/info');
  [X0, Y0, S] = I.det.crop;
  $('#setPath').textContent = `${I.set} · ${I.video}`;
  $('#setPath').title = `bocas de ${I.set}, no vídeo ${I.video}`;
  status(`carregando ${I.n} frames…`);
  refImg = await loadImg('/ref');
  await Promise.all(Array.from({ length: I.n }, (_, i) => loadImg(`/frame/${i}`).then((im) => { frames[i] = im; })));
  for (const n of I.names) { tiles[n] = {}; masks[n] = {}; await loadCand(n, I.state.active[n]); }
  buildMouthList();
  $('#seq').value = I.state.sequence; $('#hold').value = I.state.hold; $('#rotate').checked = I.state.rotate;
  ui.f = I.ref_frame; fitFace(); syncUI(); status('salvo');
  addEventListener('resize', () => { resize(); draw(); });
  resize(); draw();
}

async function loadCand(name, k) {
  if (!tiles[name][k]) {
    const [t, m] = await Promise.all([loadImg(`/tile/${name}/${k}?v=${Date.now()}`), loadImg(`/mask/${name}/${k}?v=${Date.now()}`)]);
    tiles[name][k] = t;
    const c = document.createElement('canvas'); c.width = c.height = S;
    const x = c.getContext('2d'); x.drawImage(m, 0, 0, S, S);
    const d = x.getImageData(0, 0, S, S).data, a = new Uint8ClampedArray(S * S);
    for (let i = 0; i < S * S; i++) a[i] = d[i * 4];
    masks[name][k] = a;
  }
  if (I.state.active[name] === k) rebuildSprite(name);
}

function rebuildSprite(name) {
  const k = I.state.active[name], a = masks[name][k];
  const c = sprites[name] || (sprites[name] = document.createElement('canvas')); c.width = c.height = S;
  const x = c.getContext('2d'); x.clearRect(0, 0, S, S); x.drawImage(tiles[name][k], 0, 0, S, S);
  const id = x.getImageData(0, 0, S, S);
  for (let i = 0; i < S * S; i++) id.data[i * 4 + 3] = a[i];
  x.putImageData(id, 0, 0);
  const t = document.querySelector(`.mouth[data-name="${name}"] canvas`); if (t) drawThumb(t, name);
}

function drawThumb(c, name, k = I.state.active[name]) {  // a boca sobre a referência, no recorte
  const x = c.getContext('2d'); c.width = c.height = 112;
  x.drawImage(refImg, X0, Y0, S, S, 0, 0, 112, 112);
  if (k === I.state.active[name]) x.drawImage(sprites[name], 0, 0, 112, 112);
  else { const t = document.createElement('canvas'); t.width = t.height = S; const tx = t.getContext('2d');
    tx.drawImage(tiles[name][k], 0, 0); const id = tx.getImageData(0, 0, S, S);
    for (let i = 0; i < S * S; i++) id.data[i * 4 + 3] = masks[name][k][i]; tx.putImageData(id, 0, 0); x.drawImage(t, 0, 0, 112, 112); }
}

function buildMouthList() {
  const box = $('#mouthList'); box.innerHTML = '';
  I.names.forEach((n, i) => {
    const b = document.createElement('button'); b.className = 'mouth'; b.dataset.name = n;
    b.innerHTML = `<canvas class="thumb"></canvas><span class="label"><b>${n}</b><small>${I.descriptions[n]}</small></span><span class="key">${i + 1}</span>`;
    box.appendChild(b); drawThumb(b.querySelector('canvas'), n);
  });
  document.querySelectorAll('.mouth').forEach((b) => b.addEventListener('click', () => select(b.dataset.name)));
}

// ------------------------------------------------------------------ desenho
function resize() {
  const r = view.getBoundingClientRect(), d = devicePixelRatio || 1;
  view.width = r.width * d; view.height = r.height * d; vctx.setTransform(d, 0, 0, d, 0, 0);
  const tr_ = tl.getBoundingClientRect(); tl.width = tr_.width * d; tl.height = tr_.height * d; tctx.setTransform(d, 0, 0, d, 0, 0);
}

function draw() {
  const r = view.getBoundingClientRect(), f = ui.f;
  vctx.save(); vctx.setTransform(devicePixelRatio, 0, 0, devicePixelRatio, 0, 0);
  vctx.fillStyle = '#0b0c0e'; vctx.fillRect(0, 0, r.width, r.height);
  const v = V(); vctx.setTransform(...dpr(v)); vctx.imageSmoothingEnabled = ui.z < 4;
  vctx.drawImage(frames[f], 0, 0);
  const name = mouthAt(f);
  if (!ui.showOrig && name !== I.rest && sprites[name]) {
    const M = mul(v, mouthM(f, name));
    vctx.setTransform(...dpr(M)); vctx.drawImage(sprites[name], X0, Y0);
    if (ui.mode === 'mask' && ui.sel !== 'ALL') {
      vctx.globalAlpha = 0.42; vctx.drawImage(maskTint(name), X0, Y0); vctx.globalAlpha = 1;
      vctx.strokeStyle = 'rgba(255,63,210,.55)'; vctx.lineWidth = 1 / Math.hypot(M[0], M[3]);
      vctx.strokeRect(X0, Y0, S, S);
    }
  }
  if (ui.cursor && ui.mode === 'mask' && ui.sel !== 'ALL') {  // círculo do pincel
    const M = mul(v, mouthM(f, ui.sel)); const sc = Math.hypot(M[0], M[3]);
    vctx.setTransform(devicePixelRatio, 0, 0, devicePixelRatio, 0, 0);
    vctx.beginPath(); vctx.arc(ui.cursor[0], ui.cursor[1], (+$('#brushSize').value / 2) * sc, 0, Math.PI * 2);
    vctx.strokeStyle = ui.brush === 'paint' ? '#ff3fd2' : '#ffffff'; vctx.lineWidth = 1.5; vctx.stroke();
  }
  vctx.restore();
  hud(); drawTimeline();
}
const dpr = (A) => { const d = devicePixelRatio || 1; return [A[0] * d, A[3] * d, A[1] * d, A[4] * d, A[2] * d, A[5] * d]; };

let tintCache = {};
function maskTint(name) {
  const key = `${name}:${I.state.active[name]}:${ui.maskRev || 0}`;
  if (tintCache.key === key) return tintCache.c;
  const c = document.createElement('canvas'); c.width = c.height = S; const x = c.getContext('2d');
  const id = x.createImageData(S, S), a = masks[name][I.state.active[name]];
  for (let i = 0; i < S * S; i++) { id.data[i * 4] = 255; id.data[i * 4 + 1] = 63; id.data[i * 4 + 2] = 210; id.data[i * 4 + 3] = a[i]; }
  x.putImageData(id, 0, 0); tintCache = { key, c }; return c;
}

function hud() {
  const f = ui.f, cc = I.cc[f], g = corr(f), name = mouthAt(f);
  const t = (f / I.fps).toFixed(2);
  const lines = [`frame ${f} / ${I.n - 1}   ${t} s   boca ${name}${ui.showOrig ? '   (original)' : ''}`,
    `semelhança com a referência ${cc.toFixed(2)}${cc < 0.75 ? '  confira o encaixe' : ''}   correção ${g[0].toFixed(2)}, ${g[1].toFixed(2)} px${keyAt(f) ? '  ◆' : ''}`];
  $('#hud').textContent = lines.join('\n');
  $('#frameLabel').textContent = `${String(f).padStart(String(I.n - 1).length, '0')} / ${I.n - 1}`;
}

function ccColor(c) { return c >= 0.85 ? '#3fae6b' : c >= 0.75 ? '#d9a23a' : '#d9534f'; }
function drawTimeline() {
  const w = tl.getBoundingClientRect().width, h = 64, n = I.n, bw = w / n;
  tctx.clearRect(0, 0, w, h); tctx.fillStyle = '#121316'; tctx.fillRect(0, 0, w, h);
  for (let f = 0; f < n; f++) { tctx.fillStyle = ccColor(I.cc[f]); tctx.fillRect(f * bw, 0, Math.ceil(bw), 8); }
  tctx.font = '10px ui-monospace, Consolas, monospace'; tctx.textBaseline = 'middle';
  let last = null, start = 0;  // blocos da sequência
  for (let f = 0; f <= n; f++) {
    const m = f < n ? mouthAt(f) : null;
    if (m !== last) {
      if (last !== null) {
        tctx.fillStyle = last === I.rest ? '#1d1f24' : '#262a31'; tctx.fillRect(start * bw + 0.5, 12, (f - start) * bw - 1, 22);
        if ((f - start) * bw > 18) { tctx.fillStyle = last === I.rest ? '#5d626b' : '#b9bdc5'; tctx.fillText(last === I.rest ? '·' : last, start * bw + 4, 23); }
      }
      last = m; start = f;
    }
  }
  tctx.strokeStyle = '#2e323a'; tctx.beginPath(); tctx.moveTo(0, 46.5); tctx.lineTo(w, 46.5); tctx.stroke();
  for (const k of I.state.keys) {  // keyframes
    const x = (k.f + 0.5) * bw; tctx.save(); tctx.translate(x, 46); tctx.rotate(Math.PI / 4);
    tctx.fillStyle = '#f2b84b'; tctx.fillRect(-4, -4, 8, 8); tctx.restore();
  }
  const x = (ui.f + 0.5) * bw; tctx.fillStyle = '#ffffff'; tctx.fillRect(x - 1, 0, 2, h);
}

// ------------------------------------------------------------------ estado, salvar, desfazer
function snapshot() { return JSON.stringify({ keys: I.state.keys, offsets: I.state.offsets }); }
function pushUndo(entry) { ui.undo.push(entry || { type: 'state', s: snapshot() }); if (ui.undo.length > 200) ui.undo.shift(); }
let saveT;
async function postState() {  // a resposta traz as transformações da colagem (mudam com o giro)
  clearTimeout(saveT);
  const r = await api('POST', '/api/state', { keys: I.state.keys, rotate: I.state.rotate, offsets: I.state.offsets,
    active: I.state.active, sequence: I.state.sequence, hold: +I.state.hold });
  I.H = r.H; ui.dirty = false; status('salvo');
}
function save() {
  ui.dirty = true; status('salvando…'); clearTimeout(saveT);
  saveT = setTimeout(() => postState().catch((e) => status(`erro ao salvar: ${e.message}`, true)), 300);
}
function status(t, bad) { const s = $('#saveStatus'); s.textContent = t; s.style.color = bad ? 'var(--bad)' : ''; }
async function undo() {
  const u = ui.undo.pop(); if (!u) return;
  if (u.type === 'state') { Object.assign(I.state, JSON.parse(u.s)); save(); }
  else { masks[u.name][u.k].set(u.data); await putMask(u.name, u.k); }
  syncUI(); draw();
}

// ------------------------------------------------------------------ seleção e painéis
function select(name) {
  ui.sel = name;
  if (name === 'ALL' && ui.mode === 'mask') setMode('move');
  document.querySelectorAll('.mouth').forEach((b) => b.classList.toggle('on', b.dataset.name === name));
  syncUI(); draw();
}
function setMode(m) {
  if (m === 'mask' && ui.sel === 'ALL') { flash('Escolha uma boca para editar a máscara'); return; }
  ui.mode = m; document.querySelectorAll('#modeSeg button').forEach((b) => b.classList.toggle('on', b.dataset.mode === m));
  view.classList.toggle('mask', m === 'mask'); syncUI(); draw();
}
function curPos() {
  if (ui.sel === 'ALL') return corr(ui.f);
  return I.state.offsets[ui.sel];
}
function syncUI() {
  const all = ui.sel === 'ALL';
  $('#posGroup').hidden = ui.mode !== 'move'; $('#maskGroup').hidden = ui.mode !== 'mask';
  $('#genGroup').hidden = all; $('#keyRow').hidden = !all;
  $('#posTitle').textContent = all ? 'Tracking (todas as bocas)' : `Posição da boca ${ui.sel}`;
  $('#posHint').textContent = all
    ? 'Arraste a boca no vídeo para corrigir o tracking neste frame. Cria keyframe; entre keyframes o ajuste é interpolado.'
    : 'Arraste para corrigir onde esta boca foi desenhada. Vale para o vídeo inteiro.';
  const p = curPos(); $('#dx').value = (+p[0]).toFixed(2); $('#dy').value = (+p[1]).toFixed(2);
  $('#toggleKey').classList.toggle('primary', !!keyAt(ui.f));
  $('#toggleKey').textContent = keyAt(ui.f) ? '◆ Remover keyframe' : '◆ Keyframe aqui';
  $('#brushSizeVal').textContent = $('#brushSize').value; $('#brushHardVal').textContent = $('#brushHard').value;
  if (!all) buildCands();
}
function buildCands() {
  const n = ui.sel, box = $('#cands'); box.innerHTML = '';
  for (let k = 0; k < I.counts[n]; k++) {
    const b = document.createElement('button'); b.className = k === I.state.active[n] ? 'on' : '';
    b.title = k === 0 ? 'Versão do grid original' : `Versão ${k}`;
    b.innerHTML = `<canvas></canvas><span>${k}</span>`; box.appendChild(b);
    const c = b.querySelector('canvas');
    if (tiles[n][k]) drawThumb(c, n, k); else loadCand(n, k).then(() => drawThumb(c, n, k));
    b.addEventListener('click', async () => { await loadCand(n, k); I.state.active[n] = k; rebuildSprite(n); save(); syncUI(); draw(); });
  }
  $('#regenHint').textContent = `${I.model} · de 40 s a 2 min · ≈ US$ 0,09`;
}

function setPos(dx, dy, live) {  // valor absoluto de X/Y no painel
  if (ui.sel === 'ALL') {
    let k = keyAt(ui.f);
    if (!k) { k = { f: ui.f, dx: 0, dy: 0 }; I.state.keys.push(k); }
    k.dx = dx; k.dy = dy;
  } else I.state.offsets[ui.sel] = [dx, dy];
  if (!live) save();
  syncUI(); draw();
}
function nudge(ddx, ddy) {  // em px de tela/frame -> px da referência
  pushUndo(); const p = curPos(); const L = I.H[ui.f], Li = inv([L[0], L[1], 0, L[3], L[4], 0]);
  const d = ap(Li, ddx, ddy); setPos(+p[0] + d[0], +p[1] + d[1]);
}

// ------------------------------------------------------------------ máscara
function brushAt(sx, sy, erase) {
  const name = ui.sel, k = I.state.active[name], a = masks[name][k];
  const Fp = ap(inv(V()), sx, sy), R = ap(inv(mouthM(ui.f, name)), Fp[0], Fp[1]);
  const cx = R[0] - X0, cy = R[1] - Y0, rad = +$('#brushSize').value / 2, hard = +$('#brushHard').value;
  const x0 = Math.max(0, Math.floor(cx - rad - 1)), x1 = Math.min(S - 1, Math.ceil(cx + rad + 1));
  const y0 = Math.max(0, Math.floor(cy - rad - 1)), y1 = Math.min(S - 1, Math.ceil(cy + rad + 1));
  for (let y = y0; y <= y1; y++) for (let x = x0; x <= x1; x++) {
    const d = Math.hypot(x + 0.5 - cx, y + 0.5 - cy) / Math.max(rad, 0.5);
    if (d >= 1) continue;
    const v = d <= hard ? 1 : 1 - (d - hard) / (1 - hard);
    const i = y * S + x;
    a[i] = erase ? Math.min(a[i], 255 * (1 - v)) : Math.max(a[i], 255 * v);
  }
}
async function putMask(name, k) {
  const c = document.createElement('canvas'); c.width = c.height = S; const x = c.getContext('2d');
  const id = x.createImageData(S, S), a = masks[name][k];
  for (let i = 0; i < S * S; i++) { id.data[i * 4] = id.data[i * 4 + 1] = id.data[i * 4 + 2] = a[i]; id.data[i * 4 + 3] = 255; }
  x.putImageData(id, 0, 0);
  const blob = await new Promise((ok) => c.toBlob(ok, 'image/png'));
  ui.maskRev = (ui.maskRev || 0) + 1; rebuildSprite(name);
  try { await api('PUT', `/mask/${name}/${k}`, blob, true); status('salvo'); } catch (e) { status(`erro ao salvar máscara: ${e.message}`, true); }
}
async function maskOp(op) {
  const name = ui.sel, k = I.state.active[name];
  pushUndo({ type: 'mask', name, k, data: masks[name][k].slice() });
  try { await api('POST', `/mask/${name}/${k}/${op}`); } catch (e) { flash(e.message); return; }
  delete tiles[name][k]; await loadCand(name, k); ui.maskRev = (ui.maskRev || 0) + 1; draw();
}

// ------------------------------------------------------------------ interação no canvas
let drag = null;
view.addEventListener('contextmenu', (e) => e.preventDefault());
view.addEventListener('pointerdown', (e) => {
  view.setPointerCapture(e.pointerId);
  const pan = e.button === 1 || e.button === 2 || (e.button === 0 && e.shiftKey);
  if (pan) { drag = { kind: 'pan', x: e.offsetX, y: e.offsetY, tx: ui.tx, ty: ui.ty }; return; }
  if (e.button !== 0) return;
  if (ui.mode === 'mask' && ui.sel !== 'ALL') {
    const name = ui.sel, k = I.state.active[name];
    pushUndo({ type: 'mask', name, k, data: masks[name][k].slice() });
    drag = { kind: 'paint', last: [e.offsetX, e.offsetY], erase: ui.brush === 'erase' || e.altKey };
    brushAt(e.offsetX, e.offsetY, drag.erase); ui.maskRev = (ui.maskRev || 0) + 1; rebuildSprite(name); draw();
  } else {
    if (mouthAt(ui.f) === I.rest && ui.sel === 'ALL') flash('Este frame mostra a boca original (REST); escolha uma boca para ver o ajuste');
    pushUndo(); const p = curPos();
    drag = { kind: 'move', x: e.offsetX, y: e.offsetY, p: [+p[0], +p[1]] };
  }
});
view.addEventListener('pointermove', (e) => {
  ui.cursor = [e.offsetX, e.offsetY];
  if (!drag) { if (ui.mode === 'mask') draw(); return; }
  if (drag.kind === 'pan') { ui.tx = drag.tx + e.offsetX - drag.x; ui.ty = drag.ty + e.offsetY - drag.y; draw(); return; }
  if (drag.kind === 'paint') {
    const [lx, ly] = drag.last, steps = Math.max(1, Math.ceil(Math.hypot(e.offsetX - lx, e.offsetY - ly) / 2));
    for (let i = 1; i <= steps; i++) brushAt(lx + (e.offsetX - lx) * i / steps, ly + (e.offsetY - ly) * i / steps, drag.erase);
    drag.last = [e.offsetX, e.offsetY]; ui.maskRev = (ui.maskRev || 0) + 1; rebuildSprite(ui.sel); draw(); return;
  }
  const L = I.H[ui.f], Li = inv([L[0], L[1], 0, L[3], L[4], 0]);
  const d = ap(Li, (e.offsetX - drag.x) / ui.z, (e.offsetY - drag.y) / ui.z);
  setPos(drag.p[0] + d[0], drag.p[1] + d[1], true);
});
view.addEventListener('pointerup', () => {
  if (drag?.kind === 'paint') putMask(ui.sel, I.state.active[ui.sel]);
  if (drag?.kind === 'move') save();
  drag = null;
});
view.addEventListener('pointerleave', () => { ui.cursor = null; draw(); });
view.addEventListener('wheel', (e) => {
  e.preventDefault(); const k = Math.exp(-e.deltaY * 0.0015), z = Math.min(64, Math.max(0.1, ui.z * k));
  ui.tx = e.offsetX - (e.offsetX - ui.tx) * (z / ui.z); ui.ty = e.offsetY - (e.offsetY - ui.ty) * (z / ui.z); ui.z = z; draw();
}, { passive: false });

function fitFace() {
  const r = view.getBoundingClientRect(); const c = ap(I.H[ui.f], X0 + S / 2, Y0 + S / 2);
  ui.z = Math.min(r.width, r.height) * 0.8 / S; ui.tx = r.width / 2 - c[0] * ui.z; ui.ty = r.height / 2 - c[1] * ui.z; draw();
}
function fitAll() {
  const r = view.getBoundingClientRect(), [w, h] = I.size;
  ui.z = Math.min(r.width / w, r.height / h) * 0.95; ui.tx = (r.width - w * ui.z) / 2; ui.ty = (r.height - h * ui.z) / 2; draw();
}

// ------------------------------------------------------------------ linha do tempo e reprodução
function goto(f) { ui.f = Math.max(0, Math.min(I.n - 1, f)); syncUI(); draw(); }
let tdrag = false;
const tlFrame = (e) => Math.floor(e.offsetX / tl.getBoundingClientRect().width * I.n);
tl.addEventListener('pointerdown', (e) => { tdrag = true; tl.setPointerCapture(e.pointerId); stop(); goto(tlFrame(e)); });
tl.addEventListener('pointermove', (e) => { if (tdrag) goto(tlFrame(e)); });
tl.addEventListener('pointerup', () => { tdrag = false; });

let raf, t0, f0;
function play() {
  ui.playing = true; $('#play').textContent = '❚❚'; t0 = performance.now(); f0 = ui.f;
  const tick = (t) => { if (!ui.playing) return; const f = (f0 + Math.floor((t - t0) / 1000 * I.fps)) % I.n;
    if (f !== ui.f) { ui.f = f; draw(); } raf = requestAnimationFrame(tick); };
  raf = requestAnimationFrame(tick);
}
function stop() { if (!ui.playing) return; ui.playing = false; cancelAnimationFrame(raf); $('#play').textContent = '▶'; syncUI(); draw(); }
$('#play').addEventListener('click', () => (ui.playing ? stop() : play()));

// ------------------------------------------------------------------ botões e campos
document.querySelectorAll('#modeSeg button').forEach((b) => b.addEventListener('click', () => setMode(b.dataset.mode)));
document.querySelectorAll('#brushSeg button').forEach((b) => b.addEventListener('click', () => setBrush(b.dataset.brush)));
function setBrush(m) { ui.brush = m; document.querySelectorAll('#brushSeg button').forEach((b) => b.classList.toggle('on', b.dataset.brush === m)); draw(); }
document.querySelectorAll('[data-op]').forEach((b) => b.addEventListener('click', () => maskOp(b.dataset.op)));
['#brushSize', '#brushHard'].forEach((s) => $(s).addEventListener('input', () => { syncUI(); draw(); }));
['#dx', '#dy'].forEach((s) => $(s).addEventListener('change', () => { pushUndo(); setPos(+$('#dx').value || 0, +$('#dy').value || 0); }));
$('#resetPos').addEventListener('click', () => { pushUndo(); setPos(0, 0); });
$('#toggleKey').addEventListener('click', toggleKey);
function toggleKey() {
  if (ui.sel !== 'ALL') return;
  pushUndo(); const k = keyAt(ui.f);
  if (k) I.state.keys = I.state.keys.filter((x) => x !== k);
  else { const g = corr(ui.f); I.state.keys.push({ f: ui.f, dx: g[0], dy: g[1] }); }
  save(); syncUI(); draw();
}
const jumpKey = (dir) => { const fs = I.state.keys.map((k) => k.f).sort((a, b) => a - b);
  const t = dir > 0 ? fs.find((f) => f > ui.f) : fs.reverse().find((f) => f < ui.f); if (t !== undefined) goto(t); };
$('#prevKey').addEventListener('click', () => jumpKey(-1));
$('#nextKey').addEventListener('click', () => jumpKey(1));
$('#fitFace').addEventListener('click', fitFace);
$('#fitAll').addEventListener('click', fitAll);
const orig = (on) => { ui.showOrig = on; $('#showOrig').classList.toggle('on', on); draw(); };
$('#showOrig').addEventListener('pointerdown', () => orig(true));
$('#showOrig').addEventListener('pointerup', () => orig(false));
$('#showOrig').addEventListener('pointerleave', () => orig(false));
$('#rotate').addEventListener('change', () => {
  I.state.rotate = $('#rotate').checked; status('salvando…');
  postState().then(draw).catch((e) => status(`erro ao salvar: ${e.message}`, true));
});
$('#seq').addEventListener('change', () => { I.state.sequence = $('#seq').value; save(); draw(); });
$('#hold').addEventListener('change', () => { I.state.hold = Math.max(1, +$('#hold').value || 1); save(); draw(); });

$('#regenBtn').addEventListener('click', async () => {
  const n = ui.sel; busy(`gerando outra versão de ${n}…`);
  try {
    const r = await api('POST', `/api/regen/${n}`, { extra: $('#regenExtra').value });
    I.counts[n] = r.count; I.state.active[n] = r.k; await loadCand(n, r.k); syncUI(); draw();
  } catch (e) { flash(`não gerou: ${e.message}`); } finally { busy(); }
});

$('#exportBtn').addEventListener('click', async () => {
  busy('exportando…');
  try {
    await flushSave();
    const r = await api('POST', '/api/export', { video: $('#exportVideo').checked });
    const box = $('#exportResult'); box.hidden = false;
    box.innerHTML = `<h3>Exportado</h3><code></code><ul>${r.files.filter((f) => !f.startsWith('sprites/') && !f.startsWith('godot/')).map((f) => `<li>${f}</li>`).join('')}<li>sprites/ e godot/ (${I.names.length} cada)</li></ul>`;
    box.querySelector('code').textContent = r.dir;
    box.scrollIntoView({ behavior: 'smooth' }); status('exportado');
  } catch (e) { flash(`exportação falhou: ${e.message}`); } finally { busy(); }
});
async function flushSave() { if (ui.dirty) await postState(); }

let busyT;
function busy(text) {  // aviso sobre o vídeo, com o tempo decorrido (gerar uma boca leva de 40 s a alguns minutos)
  clearInterval(busyT); $('#busy').hidden = !text; $('#busyText').textContent = text || '';
  if (!text) return;
  const t0 = performance.now();
  busyT = setInterval(() => { $('#busyText').textContent = `${text} ${Math.round((performance.now() - t0) / 1000)} s`; }, 1000);
}
let flashT;
function flash(t) { status(t, true); clearTimeout(flashT); flashT = setTimeout(() => status(ui.dirty ? 'salvando…' : 'salvo'), 3500); }

addEventListener('keydown', (e) => {
  if (e.target.matches('input, textarea')) return;
  const k = e.key;
  if (e.ctrlKey && k.toLowerCase() === 'z') { e.preventDefault(); undo(); return; }
  if (e.altKey && k.startsWith('Arrow')) {
    e.preventDefault(); const s = (e.shiftKey ? 1 : 0.25);
    nudge(k === 'ArrowLeft' ? -s : k === 'ArrowRight' ? s : 0, k === 'ArrowUp' ? -s : k === 'ArrowDown' ? s : 0); return;
  }
  if (k === ' ') { e.preventDefault(); ui.playing ? stop() : play(); }
  else if (k === 'ArrowLeft') { e.preventDefault(); stop(); goto(ui.f - (e.shiftKey ? 10 : 1)); }
  else if (k === 'ArrowRight') { e.preventDefault(); stop(); goto(ui.f + (e.shiftKey ? 10 : 1)); }
  else if (k === 'k' || k === 'K') toggleKey();
  else if (k === 'm' || k === 'M') setMode(ui.mode === 'move' ? 'mask' : 'move');
  else if (k === 'b' || k === 'B') setBrush('paint');
  else if (k === 'e' || k === 'E') setBrush('erase');
  else if (k === '[') { $('#brushSize').value = Math.max(1, +$('#brushSize').value - 0.5); syncUI(); draw(); }
  else if (k === ']') { $('#brushSize').value = Math.min(24, +$('#brushSize').value + 0.5); syncUI(); draw(); }
  else if (k === 'f' || k === 'F') fitFace();
  else if (k === 'g' || k === 'G') fitAll();
  else if ((k === 'o' || k === 'O') && !e.repeat) orig(true);
  else if (k === '0') select('ALL');
  else if (k >= '1' && k <= '6') select(I.names[+k - 1]);
});
addEventListener('keyup', (e) => { if (e.key === 'o' || e.key === 'O') orig(false); });
addEventListener('beforeunload', (e) => { if (ui.dirty) e.preventDefault(); });

boot().catch((e) => { status(`erro: ${e.message}`, true); console.error(e); });
