// Pembaca rontgen tulang: diagnosis 3 kelas + lokasi tulang + peta panas CAM, semuanya di browser.
const $ = (id) => document.getElementById(id);
const VIEW = 600;                                  // resolusi kanvas tampilan
const MODEL_NAMES = { SimpleCNN: 'CNN sederhana', ResNet18: 'ResNet-18', DenseNet121: 'DenseNet-121', EfficientNetB0: 'EfficientNet-B0' };
const CLASS_COLOR = ['#2f7d5b', '#c98a12', '#c0392b'];
const STOPS = [                                     // colormap per kelas: pucat -> warna kelas pekat
  [[0, [190, 245, 225]], [0.5, [80, 200, 160]], [1, [16, 110, 86]]],
  [[0, [255, 236, 170]], [0.5, [245, 175, 60]], [1, [170, 100, 10]]],
  [[0, [255, 214, 120]], [0.45, [250, 120, 50]], [1, [200, 20, 30]]],
];
const fmtPct = (v, d = 1) => (v * 100).toLocaleString('id-ID', { minimumFractionDigits: d, maximumFractionDigits: d }) + '%';
const fmtNum = (v, d = 3) => v.toLocaleString('id-ID', { minimumFractionDigits: d, maximumFractionDigits: d });
const stripNo = (s) => s.replace(/^\d+\.\s*/, '');

let ort, cfg, sessionPromise;
const state = { busy: false, pending: null, res: null, cls: 0, meta: null, geom: null };

// ---------------------------------------------------------------- boot
async function boot() {
  if (location.protocol === 'file:') return;
  ort = window.ort;
  if (!ort) throw new Error('Library onnxruntime-web (vendor/ort.wasm.min.js) tidak termuat.');
  ort.env.wasm.wasmPaths = new URL('vendor/', document.baseURI).href;
  ort.env.wasm.numThreads = self.crossOriginIsolated ? Math.min(4, navigator.hardwareConcurrency || 1) : 1;

  let res;
  try { res = await fetch('model/config.json', { cache: 'no-cache' }); } catch (e) { res = null; }
  if (!res || !res.ok) {
    setDisabled(true);
    window.showBootError('Model belum dipasang',
      '<p>File <code>model/config.json</code> dan <code>model/bone.onnx</code> belum ada. Jalankan notebook <code>bone_xray.ipynb</code> sampai section 13 (Export). ' +
      'Notebook otomatis mengisi folder <code>bone-web/model</code> dan <code>bone-web/samples</code>. Setelah itu muat ulang halaman ini.</p>');
    return;
  }
  cfg = await res.json();
  renderStats(); renderSeg(); renderLegend(); renderComparison(); renderGallery();
  sessionPromise = ort.InferenceSession.create('model/bone.onnx', { executionProviders: ['wasm'] });
  sessionPromise.catch((e) => window.showBootError('Model gagal dimuat',
    '<p>' + escapeHtml(String(e.message || e)) + '</p><p>Cek apakah <code>model/bone.onnx</code> ikut ter-upload dan tidak rusak.</p>'));
  const first = document.querySelector('.thumb[data-dx="2"]') || document.querySelector('.thumb');
  if (first) first.click();
}

function setDisabled(on) { $('file').disabled = on; $('drop').classList.toggle('disabled', on); }

function renderStats() {
  const m = cfg.metrics || {};
  $('st-f1').textContent = m.macro_f1 != null ? fmtNum(m.macro_f1) : '–';
  $('st-rec').textContent = m.recall_malignant != null ? fmtPct(m.recall_malignant) : '–';
  $('st-n').textContent = m.n_total != null ? m.n_total.toLocaleString('id-ID') : '–';
  $('st-model').textContent = cfg.model_label || MODEL_NAMES[cfg.model] || cfg.model;
  if (m.n_total) $('lead-n').textContent = m.n_total.toLocaleString('id-ID');
}

function renderSeg() {
  $('seg').innerHTML = cfg.dx_id.map((n, k) => `<button type="button" data-k="${k}" aria-pressed="false">${n}</button>`).join('');
  $('seg').querySelectorAll('button').forEach((b) => b.addEventListener('click', () => {
    state.cls = +b.dataset.k; renderHeat(); renderExplain();
  }));
}

function renderLegend() {
  $('legend').innerHTML = cfg.dx_id.map((n, k) => `<span><i style="background:${CLASS_COLOR[k]}"></i>Diagnosis asli: ${n.toLowerCase()}</span>`).join('');
}

function renderComparison() {
  const g = cfg.gradcam_check;
  if (g && g.pointing_gradcam != null) {
    $('gc-check').hidden = false;
    let html = `<b>Apakah peta panasnya benar?</b> Di data test, titik terpanas peta panas jatuh di area tumor yang ditandai dokter pada <b>${fmtPct(g.pointing_gradcam, 0)}</b> citra tumor. Titik acak hanya kena ${fmtPct(g.pointing_random, 0)}.`;
    const sc = cfg.shortcut;
    if (sc && !sc.detected && sc.weak && sc.bg_rate_normal != null) html += ` <br><b>Catatan:</b> pada ${fmtPct(sc.bg_rate_normal, 0)} rontgen normal, titik terpanas jatuh di latar belakang (sering di huruf penanda “R”/“L”), bukan di tulang. Menghitamkan titik itu hanya mengubah ${fmtPct(sc.flip_rate, 0)} tebakan, jadi sebagian besar keputusan tetap dari tulang.`;
    if (sc && sc.detected) html += ` <br><b>Catatan jujur:</b> untuk menebak <b>normal</b>, model sering melihat huruf penanda sisi tubuh (“R”/“L”) di latar belakang, bukan tulangnya` +
      (sc.flip_rate != null ? `: menghitamkan satu kotak kecil di penanda itu membuat ${fmtPct(sc.flip_rate, 0)} citra normal tidak lagi ditebak normal.` : '.') +
      ' Ini terjadi karena gaya foto citra normal di dataset berbeda dari citra tumor, jadi hasil “normal” perlu dibaca dengan hati-hati.';
    $('gc-check').innerHTML = html;
  }
  if (!cfg.comparison || !cfg.comparison.length) return;
  const rows = cfg.comparison.map((r) => {
    const tag = r.used && r.best ? 'terbaik, dipakai di sini' : r.used ? 'dipakai di sini' : r.best ? 'terbaik' : '';
    return `<tr class="${r.used ? 'used' : ''}"><td>${escapeHtml(stripNo(r.Model))}${tag ? ` <span class="badge">${tag}</span>` : ''}</td>` +
      `<td>${fmtPct(r.Accuracy, 1)}</td><td>${fmtNum(r.F1)}</td><td>${fmtPct(r['Recall ganas'], 1)}</td><td>${fmtNum(r.ECE)}</td></tr>`;
  }).join('');
  let note = 'Diurutkan dari peringkat terbaik di data validasi. Macro-F1 = rata-rata F1 ketiga diagnosis. ECE = galat kalibrasi peluang (makin kecil makin jujur).';
  const best = cfg.comparison.find((r) => r.best), used = cfg.comparison.find((r) => r.used);
  if (best && used && best !== used) note += ` Pendekatan terbaik (${escapeHtml(stripNo(best.Model))}) butuh lebih dari satu model atau tidak punya peta panas, jadi halaman ini memakai yang terbaik di antara yang bisa jalan di browser.`;
  const extra = [];
  if (cfg.models && cfg.models.length > 1) {
    const names = cfg.models.map((n) => MODEL_NAMES[n] || n);
    extra.push(`diagnosis dari gabungan ${names.join(' dan ')}: peluang tiap model dikalibrasi lalu dirata-rata, peta panas juga rata-rata dari ${names.length} model, perkiraan lokasi dari ${names[0]}`);
  } else if (cfg.temperature && Math.abs(cfg.temperature - 1) > 1e-6) extra.push(`peluang dikalibrasi dengan temperature scaling (T = ${fmtNum(cfg.temperature, 2)})`);
  if (cfg.tta && cfg.tta.length > 1) extra.push('setiap rontgen dianalisis 2 kali (asli dan dicerminkan) lalu dirata-rata');
  $('compare').innerHTML =
    `<h3>Perbandingan ${cfg.comparison.length} pendekatan di data test</h3><p class="muted">${note}</p>` +
    (extra.length ? `<p class="muted">Di halaman ini: ${extra.join('; ')}.</p>` : '') +
    `<div class="table-wrap"><table><thead><tr><th>Pendekatan</th><th>Akurasi</th><th>Macro-F1</th><th>Recall tumor ganas</th><th>ECE</th></tr></thead><tbody>${rows}</tbody></table></div>`;
}

function renderGallery() {
  const g = $('gallery');
  g.innerHTML = '';
  (cfg.samples || []).forEach((s, i) => {
    const b = document.createElement('button');
    b.type = 'button'; b.className = 'thumb'; b.dataset.dx = s.dx;
    b.setAttribute('role', 'listitem'); b.setAttribute('aria-pressed', 'false');
    b.setAttribute('aria-label', `Contoh ${i + 1}, diagnosis asli ${cfg.dx_id[s.dx].toLowerCase()}`);
    b.innerHTML = `<img src="samples/${s.file}" alt="" width="90" height="120"><span class="tag" style="background:${CLASS_COLOR[s.dx]}"></span>`;
    b.addEventListener('click', async () => {
      document.querySelectorAll('.thumb').forEach((t) => t.setAttribute('aria-pressed', String(t === b)));
      try {
        analyze(await loadImage(`samples/${s.file}`), { kind: 'sample', ...s });
      } catch (e) { showError('Contoh rontgen gagal dimuat. Pastikan folder samples ikut ter-upload.'); }
    });
    g.appendChild(b);
  });
}

// ---------------------------------------------------------------- input gambar
function loadImage(src) {
  return new Promise((resolve, reject) => {
    const img = new Image();
    img.decoding = 'async';
    img.onload = () => resolve(img);
    img.onerror = () => reject(new Error('decode'));
    img.src = src;
  });
}

async function handleFile(file) {
  if (!file) return;
  if (!/^image\//.test(file.type)) { showError('File itu bukan gambar. Pakai file JPG atau PNG.'); return; }
  const url = URL.createObjectURL(file);
  try {
    const img = await loadImage(url);
    document.querySelectorAll('.thumb').forEach((t) => t.setAttribute('aria-pressed', 'false'));
    analyze(img, { kind: 'upload', name: file.name || 'gambar tempelan' });
  } catch (e) {
    showError('Gambar tidak bisa dibaca browser. Coba simpan ulang sebagai JPG atau PNG.');
  } finally {
    setTimeout(() => URL.revokeObjectURL(url), 2000);
  }
}

function setupInputs() {
  const drop = $('drop'), file = $('file');
  file.addEventListener('change', () => { handleFile(file.files[0]); file.value = ''; });
  drop.addEventListener('keydown', (e) => { if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); file.click(); } });
  ['dragenter', 'dragover'].forEach((t) => drop.addEventListener(t, (e) => { e.preventDefault(); drop.classList.add('drag'); }));
  ['dragleave', 'drop'].forEach((t) => drop.addEventListener(t, (e) => { e.preventDefault(); drop.classList.remove('drag'); }));
  drop.addEventListener('drop', (e) => handleFile(e.dataTransfer.files[0]));
  window.addEventListener('dragover', (e) => e.preventDefault());
  window.addEventListener('drop', (e) => { e.preventDefault(); if (e.dataTransfer.files[0]) handleFile(e.dataTransfer.files[0]); });
  document.addEventListener('paste', (e) => {
    const item = [...(e.clipboardData?.items || [])].find((it) => it.type.startsWith('image/'));
    if (item) { e.preventDefault(); handleFile(item.getAsFile()); }
  });
  $('opacity').addEventListener('input', (e) => { $('heat').style.opacity = e.target.value / 100; });
  $('heat').style.opacity = $('opacity').value / 100;
  const reveal = $('reveal');
  const applyReveal = () => {
    const v = +reveal.value;
    $('heat').style.clipPath = `inset(0 ${100 - v}% 0 0)`;
    $('divider').style.left = v + '%';
  };
  reveal.addEventListener('input', applyReveal); applyReveal();
  $('show-ann').addEventListener('change', renderAnn);
}

// ---------------------------------------------------------------- preprocessing (sama persis dengan notebook)
// Koefisien resize bilinear + antialias = torchvision Resize(antialias=True) / PIL
function resizeCoeffs(inSize, outSize) {
  const scale = inSize / outSize, fs = Math.max(scale, 1), list = [];
  for (let x = 0; x < outSize; x++) {
    const center = (x + 0.5) * scale;
    const lo = Math.max(Math.floor(center - fs + 0.5), 0), hi = Math.min(Math.floor(center + fs + 0.5), inSize);
    const w = []; let sum = 0;
    for (let j = lo; j < hi; j++) { const t = Math.max(0, 1 - Math.abs((j - center + 0.5) / fs)); w.push(t); sum += t; }
    list.push({ lo, w: w.map((v) => (sum ? v / sum : 0)) });
  }
  return list;
}
function resizeGray(src, sw, sh, dw, dh) {
  const cx = resizeCoeffs(sw, dw), cy = resizeCoeffs(sh, dh);
  const tmp = new Uint8ClampedArray(dw * sh), out = new Uint8ClampedArray(dw * dh);
  for (let y = 0; y < sh; y++) for (let x = 0; x < dw; x++) {
    const { lo, w } = cx[x]; let v = 0;
    for (let k = 0; k < w.length; k++) v += src[y * sw + lo + k] * w[k];
    tmp[y * dw + x] = Math.round(v);
  }
  for (let y = 0; y < dh; y++) {
    const { lo, w } = cy[y];
    for (let x = 0; x < dw; x++) {
      let v = 0;
      for (let k = 0; k < w.length; k++) v += tmp[(lo + k) * dw + x] * w[k];
      out[y * dw + x] = Math.round(v);
    }
  }
  return out;
}

function toTensor(img) {
  const n = cfg.img_size;
  let w = img.naturalWidth || img.width, h = img.naturalHeight || img.height;
  const cap = Math.min(1, 2048 / Math.max(w, h));            // gambar raksasa diperkecil dulu supaya cepat
  if (cap < 1) { w = Math.round(w * cap); h = Math.round(h * cap); }
  const cv = document.createElement('canvas'); cv.width = w; cv.height = h;
  const ctx = cv.getContext('2d', { willReadFrequently: true });
  ctx.imageSmoothingEnabled = true; ctx.imageSmoothingQuality = 'high';
  ctx.drawImage(img, 0, 0, w, h);
  const px = ctx.getImageData(0, 0, w, h).data, gray = new Uint8Array(w * h);
  for (let i = 0; i < w * h; i++) gray[i] = (px[i * 4] * 19595 + px[i * 4 + 1] * 38470 + px[i * 4 + 2] * 7471 + 0x8000) >> 16;   // = PIL convert("L")
  const s = n / Math.max(w, h);
  const nw = Math.max(1, Math.floor(w * s + 0.5)), nh = Math.max(1, Math.floor(h * s + 0.5));
  const left = Math.floor((n - nw) / 2), top = Math.floor((n - nh) / 2);
  const small = resizeGray(gray, w, h, nw, nh);
  const out = new Float32Array(3 * n * n), hw = n * n;
  for (let c = 0; c < 3; c++) {
    const m = cfg.mean[c], sd = cfg.std[c], o = c * hw, pad = (0 - m) / sd;
    out.fill(pad, o, o + hw);
    for (let y = 0; y < nh; y++) for (let x = 0; x < nw; x++) out[o + (top + y) * n + left + x] = (small[y * nw + x] / 255 - m) / sd;
  }
  return { chw: out, geom: { nw, nh, left, top, n } };
}

function flipPlanes(src, C, H, W, mode) {                     // 'h' = cermin kiri-kanan
  if (mode === 'id') return src;
  const out = new Float32Array(C * H * W);
  for (let c = 0; c < C; c++) for (let y = 0; y < H; y++) for (let x = 0; x < W; x++)
    out[c * H * W + y * W + x] = src[c * H * W + y * W + (W - 1 - x)];
  return out;
}

async function analyze(img, meta) {
  if (!cfg) return;
  if (state.busy) { state.pending = [img, meta]; return; }
  state.busy = true; $('busy').hidden = false;
  try {
    const { chw, geom } = toTensor(img);
    drawBase(img, geom);
    $('viewer').classList.remove('empty');
    $('heat').getContext('2d').clearRect(0, 0, VIEW, VIEW);

    const session = await sessionPromise;
    const n = cfg.img_size, modes = cfg.tta && cfg.tta.length ? cfg.tta : ['id'];
    const batch = new Float32Array(modes.length * chw.length);
    modes.forEach((m, k) => batch.set(flipPlanes(chw, 3, n, n, m), k * chw.length));
    const out = await session.run({ [session.inputNames[0]]: new ort.Tensor('float32', batch, [modes.length, 3, n, n]) });
    const K = cfg.dx.length, S = cfg.sites.length;
    const H = out.cam.dims[2], W = out.cam.dims[3], plane = K * H * W;
    const pdx = new Float64Array(K), psite = new Float64Array(S), cam = new Float32Array(plane);
    modes.forEach((m, k) => {
      for (let j = 0; j < K; j++) pdx[j] += out.p_dx.data[k * K + j] / modes.length;
      for (let j = 0; j < S; j++) psite[j] += out.p_site.data[k * S + j] / modes.length;
      const back = flipPlanes(out.cam.data.subarray(k * plane, (k + 1) * plane), K, H, W, m);
      for (let i = 0; i < plane; i++) cam[i] += back[i] / modes.length;
    });
    const pred = pdx.indexOf(Math.max(...pdx));
    state.res = { pdx: Array.from(pdx), psite: Array.from(psite), cam, H, W, pred };
    state.meta = meta; state.geom = geom; state.cls = pred;
    renderResult(); renderHeat(); renderAnn(); renderExplain();
    window.__lastResult = { p: Array.from(pdx), sites: Array.from(psite), meta, camShape: [K, H, W], tta: modes.length, cam: Array.from(cam) };
  } catch (e) {
    console.error(e);
    showError('Analisis gagal: ' + (e.message || e));
  } finally {
    state.busy = false; $('busy').hidden = true;
    if (state.pending) { const [i, m] = state.pending; state.pending = null; analyze(i, m); }
  }
}

// ---------------------------------------------------------------- tampilan
const contentRect = (g) => { const k = VIEW / g.n; return [g.left * k, g.top * k, g.nw * k, g.nh * k]; };

function drawBase(img, geom) {
  const ctx = $('base').getContext('2d');
  ctx.fillStyle = '#0b0d10'; ctx.fillRect(0, 0, VIEW, VIEW);
  ctx.imageSmoothingEnabled = true; ctx.imageSmoothingQuality = 'high';
  ctx.filter = 'grayscale(1)';
  ctx.drawImage(img, ...contentRect(geom));
  ctx.filter = 'none';
}

function renderResult() {
  const { pdx, psite, pred } = state.res;
  const v = $('verdict');
  v.textContent = cfg.dx_id[pred]; v.className = 'verdict c' + pred;
  const top = pdx[pred];
  $('conf').textContent = top >= 0.8 ? 'Model cukup yakin dengan tebakan ini.' : top >= 0.5 ? 'Model agak yakin. Perhatikan juga peluang diagnosis lain.' : 'Model ragu-ragu: tidak ada diagnosis yang peluangnya di atas 50%.';
  $('probs').innerHTML = cfg.dx_id.map((nm, k) => `<li class="${k === pred ? 'is-top' : ''}"><span>${nm}</span>` +
    `<span class="bar"><span style="width:${(pdx[k] * 100).toFixed(1)}%;background:${CLASS_COLOR[k]}"></span></span><span class="val">${fmtPct(pdx[k])}</span></li>`).join('');

  // ambang tiap lokasi dipilih dari data validasi (config.site_thr); urutkan dari skor relatif terhadap ambangnya
  const thr = (i) => (cfg.site_thr && cfg.site_thr[i] != null ? cfg.site_thr[i] : 0.5);
  const order = psite.map((p, i) => [p / thr(i), i, p]).sort((a, b) => b[0] - a[0]);
  let chips = order.filter(([r]) => r >= 1).slice(0, 4).map(([, i, p]) => `<li class="chip" title="skor ${fmtPct(p, 0)}, ambang ${fmtPct(thr(i), 0)}">${cfg.sites_id[i]}</li>`);
  if (!chips.length) chips = order.slice(0, 2).map(([, i, p]) => `<li class="chip weak" title="skor ${fmtPct(p, 0)}, ambang ${fmtPct(thr(i), 0)}">${cfg.sites_id[i]} (kurang yakin)</li>`);
  $('sites').innerHTML = chips.join('');

  const t = $('truth'), m = state.meta;
  if (m.kind === 'sample') {
    const ok = m.dx === pred;
    const names = (m.sites || []).map((s) => cfg.sites_id[cfg.sites.indexOf(s)]).join(', ') || '–';
    t.hidden = false; t.className = 'truth ' + (ok ? 'ok' : 'no');
    t.innerHTML = `<span><b>Diagnosis asli:</b> ${cfg.dx_id[m.dx]}. ${ok ? 'Tebakan model benar.' : 'Tebakan model salah.'}</span><span><b>Lokasi asli:</b> ${names}</span>`;
  } else t.hidden = true;
  $('ann-wrap').hidden = !(m.kind === 'sample' && m.polys && m.polys.length);
}

function renderExplain() {
  document.querySelectorAll('#seg button').forEach((b) => b.setAttribute('aria-pressed', String(+b.dataset.k === state.cls)));
  const k = state.cls, name = cfg.dx_id[k];
  const grad = `linear-gradient(90deg, rgb(${STOPS[k][0][1]}), rgb(${STOPS[k][2][1]}))`;
  let html = `<span class="key" style="background:${grad}"></span>Bagian berwarna adalah area yang paling mendorong model ke arah <b>${name.toLowerCase()}</b>. Makin pekat, makin besar pengaruhnya.`;
  if (state.maxCam !== undefined && state.maxCam <= 1e-6) html = `Tidak ada area yang mendorong model ke arah <b>${name.toLowerCase()}</b>, jadi peta panasnya kosong.`;
  const m = state.meta;
  if (m && m.kind === 'sample' && m.polys && m.polys.length && $('show-ann').checked)
    html += ` <br><span class="dash"></span>Garis kuning putus-putus adalah area tumor menurut dokter. Kalau model benar-benar melihat tumornya, warna paling pekat ada di dalam atau dekat garis itu.`;
  if (m && m.kind === 'upload') html += ' <br>Rontgen kamu sendiri: hasil hanya bermakna untuk rontgen tulang anggota gerak atau panggul.';
  $('explain-text').innerHTML = html;
}

function cmap(t, stops) {
  for (let i = 1; i < stops.length; i++) if (t <= stops[i][0]) {
    const [t0, a] = stops[i - 1], [t1, b] = stops[i], k = (t - t0) / (t1 - t0);
    return [a[0] + (b[0] - a[0]) * k, a[1] + (b[1] - a[1]) * k, a[2] + (b[2] - a[2]) * k];
  }
  return stops[stops.length - 1][1];
}

function renderHeat() {
  const ctx = $('heat').getContext('2d');
  ctx.clearRect(0, 0, VIEW, VIEW);
  if (!state.res) return;
  const { cam, H, W } = state.res, k = state.cls, off = k * H * W;
  const src = new Float32Array(H * W); let max = 0;
  for (let i = 0; i < H * W; i++) { const v = Math.max(0, cam[off + i]); src[i] = v; if (v > max) max = v; }
  state.maxCam = max;
  if (max <= 1e-6) return;
  const N = cfg.img_size, img = new ImageData(N, N), d = img.data, stops = STOPS[k];
  for (let y = 0; y < N; y++) {               // upsample bilinear (align_corners = False, sama dengan notebook)
    const fy = Math.min(Math.max((y + 0.5) * H / N - 0.5, 0), H - 1), y0 = Math.floor(fy), y1 = Math.min(y0 + 1, H - 1), wy = fy - y0;
    for (let x = 0; x < N; x++) {
      const fx = Math.min(Math.max((x + 0.5) * W / N - 0.5, 0), W - 1), x0 = Math.floor(fx), x1 = Math.min(x0 + 1, W - 1), wx = fx - x0;
      const v = ((src[y0 * W + x0] * (1 - wx) + src[y0 * W + x1] * wx) * (1 - wy) + (src[y1 * W + x0] * (1 - wx) + src[y1 * W + x1] * wx) * wy) / max;
      const [r, g, b] = cmap(v, stops), o = (y * N + x) * 4;
      d[o] = r; d[o + 1] = g; d[o + 2] = b;
      d[o + 3] = v < 0.15 ? 0 : Math.round(255 * Math.min(1, (v - 0.15) / 0.85) ** 0.7 * 0.9);
    }
  }
  const tmp = document.createElement('canvas'); tmp.width = tmp.height = N;
  tmp.getContext('2d').putImageData(img, 0, 0);
  ctx.save();
  ctx.beginPath(); ctx.rect(...contentRect(state.geom)); ctx.clip();      // padding hitam tidak diwarnai
  ctx.imageSmoothingEnabled = true; ctx.imageSmoothingQuality = 'high';
  ctx.drawImage(tmp, 0, 0, VIEW, VIEW);
  ctx.restore();
}

function renderAnn() {
  const ctx = $('ann').getContext('2d');
  ctx.clearRect(0, 0, VIEW, VIEW);
  const m = state.meta, g = state.geom;
  if (!m || m.kind !== 'sample' || !m.polys || !m.polys.length || !$('show-ann').checked) { if (state.res) renderExplain(); return; }
  const [x0, y0, w, h] = contentRect(g);
  ctx.lineWidth = 2.5; ctx.setLineDash([7, 5]); ctx.strokeStyle = '#ffd400'; ctx.shadowColor = 'rgba(0,0,0,0.7)'; ctx.shadowBlur = 3;
  for (const poly of m.polys) {
    ctx.beginPath();
    poly.forEach(([px, py], i) => (i ? ctx.lineTo : ctx.moveTo).call(ctx, x0 + px * w, y0 + py * h));
    ctx.closePath(); ctx.stroke();
  }
  if (state.res) renderExplain();
}

function showError(msg) {
  const v = $('verdict');
  v.textContent = 'Belum bisa dianalisis'; v.className = 'verdict';
  $('conf').textContent = msg; $('probs').innerHTML = ''; $('truth').hidden = true;
}

function escapeHtml(s) { return String(s).replace(/[&<>"]/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' }[c])); }

// ---------------------------------------------------------------- start
setupInputs();
boot().catch((e) => {
  console.error(e);
  window.showBootError('Halaman gagal dimulai', '<p>' + escapeHtml(String(e.message || e)) + '</p>');
});
