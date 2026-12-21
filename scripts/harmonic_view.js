"use strict";
const $ = (id) => document.getElementById(id);
const study = JSON.parse($("study").textContent);
const { width, height, tile_px: tileSide, regions, tiles, chunk } = study;
const fmt = (x, digits = 4) => (Number.isFinite(x) ? Number(x.toPrecision(digits)).toString() : "—");
const vector = (a) => a?.map((v) => fmt(v, 6)).join(", ") ?? "—";
const count = (a) => a?.filter(Boolean).length ?? 0;
const terms = {
  ok: "CD 산출",
  square: "정사각형",
  circle: "원형",
  ellipse: "타원형",
  ambiguous: "판별 보류",
  rectangular: "직사각형",
  staggered: "엇갈린 배열",
  oblique: "비스듬한 격자",
  too_few_centers: "격자를 찾기에는 홀 중심이 너무 적음",
  no_independent_lattice: "서로 다른 두 방향의 반복 간격을 찾지 못함",
  low_lattice_coherence: "예측한 격자점과 일치하는 중심이 너무 적음",
  incomplete_native_footprint: "타일 일부가 이미지 밖에 있음",
  insufficient_pattern_coverage: "홀 개수 또는 타일 폭이 부족함",
  insufficient_orders: "크기를 판별할 차수 또는 주파수 범위가 부족함",
  two_dimensional_phase_unresolved: "두 방향의 위치를 결정할 신호가 부족함",
  inconsistent_lattice_phase: "하나의 위치 보정값으로 위상을 설명하기 어려움",
  ambiguous_shape: "홀 모양을 판별하기 어려움",
  size_blur_unresolved: "홀 크기와 영상 흐림을 안정적으로 구분하기 어려움",
  transfer_model_mismatch: "모델 예측과 측정 신호의 차이가 큼",
  validated: "다른 구역에서도 확인됨",
  insufficient_spatial_signal: "다른 구역의 신호 부족",
  inconclusive_spatial_holdout: "다른 구역에서 모양을 확정하기 어려움",
  small_region_reserved_orders_only: "영역이 작아 일부 차수로만 검증",
  synthetic: "합성 이미지",
};
const human = (value) => terms[value] ?? value;
const esc = (s) =>
  String(s).replace(
    /[&<>"']/g,
    (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[c],
  );
const steps = [
  "밝은 홀의 중심 찾기",
  "홀 사이의 간격과 방향 구하기",
  "타일 가장자리의 영향 줄이기",
  "반복 무늬를 주파수별로 읽기",
  "홀 배열의 위치 맞추기",
  "CD 계산에 쓸 차수 고르기",
  "홀 크기와 영상 흐림 구분하기",
  "이 타일의 CD 판정 읽기",
];
const layerNames = {
  raw: "원본 밝기",
  smooth: "잡음을 줄인 밝기",
  low: "주변 배경 (P10)",
  high: "주변 밝은 값 (P98)",
  threshold: "홀 검출 문턱값",
  mask: "홀 후보",
  core: "중심 계산에 쓴 픽셀",
  hann: "한(Hann) 가중치",
  weighted: "가중치를 적용한 신호",
  real: "차수별 기여도 · 실수부",
  imag: "차수별 기여도 · 허수부",
};
const tileLayer = (mode) => ["hann", "weighted", "real", "imag"].includes(mode);
const orderLayer = (mode) => mode === "real" || mode === "imag";
const layerHints = {
  raw: "DN은 검출기가 기록한 픽셀 밝기입니다. ‘대비 강조’를 켜면 밝기 분포의 0.5~99.5 백분위 구간을 흑백으로 펼쳐 보여 줍니다.",
  smooth:
    "이웃 픽셀을 조금씩 섞어 한 픽셀에만 튀는 밝기 변화를 줄였습니다. 가우시안 필터의 표준편차는 0.65 px입니다.",
  low: "홀 주변이 원래 얼마나 어두운지 보여 줍니다. 구역별 밝기의 하위 10% 지점(P10)을 구하고 구역 사이를 보간했습니다.",
  high: "해당 위치에서 밝은 부분의 기준입니다. 구역별 밝기의 98번째 백분위수(P98)를 구하고 구역 사이를 보간했습니다.",
  threshold:
    "이 위치의 픽셀이 홀 후보에 들려면 주변 배경보다 얼마나 더 밝아야 하는지 보여 줍니다. 단위는 DN입니다.",
  mask: "문턱값을 넘은 픽셀이 흰색입니다. 흰 덩어리 하나가 홀 하나에 대응하는지 ‘원본 밝기’와 번갈아 보세요.",
  core: "홀 후보 안에서 배경 대비 밝기가 최고값의 절반 이상인 픽셀이 흰색입니다. 이 안에서도 밝은 픽셀이 중심 위치에 더 크게 기여합니다.",
  hann: "흰색에 가까울수록 계산에 더 많이 반영됩니다. 타일 중앙의 가중치는 1에 가깝고 바깥 테두리는 0입니다.",
  weighted:
    "타일 평균보다 밝은 픽셀은 주황색, 어두운 픽셀은 파란색입니다. 가장자리로 갈수록 두 색이 모두 어두워집니다.",
  real: "선택한 차수의 코사인 성분에 각 픽셀이 더하는 양입니다. 주황색은 더하고 파란색은 뺍니다.",
  imag: "선택한 차수의 음의 사인 성분에 각 픽셀이 더하는 양입니다. 주황색은 더하고 파란색은 뺍니다.",
};
const tileAt = new Map(tiles.map((t, i) => [`${t.tile_i},${t.tile_j}`, i]));
let regionIndex = 0,
  tileIndex = -1,
  row = null,
  trace = {},
  reg = null,
  stage = 0,
  order = 0;
const cv = $("fieldview"),
  ctx = cv.getContext("2d");
const cam = { x: width / 2, y: height / 2, z: 1 };
let vw = 0,
  vh = 0,
  frame = 0,
  pointer = null,
  pinned = null,
  gesture = null,
  problem = "";
const cache = new Map(),
  working = new Map(),
  failures = new Set();
const clamp = (v, a, b) => Math.max(a, Math.min(b, v));
function requestDraw() {
  if (!frame) frame = requestAnimationFrame(draw);
}
function getChunk(name, level, x, y) {
  const key = `${name}-${level}-${x}-${y}`;
  const cached = cache.get(key);
  if (cached) {
    cache.delete(key);
    cache.set(key, cached);
    return cached;
  }
  if (working.has(key) || failures.has(key)) return;
  const element = $(key);
  if (!element) return;
  working.set(key, true);
  (async () => {
    const bytes = Uint8Array.from(atob(element.textContent), (c) => c.charCodeAt(0));
    const stream = new Blob([bytes]).stream().pipeThrough(new DecompressionStream("deflate"));
    const buffer = await new Response(stream).arrayBuffer();
    const values = name === "raw" && study.bits === 16 ? new Uint16Array(buffer) : new Uint8Array(buffer);
    const [w, h] = study.layers[name].levels[level];
    cache.set(key, {
      values,
      w: Math.min(chunk, w - x * chunk),
      h: Math.min(chunk, h - y * chunk),
      image: null,
    });
    while (cache.size > 128) cache.delete(cache.keys().next().value);
  })()
    .catch((e) => {
      failures.add(key);
      problem = `이미지를 읽지 못했습니다. 최신 데스크톱 브라우저에서 다시 열어 주세요. (${e.message})`;
    })
    .finally(() => {
      working.delete(key);
      requestDraw();
    });
}
function weight(x, y) {
  const [x0, y0] = trace.lo,
    [x1, y1] = trace.hi;
  return (
    ((1 - Math.cos((2 * Math.PI * (x - x0)) / (x1 - x0 - 1))) *
      (1 - Math.cos((2 * Math.PI * (y - y0)) / (y1 - y0 - 1)))) /
    4
  );
}
function fourierWeight(mode, x, y) {
  const [fx, fy] = trace.freq[order],
    phi = 2 * Math.PI * (fx * (x - trace.lo[0]) + fy * (y - trace.lo[1]));
  return mode === "real" ? Math.cos(phi) : -Math.sin(phi);
}
function chunkImage(data, mode, x0, y0, step) {
  const spatial = tileLayer(mode);
  const variant = spatial ? `${mode}-${tileIndex}-${order}` : mode + $("stretch").checked;
  if (data.image && data.variant === variant) return data.image;
  const canvas = document.createElement("canvas");
  canvas.width = data.w;
  canvas.height = data.h;
  const gc = canvas.getContext("2d"),
    img = gc.createImageData(data.w, data.h);
  let black = 0,
    white = 255;
  if (mode === "raw") {
    black = $("stretch").checked ? study.layers.raw.black : 0;
    white = $("stretch").checked ? study.layers.raw.white : 2 ** study.bits - 1;
  }
  const range = spatial ? Math.max(...trace.weighted_range.map(Math.abs), 1e-15) : 1;
  for (let i = 0; i < data.values.length; i++) {
    const v = data.values[i];
    let g = clamp(((v - black) * 255) / Math.max(1, white - black), 0, 255),
      r = g,
      b = g;
    if (spatial) {
      const x = x0 + (i % data.w) * step,
        y = y0 + Math.floor(i / data.w) * step,
        win = weight(x, y);
      if (mode === "hann") {
        r = g = b = 255 * win;
      } else {
        const factor = orderLayer(mode) ? fourierWeight(mode, x, y) : 1;
        const q = clamp(((v - trace.mean) * win * factor) / (trace.window_sum * range), -1, 1);
        r = 20 + Math.max(0, q) * 230;
        g = 35 + Math.abs(q) * 145;
        b = 40 + Math.max(0, -q) * 210;
      }
    }
    img.data[4 * i] = r;
    img.data[4 * i + 1] = g;
    img.data[4 * i + 2] = b;
    img.data[4 * i + 3] = 255;
  }
  gc.putImageData(img, 0, 0);
  data.image = canvas;
  data.variant = variant;
  return canvas;
}
function visitSites(r, box, fn) {
  const [x0, y0, x1, y1] = box;
  for (let y = Math.floor(Math.max(0, y0) / chunk); y <= Math.floor(Math.min(height, y1) / chunk); y++)
    for (let x = Math.floor(Math.max(0, x0) / chunk); x <= Math.floor(Math.min(width, x1) / chunk); x++)
      for (const [a, b] of r.sites[`${x},${y}`] || []) if (a >= x0 && a < x1 && b >= y0 && b < y1) fn(a, b);
}
function draw() {
  frame = 0;
  const dpr = window.devicePixelRatio || 1;
  vw = cv.clientWidth;
  vh = cv.clientHeight;
  if (cv.width !== Math.round(vw * dpr) || cv.height !== Math.round(vh * dpr)) {
    cv.width = Math.round(vw * dpr);
    cv.height = Math.round(vh * dpr);
  }
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.fillStyle = "#102024";
  ctx.fillRect(0, 0, vw, vh);
  const left = cam.x - vw / (2 * cam.z),
    top = cam.y - vh / (2 * cam.z);
  const right = left + vw / cam.z,
    bottom = top + vh / cam.z;
  const mode = $("layer").value,
    spatial = tileLayer(mode),
    name = spatial ? "raw" : mode;
  const levels = study.layers[name].levels;
  const level = spatial ? 0 : clamp(Math.floor(Math.log2(1 / (cam.z * dpr))), 0, levels.length - 1);
  const step = 2 ** level,
    block = chunk * step;
  ctx.translate(-left * cam.z, -top * cam.z);
  ctx.scale(cam.z, cam.z);
  ctx.imageSmoothingEnabled = cam.z < 1;
  let box = [0, 0, width, height];
  if (spatial) box = [...trace.lo, ...trace.hi];
  ctx.save();
  ctx.beginPath();
  ctx.rect(box[0], box[1], box[2] - box[0], box[3] - box[1]);
  ctx.clip();
  for (
    let y = Math.max(0, Math.floor(Math.max(box[1], top) / block));
    y < Math.ceil(Math.min(box[3], bottom) / block);
    y++
  )
    for (
      let x = Math.max(0, Math.floor(Math.max(box[0], left) / block));
      x < Math.ceil(Math.min(box[2], right) / block);
      x++
    ) {
      const data = getChunk(name, level, x, y);
      if (data)
        ctx.drawImage(
          chunkImage(data, mode, x * block, y * block, step),
          x * block,
          y * block,
          data.w * step,
          data.h * step,
        );
    }
  ctx.restore();
  if ($("boxes").checked) {
    ctx.lineWidth = 1 / cam.z;
    for (
      let j = Math.max(0, Math.floor(top / tileSide));
      j < Math.ceil(Math.min(height, bottom) / tileSide);
      j++
    )
      for (
        let i = Math.max(0, Math.floor(left / tileSide));
        i < Math.ceil(Math.min(width, right) / tileSide);
        i++
      ) {
        const t = tiles[tileAt.get(`${i},${j}`)];
        if (!t) continue;
        ctx.strokeStyle = t.status === "ok" ? "#58cdad" : "#f3b36c";
        ctx.strokeRect(i * tileSide, j * tileSide, tileSide, tileSide);
      }
    if (row) {
      ctx.lineWidth = 2.7 / cam.z;
      ctx.strokeStyle = "#fff";
      ctx.strokeRect(row.x0 + 0.5, row.y0 + 0.5, tileSide, tileSide);
    }
  }
  if (reg && stage === 1) {
    ctx.lineWidth = 1.5 / cam.z;
    ctx.strokeStyle = "#76e9ec";
    ctx.setLineDash([5 / cam.z, 4 / cam.z]);
    for (const [x, y, X, Y] of reg.diagnostics.shape_patch_bounds_xyxy || [])
      ctx.strokeRect(x, y, X - x, Y - y);
    ctx.setLineDash([]);
  }
  const sitesOn = $("sites").checked,
    outlinesOn = $("outlines").checked && row?.status === "ok";
  if (reg && (sitesOn || outlinesOn) && reg.pitch * cam.z >= 3) {
    const b = reg.basis,
      [ax, ay] = reg.diagnostics.anchor_xy,
      det = b[0][0] * b[1][1] - b[0][1] * b[1][0];
    visitSites(reg, [left - 2, top - 2, right + 2, bottom + 2], (x, y) => {
      if (sitesOn) {
        ctx.fillStyle = "#6af7ca";
        ctx.beginPath();
        ctx.arc(x + 0.5, y + 0.5, Math.min(reg.pitch * 0.09, 2 / cam.z), 0, 2 * Math.PI);
        ctx.fill();
      }
      if (outlinesOn && x >= row.x0 && x < row.x1 && y >= row.y0 && y < row.y1) {
        const i = Math.round(((x - ax) * b[1][1] - (y - ay) * b[1][0]) / det);
        const j = Math.round((-(x - ax) * b[0][1] + (y - ay) * b[0][0]) / det);
        ctx.save();
        ctx.translate(
          ax + i * b[0][0] + j * b[1][0] + row.dx_px + 0.5,
          ay + i * b[0][1] + j * b[1][1] + row.dy_px + 0.5,
        );
        ctx.rotate(reg.angle);
        ctx.lineWidth = 1.4 / cam.z;
        ctx.strokeStyle = "#ffbf70";
        ctx.beginPath();
        if (reg.shape === "square") ctx.rect(-row.cd_x_px / 2, -row.cd_y_px / 2, row.cd_x_px, row.cd_y_px);
        else ctx.ellipse(0, 0, row.cd_x_px / 2, row.cd_y_px / 2, 0, 0, 2 * Math.PI);
        ctx.stroke();
        ctx.restore();
      }
    });
  }
  if (stage === 1 && reg) {
    const [ax, ay] = reg.diagnostics.anchor_xy;
    ctx.lineWidth = 2 / cam.z;
    reg.basis.forEach(([dx, dy], i) => {
      ctx.strokeStyle = i ? "#ffc277" : "#8aeed4";
      ctx.beginPath();
      ctx.moveTo(ax + 0.5, ay + 0.5);
      ctx.lineTo(ax + dx + 0.5, ay + dy + 0.5);
      ctx.stroke();
    });
  }
  $("scale").textContent = `${fmt(cam.z, 3)}배 · 화면 너비 ${fmt(vw / cam.z, 5)} px`;
  updateProbe();
}
function world(p) {
  return [cam.x + (p[0] - cv.clientWidth / 2) / cam.z, cam.y + (p[1] - cv.clientHeight / 2) / cam.z];
}
function atEvent(e) {
  const b = cv.getBoundingClientRect();
  return [e.clientX - b.left, e.clientY - b.top];
}
function updateProbe() {
  if (problem) {
    $("probe").textContent = problem;
    return;
  }
  const pt = pointer ? world(pointer) : pinned;
  if (!pt) {
    $("probe").textContent = "이미지에 마우스를 올리면 해당 픽셀의 좌표와 밝기가 표시됩니다.";
    return;
  }
  const [x, y] = pt.map(Math.floor);
  if (x < 0 || x >= width || y < 0 || y >= height) {
    $("probe").textContent = "이미지 바깥";
    return;
  }
  const tx = Math.floor(x / chunk),
    ty = Math.floor(y / chunk);
  function sample(name) {
    const c = getChunk(name, 0, tx, ty);
    return c?.values[(y % chunk) * (c?.w || 0) + (x % chunk)];
  }
  const v = sample("raw"),
    mode = $("layer").value;
  let msg = `x ${x}   y ${y}   ·   ${v ?? "…"} DN`;
  if (study.white_is_zero && v !== undefined) {
    msg = `x ${x}   y ${y}   ·   저장값 ${2 ** study.bits - 1 - v} DN   ·   분석용 밝기 ${v} DN`;
  }
  if (tileLayer(mode) && x >= trace.lo[0] && y >= trace.lo[1] && x < trace.hi[0] && y < trace.hi[1]) {
    const win = weight(x, y),
      factor = orderLayer(mode) ? fourierWeight(mode, x, y) : 1;
    msg += `   ·   가중치 ${fmt(win, 6)}   ·   기여도 ${fmt(((v - trace.mean) * win * factor) / trace.window_sum, 6)} DN`;
  } else if (study.layers[mode] && mode !== "raw") {
    const layer = study.layers[mode],
      val = sample(mode);
    msg +=
      mode === "core" || mode === "mask"
        ? `   ·   선택 여부(1=선택) ${val === undefined ? "…" : Number(val > 0)}`
        : `   ·   표시값 ≈ ${fmt(layer.black + ((layer.white - layer.black) * val) / 255, 6)} DN`;
  }
  $("probe").textContent = msg;
}
function fitBox(x, y, w, h) {
  cam.x = x + w / 2;
  cam.y = y + h / 2;
  cam.z = 0.94 * Math.min(cv.clientWidth / w, cv.clientHeight / h);
  requestDraw();
}
function fitTile() {
  if (row) fitBox(...trace.lo, trace.hi[0] - trace.lo[0], trace.hi[1] - trace.lo[1]);
}
function zoom(factor, p = [cv.clientWidth / 2, cv.clientHeight / 2]) {
  const [x, y] = world(p);
  cam.z = clamp(
    cam.z * factor,
    Math.min(cv.clientWidth / width, cv.clientHeight / height) * 0.25,
    Math.max(128, cam.z),
  );
  cam.x = x - (p[0] - cv.clientWidth / 2) / cam.z;
  cam.y = y - (p[1] - cv.clientHeight / 2) / cam.z;
  requestDraw();
}
cv.addEventListener(
  "wheel",
  (e) => {
    e.preventDefault();
    pointer = atEvent(e);
    zoom(Math.exp(-clamp(e.deltaY, -300, 300) * 0.003), pointer);
  },
  { passive: false },
);
cv.onpointerdown = (e) => {
  if (e.button !== 0) return;
  cv.focus({ preventScroll: true });
  pointer = atEvent(e);
  gesture = { p: pointer, x: cam.x, y: cam.y, moved: false };
  cv.setPointerCapture(e.pointerId);
};
cv.onpointermove = (e) => {
  pointer = atEvent(e);
  if (gesture) {
    const dx = pointer[0] - gesture.p[0],
      dy = pointer[1] - gesture.p[1];
    if (Math.hypot(dx, dy) > 3) gesture.moved = true;
    if (gesture.moved) {
      cam.x = gesture.x - dx / cam.z;
      cam.y = gesture.y - dy / cam.z;
    }
  }
  requestDraw();
};
cv.onpointerup = (e) => {
  if (gesture && !gesture.moved) {
    pinned = world(atEvent(e));
    const [x, y] = pinned,
      id = tileAt.get(`${Math.floor(x / tileSide)},${Math.floor(y / tileSide)}`);
    if (id !== undefined) {
      if (id !== tileIndex) chooseTile(id, false);
    } else {
      const ri = regions.findIndex(
        (r) => x >= r.bounds[0] && x < r.bounds[2] && y >= r.bounds[1] && y < r.bounds[3],
      );
      if (ri >= 0 && ri !== regionIndex) chooseRegion(ri);
    }
  }
  gesture = null;
  requestDraw();
};
cv.onpointercancel = () => {
  gesture = null;
};
cv.onpointerleave = () => {
  if (!gesture) pointer = null;
  requestDraw();
};
cv.onkeydown = (e) => {
  if (["+", "=", "-", "ArrowLeft", "ArrowRight", "ArrowUp", "ArrowDown"].includes(e.key)) {
    e.preventDefault();
    if (e.key === "+" || e.key === "=") zoom(1.5);
    else if (e.key === "-") zoom(1 / 1.5);
    else {
      cam.x += (({ ArrowLeft: -1, ArrowRight: 1 }[e.key] || 0) * 80) / cam.z;
      cam.y += (({ ArrowUp: -1, ArrowDown: 1 }[e.key] || 0) * 80) / cam.z;
      requestDraw();
    }
  }
};
function table(headers, rows) {
  return (
    `<div class="scroll"><table><thead><tr>${headers.map((h) => `<th>${esc(h)}</th>`).join("")}</tr></thead><tbody>` +
    rows.map((r) => `<tr>${r.map((v) => `<td>${esc(v ?? "—")}</td>`).join("")}</tr>`).join("") +
    "</tbody></table></div>"
  );
}
function facts(items) {
  return `<div class="facts">${items.map(([k, v]) => `<div class="fact"><span>${esc(k)}</span><b>${esc(v)}</b></div>`).join("")}</div>`;
}
const formula = (v) => `<div class="formula">${esc(v)}</div>`;
const note = (v) => `<div class="note">${esc(v)}</div>`;
const fold = (name, content) => `<details><summary>${esc(name)}</summary>${content}</details>`;
const mag = (i) => Math.hypot(trace.anchored_re[i], trace.anchored_im[i]);
const radius = (i) => Math.hypot(...trace.freq[i]);
function indices(a) {
  return a?.flatMap((v, i) => (v ? [i] : [])) || [];
}
function hk(i) {
  const [fx, fy] = trace.freq[i];
  return reg.basis.map(([x, y]) => Math.round(x * fx + y * fy)).join(", ");
}
function selectedOrders() {
  return `<label>살펴볼 차수 <select id="order">${trace.freq
    .map((f, i) => `<option value="${i}" ${order === i ? "selected" : ""}>(${hk(i)})</option>`)
    .join("")}</select></label>`;
}
function traceMissing() {
  if (!reg)
    return note(
      "규칙적으로 반복되는 홀 배열을 찾지 못했습니다. 1단계의 ‘홀 후보’에서 밝은 홀들이 서로 떨어진 덩어리로 보이는지 확인하세요.",
    );
  if (!row)
    return note(
      `이 영역 안에는 ${tileSide} × ${tileSide} px 타일이 온전히 들어가지 않습니다. 이 영역에서 계산한 CD가 없습니다.`,
    );
  return note(
    `이 타일은 ‘${human(row.status)}’ 판정으로 여기까지 계산하지 못했습니다. 8단계에서 실제 측정값과 통과 기준을 비교할 수 있습니다.`,
  );
}
function coordinate(x, y) {
  return [fmt(x, 6), fmt(y, 6)].join(", ");
}
function discoveryStep() {
  const d = study.discovery;
  let out = `<p>이 방법은 여러 홀이 일정한 간격으로 반복될 때 나타나는 밝기 무늬로 홀의 대표 폭(CD)을 구합니다. 먼저 이미지에서 밝은 홀 하나를 골라 확대해 보세요. 이 단계에서 찾는 값은 홀의 <b>중심 위치</b>입니다.</p>`;
  out +=
    "<p>‘표시 영상’을 <b>원본 밝기 → 홀 후보 → 중심 계산에 쓴 픽셀</b> 순으로 바꿔 보세요. 홀 하나가 흰 덩어리 하나로 남고, 그 안의 밝은 픽셀들이 중심을 정하면 좋습니다. 이웃한 두 홀이 붙거나 한 홀이 두 덩어리로 갈라지면 다음 단계의 간격 추정에도 영향을 줍니다.</p>";
  out += facts([
    ["이미지 크기", `${width} × ${height} px`],
    ["검출 대상", "배경보다 밝은 홀"],
    ["추정 잡음", `${fmt(d.noise)} DN`],
    ["흰 덩어리 수", d.components],
    ["홀 중심 후보", `${d.candidate_centers}개`],
    ["격자를 찾은 영역", `${regions.length}개`],
  ]);
  out += fold(
    "어떤 픽셀을 홀로 보는가?",
    "<p>먼저 가우시안 필터(σ = 0.65 px)로 밝기 잡음을 줄입니다. 약 64 px 크기의 구역마다 어두운 쪽 기준(P10)과 밝은 쪽 기준(P98)을 구하고 그 사이를 보간합니다. 위치마다 배경이 달라도 주변보다 충분히 밝은 픽셀을 고를 수 있습니다.</p>" +
      formula(
        "밝기 차이 = 필터를 거친 픽셀 밝기 − P10\n문턱값 = max(0.47 × max(P98 − P10, 4.5 × 잡음), 2.1 × 잡음)",
      ) +
      "<p>밝기 차이가 문턱값을 넘는 이웃 픽셀들을 하나로 묶습니다. 잡음은 두 축을 따라 차분한 픽셀값의 중앙절대편차를 1.349로 나누어 추정합니다.</p>" +
      formula("중심 좌표 = Σ(픽셀 좌표 × 밝기 차이) / Σ(밝기 차이)") +
      "<p>각 덩어리에서 밝기 차이가 최고값의 절반 이상인 픽셀로 중심을 계산합니다. 이 픽셀이 4개 이상이고 축 길이의 비가 8 미만이며 면적이 영상의 6.5% 미만이어야 합니다. 영상 가장자리에 걸친 덩어리는 제외합니다.</p>",
  );
  if (d.rejected.length)
    out +=
      "<h3>격자를 찾지 못한 영역</h3>" +
      table(
        ["픽셀 범위 (끝 제외)", "중심 후보 수", "이유"],
        d.rejected.map((r) => [r.bounds.join(", "), r.candidate_centers, human(r.reason)]),
      );
  return out;
}
function latticeStep() {
  if (!reg) return traceMissing();
  const d = reg.diagnostics,
    bt = d.basis_trace;
  let out = `<p>‘검출된 홀 중심’을 켜고 이웃한 홀을 보세요. 이 영역에서 중심과 가장 가까운 이웃 중심 사이의 대표 거리는 <b>${fmt(reg.pitch)} px</b>입니다. 이 거리가 <b>피치</b>입니다. 한 홀의 폭인 CD는 뒤에서 따로 구합니다.</p>`;
  out +=
    "<p>프로그램은 중심에서 중심으로 반복되는 두 방향을 찾습니다. 기준점에서 두 방향으로 한 칸씩 옮겨 격자점을 예측한 뒤, 검출된 중심들과 가장 잘 겹치도록 간격과 방향을 조정합니다.</p>";
  out += facts([
    ["격자 모양", human(reg.lattice)],
    ["중심 간격(피치)", `${fmt(reg.pitch)} px`],
    ["영역 내 홀 중심", `${reg.n_sites}개`],
    ["격자점에 맞는 중심", `${fmt(100 * d.lattice_inlier_fraction)}%`],
    ["기준점 (x, y)", vector(d.anchor_xy)],
    ["계산에 쓸 홀 모양", human(reg.shape)],
    ["모양 선택", study.shape === "auto" ? "자동 판별" : "사용자 지정"],
    ["홀의 회전각", `${fmt((reg.angle * 180) / Math.PI)}°`],
  ]);
  out += fold(
    "격자점의 좌표와 반복 계산",
    formula(
      `격자점(i, j) = 기준점 + i × a + j × b\na = (${vector(reg.basis[0])}) px    b = (${vector(reg.basis[1])}) px`,
    ) +
      "<p>a와 b는 이미지의 기준점에서 출발하는 두 색 선입니다. 격자점과의 거리가 피치의 0.19배 미만인 중심을 세어 그 비율이 45% 이상인 영역을 채택합니다.</p>" +
      table(
        ["이웃 방향 후보", "Δx (px)", "Δy (px)"],
        bt.neighbor_modes.map((v, i) => [i + 1, ...v.map((x) => fmt(x))]),
      ) +
      table(
        ["계산 순서", "a (px)", "b (px)", "일치한 중심 수"],
        [
          ["초기값", ...bt.initial_basis.map(vector), "—"],
          ...bt.refinements.map((v, i) => [i + 1, ...v.basis.map(vector), v.inliers]),
        ],
      ),
  );
  out +=
    "<h3>홀 모양은 어떻게 골랐을까?</h3><p>정사각형 홀에서는 한 변의 길이를, 원형 홀에서는 지름을, 타원형 홀에서는 두 축의 길이를 맞춥니다. 영상 속 밝은 부분이 길쭉한지, 네 방향으로 대칭인지 살펴 첫 후보를 정합니다.</p>";
  const rows = Object.entries(d.heldout_shape_rms || {}).map(([shape, v]) => [
    human(shape),
    fmt(v),
    fmt(d.spatial_holdout_rms?.[shape]),
  ]);
  out += facts([
    ["중심부 면적 중앙값", `${fmt(d.median_component_area_px)} px²`],
    ["겉보기 축 길이비", fmt(d.apparent_axis_ratio)],
    ["4방향 대칭 지표", fmt(d.fourfold_moment)],
    ["밝기 분포로 본 후보", human(d.moment_shape)],
    ["가장 유력한 모양", human(reg.best)],
    ["자동 판정", d.shape_resolved ? "모양 판별" : "판별 보류"],
  ]);
  if (rows.length) {
    out +=
      "<p>점선 구역에서 반복 무늬의 성분(차수)을 세 개 중 하나씩 남겨 둡니다. 나머지로 모양을 맞춘 뒤, 남겨 둔 차수를 얼마나 잘 예측하는지 비교합니다. 아래 RMS는 예측 오차의 크기로, 작을수록 잘 맞습니다. 두 번째 점선 구역이 있으면 모양과 흐림은 그대로 두고 대비 배율만 새로 맞춰 그곳의 신호도 예측합니다.</p>";
    out +=
      table(["홀 모양", "남겨 둔 차수의 RMS", "다른 구역의 RMS"], rows) +
      facts([
        ["검증용 차수", `${d.tested_orders}개`],
        ["1·2위 오차 차이", fmt(d.shape_margin)],
        ["상대 잡음", fmt(d.noise_fraction)],
        ["다른 구역에서 검증", human(d.spatial_holdout_status)],
      ]);
  } else
    out +=
      "<p>이 영역에서는 차수를 따로 남겨 모양을 검증할 만큼의 근거를 얻지 못했습니다. 자동 판정에는 홀의 밝기 분포를 사용했습니다.</p>";
  return out;
}
function windowStep() {
  if (trace.mean === undefined) return traceMissing();
  return (
    `<p>타일 경계가 홀 한가운데를 지나면 그 자리에서 밝기가 뚝 끊깁니다. 이 경계도 주파수 분석에서는 무늬처럼 보일 수 있습니다. 그래서 중앙 픽셀은 크게, 가장자리 픽셀은 작게 반영합니다.</p>` +
    `<p>‘표시 영상’에서 <b>한(Hann) 가중치</b>를 선택해 중앙에서 가장자리로 마우스를 옮겨 보세요. 가중치가 1에 가까운 값에서 0으로 줄어듭니다. <b>가중치를 적용한 신호</b>에서는 이 타일의 가중 평균 ${fmt(trace.mean, 6)} DN보다 밝은 곳과 어두운 곳이 서로 다른 색으로 보입니다.</p>` +
    facts([
      ["픽셀 범위 (끝 제외)", `${vector(trace.lo)} → ${vector(trace.hi)}`],
      ["타일 내 홀", `${row.n_sites}개`],
      ["가중 평균 밝기", `${fmt(trace.mean, 7)} DN`],
      ["가중치의 합", fmt(trace.window_sum, 7)],
    ]) +
    fold(
      "픽셀 하나가 최종 합에 기여하는 양",
      formula(
        "가중치 W = Hann(x) × Hann(y)\n가중 평균 μ = Σ(밝기 × W) / ΣW\n픽셀 기여도 P = (밝기 − μ) × W / ΣW",
      ) +
        facts([
          ["가장 작은 기여도", `${fmt(trace.weighted_range[0])} DN`],
          ["가장 큰 기여도", `${fmt(trace.weighted_range[1])} DN`],
        ]) +
        "<p>식에서 (0, 0)은 타일 왼쪽 위 픽셀의 중심입니다. 이미지 아래의 좌표는 전체 이미지의 왼쪽 위를 기준으로 표시합니다.</p>",
    )
  );
}
function fourierStep() {
  if (!trace.anchored_re) return traceMissing();
  const period = 1 / radius(order);
  let out =
    "<p>홀들이 일정하게 늘어서 있으면, 한 줄을 따라갈 때 밝고 어두운 부분이 반복됩니다. 같은 간격으로 배치된 홀이라도 폭이 넓으면 한 주기에서 밝은 부분이 더 긴 구간을 차지합니다. 기본 반복과 그보다 촘촘한 반복이 각각 얼마나 강한지 재면 홀 폭을 추정할 단서가 생깁니다.</p>";
  out +=
    "<p>아래 그림에서 점 하나는 한 방향과 한 간격의 반복을 뜻합니다. 격자의 두 방향을 기준으로 각 반복에 붙인 번호가 <b>차수 (h, k)</b>입니다. 예를 들어 (1, 0)은 첫 번째 격자 방향으로 한 칸 갈 때 한 번, (2, 0)은 두 번 반복됩니다. 그림 중심에서 멀수록 더 촘촘한 무늬입니다. 초록 고리를 클릭해 한 차수를 골라 보세요.</p>";
  out += `<canvas id="spectrum" width="460" height="460" aria-label="차수를 클릭할 수 있는 푸리에 스펙트럼"></canvas>
    <p class="legend">초록 고리는 측정한 차수, 주황 고리는 현재 선택입니다. 파란 사각형 두 개는 주변 잡음을 가늠하는 위치입니다. 가로축 fₓ는 오른쪽, 세로축 fᵧ는 아래로 증가합니다 (−0.5~+0.5 회/px).</p>`;
  out +=
    selectedOrders() +
    `<p>선택한 <b>(${hk(order)})</b> 차수는 밝기가 변하는 방향으로 <b>${fmt(period)} px</b>마다 한 번 반복되는 성분입니다. 이 성분의 세기는 ${fmt(mag(order))} DN이고, 여러 차수 주변에서 추정한 잡음은 ${fmt(trace.noise)} DN입니다.</p>`;
  out += facts([
    ["주파수 (fₓ, fᵧ) · 회/px", vector(trace.freq[order])],
    ["실수부, 허수부 (DN)", coordinate(trace.raw_re[order], trace.raw_im[order])],
    ["신호 크기 |A| (DN)", fmt(mag(order))],
    ["주변 신호 1 (DN)", fmt(trace.side1[order])],
    ["주변 신호 2 (DN)", fmt(trace.side2[order])],
  ]);
  out +=
    "<h3>이 차수의 신호는 어디서 올까?</h3><p>이미지의 ‘차수별 기여도’에서 주황 픽셀은 더하고 파란 픽셀은 뺍니다. 반복 간격이 맞으면 여러 홀의 기여가 같은 부호로 쌓이고, 맞지 않으면 서로 상쇄됩니다. ‘실수부’와 ‘허수부’는 같은 간격의 기준 파형을 ¼주기 어긋나게 놓고 각각 더한 두 값입니다. 둘을 함께 쓰면 세기와 위치를 구할 수 있습니다.</p>";
  out += fold(
    "주파수와 잡음의 계산식",
    facts([
      [
        "계산 방식",
        trace.sampler === "Direct DFT" ? "이산 푸리에 변환(DFT) 직접 계산" : "3배 영 채움 FFT 후 3차 보간",
      ],
      ["측정한 차수", `${trace.freq.length}개`],
      ["잡음 기준", `${fmt(trace.noise)} DN`],
    ]) +
      formula(
        "f = (h, k) × (격자 기저 행렬의 역행렬)ᵀ\nAraw(f) = Σ P(x,y) × exp[−2πi (fₓ x + fᵧ y)]\n실수부의 픽셀 기여도 = P × cos(2π f · r)\n허수부의 픽셀 기여도 = −P × sin(2π f · r)",
      ) +
      "<p>대칭으로 겹치는 절반을 제외하고 각 방향으로 5차까지 조사합니다. 두 주파수 성분의 절댓값이 모두 0.445 회/px 미만이어야 합니다. 배경 그림은 원본 격자에서 계산한 FFT 크기를 log(1 + 크기 / 잡음)로 표시한 것입니다. 고리는 실제 측정 위치를 표시합니다.</p>" +
      formula(
        "주변 두 점의 주파수 오프셋 = (+3.6/w, +2.4/h), (−2.3/w, +3.7/h)\n잡음 = max(10⁻¹², 각 차수에서 더 작은 주변 신호 크기의 중앙값)",
      ) +
      "<p>w와 h는 타일의 가로·세로 픽셀 수입니다.</p>" +
      (trace.sampler === "Direct DFT"
        ? ""
        : "<p>이 타일에서는 3배로 영 채움한 FFT를 3차 보간해 위 합을 근사합니다. 표에는 실제 보간 결과가 표시됩니다.</p>"),
  );
  return out;
}
function spectrum() {
  const canvas = $("spectrum");
  if (!canvas) return;
  const gc = canvas.getContext("2d"),
    n = canvas.width;
  const w = trace.hi[0] - trace.lo[0],
    h = trace.hi[1] - trace.lo[1];
  // Bin centers for odd/even fftshift axes differ by half a display pixel.
  const place = ([x, y]) => [
    (x + (Math.floor(w / 2) + 0.5) / w) * n,
    (y + (Math.floor(h / 2) + 0.5) / h) * n,
  ];
  const im = new Image();
  im.onload = () => {
    if (!canvas.isConnected) return;
    gc.imageSmoothingEnabled = false;
    gc.drawImage(im, 0, 0, n, n);
    for (let i = 0; i < trace.freq.length; i++) {
      const [x, y] = place(trace.freq[i]);
      gc.strokeStyle = i === order ? "#ffd27a" : "#60dfc0";
      gc.lineWidth = i === order ? 3 : 1.5;
      gc.beginPath();
      gc.arc(x, y, i === order ? 7 : 4, 0, 2 * Math.PI);
      gc.stroke();
    }
    const [fx, fy] = trace.freq[order];
    for (const [dx, dy] of [
      [3.6 / w, 2.4 / h],
      [-2.3 / w, 3.7 / h],
    ]) {
      const [x, y] = place([
        ((((fx + dx + 0.5) % 1) + 1) % 1) - 0.5,
        ((((fy + dy + 0.5) % 1) + 1) % 1) - 0.5,
      ]);
      gc.strokeStyle = "#73c4ff";
      gc.strokeRect(x - 3, y - 3, 6, 6);
    }
  };
  im.src = "data:image/png;base64," + trace.spectrum;
  canvas.onclick = (e) => {
    const b = canvas.getBoundingClientRect(),
      x = ((e.clientX - b.left) * n) / b.width,
      y = ((e.clientY - b.top) * n) / b.height;
    let best = Infinity,
      idx = order;
    trace.freq.forEach((f, i) => {
      const [a, c] = place(f),
        d = Math.hypot(a - x, c - y);
      if (d < best) {
        idx = i;
        best = d;
      }
    });
    order = idx;
    renderWalk();
    requestDraw();
  };
}
function phaseStep() {
  if (!trace.anchored_re) return traceMissing();
  let out =
    "<p>같은 홀 배열을 오른쪽으로 조금 밀면 홀 폭은 그대로인데 밝기 무늬의 시작 위치가 바뀝니다. 이 시작 위치를 한 주기 안의 각도로 나타낸 값이 <b>위상</b>입니다. 폭을 추정하기 전에 타일 속 배열이 기준 격자에서 얼마나 벗어났는지 먼저 구합니다.</p>";
  out +=
    "<p>한 방향의 줄무늬만으로는 그 줄을 따라 얼마나 움직였는지 알 수 없습니다. 그래서 서로 다른 두 방향에서 뚜렷한 기본 주기를 찾고, 두 방향을 함께 설명하는 이동량 (dx, dy)를 계산합니다. 신호가 강한 방향에 더 큰 가중치를 줍니다.</p>";
  out += facts([
    ["타일 내 기준점 (px)", vector(trace.anchor_local)],
    ["사용한 기본 차수", `${count(trace.fundamental)}개`],
    ["독립된 방향 수", trace.rank],
    ["이동량 (dx, dy) · px", vector(trace.displacement)],
    ["보정 후 위상 오차(RMS)", `${fmt(trace.phase_rms)} rad`],
  ]);
  const ids = indices(trace.fundamental);
  if (trace.phase_err) {
    out += plot(
      ids.map((i, j) => [j, Math.atan2(trace.anchored_im[i], trace.anchored_re[i]), trace.phase_err[j]]),
      "사용한 기본 차수의 순번",
      "위상 (rad)",
      "이동 보정 전",
      "이동 보정 후",
    );
    out +=
      "<p>세로축의 0은 기준 격자와 위치가 맞는다는 뜻입니다. 주황 고리가 여러 차수에서 모두 0에 가까우면 하나의 이동량으로 그 차수들의 위치 차이를 설명할 수 있습니다.</p>";
  }
  out +=
    selectedOrders() +
    facts([
      ["타일 시작점 기준 위상", `${fmt(Math.atan2(trace.raw_im[order], trace.raw_re[order]))} rad`],
      ["격자 기준 실수부, 허수부 (DN)", coordinate(trace.anchored_re[order], trace.anchored_im[order])],
      ["격자 기준 위상", `${fmt(Math.atan2(trace.anchored_im[order], trace.anchored_re[order]))} rad`],
    ]);
  out += fold(
    "이동량의 계산식과 통과 기준",
    formula(
      "격자 기준 계수 A = Araw × exp(+2πi f · 타일 내 기준점)\nf · d ≈ −arg(A) / (2π)    제곱 오차의 가중치 = |A|²",
    ) +
      `<p>기본 차수는 |f| ≤ ${fmt(1.26 / reg.pitch)} 회/px이고 |A| &gt; ${fmt(5 * trace.noise)} DN인 점에서 고릅니다. 이동 거리는 ${fmt(0.35 * reg.pitch)} px 이하, 보정 후 가중 위상 오차(RMS)는 0.18 rad 이하여야 합니다. 2π rad가 한 주기입니다.</p>` +
      table(
        ["차수 (h, k)", "가중치 |A|²", "이동 보정 전 (rad)", "이동 보정 후 (rad)"],
        ids.map((i, j) => [
          hk(i),
          fmt(mag(i) ** 2),
          fmt(Math.atan2(trace.anchored_im[i], trace.anchored_re[i])),
          fmt(trace.phase_err?.[j]),
        ]),
      ),
  );
  if (row.phase_status !== "ok") out += traceMissing();
  return out;
}
function selectionStep() {
  if (!trace.signed) return traceMissing();
  const ids = indices(trace.good),
    maxOrder = Math.max(...ids.map(radius)),
    boundary = Math.min(0.46, 1.22 * maxOrder);
  const threshold = Math.max(4 * trace.noise, 0.008 * Math.max(...trace.freq.map((_, i) => mag(i))));
  let out =
    "<p>위치를 맞췄으니 차수마다 어느 방향으로 얼마나 더해졌는지 비교할 수 있습니다. 여기서 음수도 의미가 있습니다. 단순히 신호가 약하다는 뜻이 아니라, 그 차수에서 기준 파형과 반대 부호로 더해졌다는 뜻입니다.</p>";
  out += `<p>이 타일에서는 세기가 <b>${fmt(threshold)} DN</b>을 넘는 차수 ${ids.length}개로 어디까지 촘촘한 무늬를 읽을 수 있는지 판단합니다. 그 범위 안에서는 약하거나 0에 가까운 차수도 사용합니다. 모델이 큰 신호를 예측한 곳에서 실제 값이 0에 가깝다면 그 홀 폭은 관측과 맞지 않기 때문입니다.</p>`;
  out += facts([
    ["강한 신호 기준", `> ${fmt(threshold)} DN`],
    ["강한 차수", `${ids.length}개`],
    ["강한 차수의 최고 주파수", ids.length ? `${fmt(maxOrder)} 회/px` : "없음"],
    ["사용 주파수 상한", trace.include ? `${fmt(boundary)} 회/px` : "계산 전"],
    ["모델에 쓸 차수", trace.include ? `${count(trace.include)}개` : "계산 전"],
  ]);
  out += plot(
    trace.freq.map((_, i) => [radius(i), trace.signed[i], trace.include?.[i] ? trace.signed[i] : null]),
    "주파수 크기 (회/px)",
    "부호 있는 신호 (DN)",
    "측정한 차수",
    "적합 범위 안의 차수",
  );
  out +=
    "<p>그래프 오른쪽일수록 반복 간격이 짧습니다. 주황 고리는 적합 범위에 든 차수입니다. 표에서 ‘강한 신호’와 ‘적합 범위’를 비교해 보세요.</p>";
  out += fold(
    "차수를 고르는 식",
    formula(
      "위치 보정 후 신호 S(f) = Re[A(f) × exp(+2πi f · d)]\n강한 차수의 조건은 |A| > max(4 × 잡음, 0.008 × 최대 |A|)\n적합 범위는 |f| < min(0.46, 1.22 × 강한 차수의 최고 주파수)",
    ),
  );
  out += table(
    ["차수 (h, k)", "|f| (회/px)", "세기 |A| (DN)", "부호 있는 값 (DN)", "강한 신호", "적합 범위"],
    trace.freq.map((_, i) => [
      hk(i),
      fmt(radius(i)),
      fmt(mag(i)),
      fmt(trace.signed[i]),
      trace.good[i] ? "예" : "아니요",
      trace.include ? (trace.include[i] ? "포함" : "제외") : "—",
    ]),
  );
  if (!trace.fit) out += traceMissing();
  return out;
}
function plot(data, xlabel, ylabel, key1, key2) {
  const w = 560,
    h = 210,
    ox = 68,
    ex = 543,
    oy = 161,
    ey = 25;
  const xs = data.map((v) => v[0]),
    ys = data.flatMap((v) => v.slice(1)).filter(Number.isFinite);
  if (!xs.length || !ys.length) return "";
  const lo = Math.min(...xs),
    hi = Math.max(...xs),
    min = Math.min(0, ...ys),
    max = Math.max(0, ...ys);
  const X = (v) => ox + ((v - lo) / (hi - lo || 1)) * (ex - ox),
    Y = (v) => oy - ((v - min) / (max - min || 1)) * (oy - ey);
  const text = (x, y, s, align = "start") =>
    `<text x="${x}" y="${y}" text-anchor="${align}" font-size="11" fill="#415957">${esc(s)}</text>`;
  let svg =
    `<svg class="plot" viewBox="0 0 ${w} ${h}" role="img" aria-label="${esc(xlabel + "에 따른 " + ylabel)}">` +
    text(10, 16, ylabel) +
    text((ox + ex) / 2, 201, xlabel, "middle");
  for (let i = 0; i < 4; i++) {
    const v = min + ((max - min) * i) / 3,
      y = Y(v);
    svg += `<path d="M${ox} ${y}H${ex}" stroke="#cbdad3"/>` + text(ox - 6, y + 4, fmt(v, 3), "end");
  }
  for (let i = 0; i < 4; i++) {
    const v = lo + ((hi - lo) * i) / 3;
    svg += text(X(v), 180, fmt(v, 3), "middle");
  }
  for (const [x, a, b] of data) {
    if (Number.isFinite(a))
      svg += `<circle cx="${X(x)}" cy="${Y(a)}" r="3.6" fill="#117769"><title>${esc(key1 + " · " + fmt(x) + ", " + fmt(a))}</title></circle>`;
    if (Number.isFinite(b))
      svg += `<circle cx="${X(x)}" cy="${Y(b)}" r="5.1" fill="none" stroke="#aa5d17" stroke-width="1.5"><title>${esc(key2 + " · " + fmt(x) + ", " + fmt(b))}</title></circle>`;
  }
  return (
    svg +
    `</svg><p class="legend"><i class="swatch" style="background:#117769"></i>${esc(key1)} <i class="swatch" style="border:2px solid #aa5d17"></i>${esc(key2)}</p>`
  );
}
function solverStop(message) {
  if (message.includes("ftol") && message.includes("xtol"))
    return "오차와 매개변수의 변화가 모두 허용치보다 작아 탐색을 마쳤습니다.";
  if (message.includes("ftol")) return "오차의 변화가 허용치보다 작아 탐색을 마쳤습니다.";
  if (message.includes("xtol")) return "매개변수의 변화가 허용치보다 작아 탐색을 마쳤습니다.";
  if (message.includes("gtol")) return "오차 함수의 기울기가 허용치보다 작아 탐색을 마쳤습니다.";
  if (message.includes("maximum number")) return "허용된 계산 횟수에 도달해 탐색을 마쳤습니다.";
  return message;
}
function fitStep() {
  const f = trace.fit;
  if (!f) return traceMissing();
  const ids = indices(trace.include);
  let out =
    "<p>작은 홀이 흐리게 찍혀도 영상에서 밝은 부분이 넓어 보일 수 있습니다. 그래서 폭과 흐림을 함께 바꿔 가며, 각 조합이 앞 단계의 차수들을 얼마나 잘 설명하는지 비교합니다. 흐림이 커지면 특히 촘촘한 무늬가 약해집니다. 홀 폭이 바뀌면 차수마다 신호가 약해지거나 부호가 바뀌는 위치도 달라질 수 있습니다.</p>";
  out += `<p>서로 다른 폭 세 곳에서 계산을 시작해 오차가 가장 작은 결과를 골랐습니다. 이 타일에서 가장 잘 맞은 홀의 두 축은 <b>${fmt(f.width, 5)} × ${fmt(f.height, 5)} px</b>입니다. 이 값으로 CD를 보고할 수 있는지는 다음 단계에서 판정합니다.</p>`;
  out += facts([
    ["정규화 기준", `${fmt(f.scale)} DN`],
    ["오차 가중치의 분모 σ", fmt(f.error[0])],
    ["선택한 시작점", `3개 중 ${f.winner + 1}번째`],
    ["홀의 두 축", `${fmt(f.width)} × ${fmt(f.height)} px`],
    ["영상 흐림 σ (x, y)", `${coordinate(row.blur_x_px, row.blur_y_px)} px`],
    ["대비 배율", fmt(f.gain)],
  ]);
  out += plot(
    ids.map((i, j) => [radius(i), f.target[j], f.predicted[j]]),
    "주파수 크기 (회/px)",
    "정규화한 신호",
    "측정값",
    "모델 예측",
  );
  const worst = f.residual.reduce(
    (best, val, j) => (Math.abs(val) > Math.abs(f.residual[best]) ? j : best),
    0,
  );
  out += `<p>같은 차수의 초록 점과 주황 고리가 겹칠수록 예측이 측정과 잘 맞습니다. 이 타일에서 차이가 가장 큰 차수는 <b>(${hk(ids[worst])})</b>입니다. 정규화한 측정값은 ${fmt(f.target[worst])}, 예측값은 ${fmt(f.predicted[worst])}입니다.</p>`;
  out += fold(
    "모델이 한 차수의 신호를 예측하는 식",
    "<p>먼저 모든 신호를 같은 기준으로 나눕니다. 홀의 모양과 폭이 만드는 신호에 영상 흐림, 한 픽셀 안에서 밝기가 평균되는 효과, 영상 대비를 차례로 반영합니다. 측정값과 예측값의 차이를 잔차라고 합니다.</p>" +
      formula(
        "측정값 = S / 적합 범위 내 최대 |S|\nσ = max(잡음 / 최대 |S|, 0.008)\n예측값 = 대비 배율 × 홀 모양 계수 × 흐림 계수 × 픽셀 계수\n비용 = ½ Σ [(예측값 − 측정값) / σ]²",
      ) +
      formula(
        (reg.shape === "square"
          ? "홀 모양 계수 = sinc(w f∥) × sinc(h f⊥)"
          : "z = π √[(w f∥)² + (h f⊥)²]\n홀 모양 계수 = 2 J₁(z) / z") +
          "\n흐림 계수 = exp[−2π² ((σx fx)² + (σy fy)²)]\n픽셀 계수 = sinc(fx) × sinc(fy)",
      ) +
      "<p>w와 h는 홀의 두 축 길이이고, f∥와 f⊥는 홀의 방향에 맞춰 나눈 주파수 성분입니다. 원과 정사각형은 두 축의 길이를 같게 둡니다. 탐색 범위는 크기가 피치의 0.075~1.20배, 각 방향의 흐림 σ가 피치의 0.004~0.35배, 대비 배율의 자연로그가 −2~4입니다.</p>",
  );
  out += fold(
    "차수별 예측값과 잔차",
    table(
      [
        "차수 (h, k)",
        "측정값",
        "홀 모양 계수",
        "흐림 계수",
        "픽셀 계수",
        "예측값",
        "예측 − 측정",
        "잔차 / σ",
      ],
      ids.map((i, j) => [
        hk(i),
        ...[
          f.target[j],
          f.form[j],
          f.mtf[j],
          f.pixel[j],
          f.predicted[j],
          f.predicted[j] - f.target[j],
          f.residual[j],
        ].map((v) => fmt(v, 6)),
      ]),
    ),
  );
  const sizeLabels = reg.shape === "ellipse" ? ["폭", "높이"] : ["크기"];
  out += fold(
    "어떤 차수가 크기와 흐림을 구분하는가?",
    "<p>표의 각 열은 한 변수를 조금 바꿨을 때 그 차수의 가중 잔차가 얼마나 변하는지 보여 줍니다. 크기와 흐림의 단위는 피치의 배수입니다. 마지막 열들은 흐림과 대비를 조절해도 설명할 수 없는 크기 변화를 나타냅니다. 이 값들이 모두 0에 가까우면 신호만으로 크기를 정하기 어렵습니다.</p>" +
      table(
        [
          "차수 (h, k)",
          ...sizeLabels,
          "x 흐림",
          "y 흐림",
          "로그 대비",
          ...sizeLabels.map((s) => s + " 고유 성분"),
        ],
        ids.map((i, j) => [
          hk(i),
          ...f.jacobian[j].map((v) => fmt(v)),
          ...f.projected_size[j].map((v) => fmt(v)),
        ]),
      ),
  );
  out += "<h3>세 시작점에서 시도한 값</h3>";
  for (const [i, run] of f.starts.entries())
    out += fold(
      `시작점 ${i + 1} · 최종 비용 ${fmt(run.cost, 6)}${i === f.winner ? " · 선택됨" : ""}`,
      `<p>${esc(solverStop(run.message))} 각 행은 실제로 평가한 조합 하나입니다.</p>` +
        table(
          ["시도", "폭 (px)", "높이 (px)", "σx (px)", "σy (px)", "대비 배율", "비용"],
          run.evaluations.map((r, j) => [j + 1, ...r.map((v) => fmt(v, 6))]),
        ),
    );
  return out;
}
function gates() {
  const t = trace;
  const rows = [];
  function add(name, val, limit, pass) {
    rows.push([name, val, limit, pass ? "통과" : "미통과"]);
  }
  add(
    "타일의 픽셀 범위",
    `${vector(t.lo)} → ${vector(t.hi)}`,
    "이미지 안",
    t.lo.every((x) => x >= 0) && t.hi[0] <= width && t.hi[1] <= height,
  );
  if (row.status === "incomplete_native_footprint") return rows;
  add("타일 안의 홀 수", row.n_sites, `≥ ${fmt(t.minimum_sites, 6)}`, row.n_sites >= t.minimum_sites);
  add(
    "타일의 짧은 변",
    Math.min(t.hi[0] - t.lo[0], t.hi[1] - t.lo[1]) + " px",
    `≥ ${fmt(5 * reg.pitch)} px`,
    Math.min(t.hi[0] - t.lo[0], t.hi[1] - t.lo[1]) >= 5 * reg.pitch,
  );
  if (row.status === "insufficient_pattern_coverage") return rows;
  add("측정할 수 있는 차수 수", t.freq.length, "≥ 5", t.freq.length >= 5);
  if (!t.fundamental) return rows;
  add("기본 차수 수", count(t.fundamental), "≥ 2", count(t.fundamental) >= 2);
  add("독립된 방향 수", t.rank, "2", t.rank === 2);
  if (!t.displacement) return rows;
  add(
    "위치 보정 거리",
    `${fmt(Math.hypot(...t.displacement))} px`,
    `≤ ${fmt(0.35 * reg.pitch)} px`,
    Math.hypot(...t.displacement) <= 0.35 * reg.pitch,
  );
  add("보정 후 위상 오차(RMS)", fmt(t.phase_rms), "≤ 0.18 rad", t.phase_rms <= 0.18);
  if (row.phase_status !== "ok") return rows;
  add("홀 모양", human(reg.shape), "판별 또는 사용자 지정", reg.shape !== "ambiguous");
  if (!t.good) return rows;
  const min = reg.shape === "ellipse" ? 7 : 5,
    reach = Math.max(...indices(t.good).map(radius));
  add("강한 차수 수", count(t.good), `≥ ${min}`, count(t.good) >= min);
  if (count(t.good) >= min)
    add("강한 차수의 최고 주파수", fmt(reach), `≥ ${fmt(1.8 / reg.pitch)} 회/px`, reach >= 1.8 / reg.pitch);
  if (!t.include) return rows;
  add("적합 범위에 든 차수 수", count(t.include), "≥ 6", count(t.include) >= 6);
  if (!t.fit) return rows;
  add("최적화 종료 상태", t.fit.success ? "수렴" : "실패", "수렴", t.fit.success);
  add(
    "추정한 크기의 위치",
    t.fit.cd_at_bound ? "탐색 경계에 닿음" : "탐색 범위 안쪽",
    "탐색 범위 안쪽",
    !t.fit.cd_at_bound,
  );
  add("변수 구분의 조건수", fmt(row.condition), "≤ 10,000", row.condition !== null && row.condition <= 1e4);
  add("크기 고유 민감도", fmt(t.fit.sensitivity), "≥ 7", t.fit.sensitivity >= 7);
  add("정규화한 모델 오차(RMS)", fmt(row.fit_rms), "≤ 0.095", row.fit_rms <= 0.095);
  return rows;
}
function qualificationStep() {
  if (!row) return traceMissing();
  const checks = gates();
  let out = "";
  if (row.status === "ok") {
    const nm = study.pixel_nm === null ? "" : ` · ${fmt(row.cd_px * study.pixel_nm, 5)} nm`;
    const dimension = { square: "정사각형 한 변의 길이", circle: "원의 지름", ellipse: "타원의 긴 지름" }[
      reg.shape
    ];
    out += `<div class="result">${fmt(row.cd_px, 6)} px${nm}</div><p>이 값은 타일 안의 홀 <b>${row.n_sites}개</b>가 함께 만든 반복 신호에 가장 잘 맞는 <b>${dimension}</b>입니다. 이 타일을 대표하는 치수(CD) 하나를 산출했습니다.</p>`;
    out +=
      "<p><b>홀 확대</b>를 누르고 <b>모델 윤곽</b>을 켰다 꺼 보세요. 주황 윤곽은 타일에서 구한 같은 크기를 각 격자 위치에 그린 것입니다. 한 홀에서만 어긋나는지, 여러 홀에서 같은 방향으로 어긋나는지 살펴보세요.</p>";
    out += facts([
      ["홀의 첫 번째 축", `${fmt(row.cd_x_px, 6)} px`],
      ["그에 수직인 축", `${fmt(row.cd_y_px, 6)} px`],
      ["같은 면적을 갖는 원의 지름", `${fmt(row.area_diameter_px, 6)} px`],
      ["한 픽셀의 실제 길이", study.pixel_nm === null ? "미입력" : `${fmt(study.pixel_nm)} nm/px`],
    ]);
    out += formula(
      `CD = 두 축 중 큰 값 = max(${fmt(row.cd_x_px, 6)}, ${fmt(row.cd_y_px, 6)}) px\n면적 환산 지름 = ${reg.shape === "square" ? "2 √(폭 × 높이 / π)" : "√(폭 × 높이)"}${study.pixel_nm === null ? "" : `\n실제 단위로 환산 = ${fmt(row.cd_px, 7)} px × ${study.pixel_nm} nm/px = ${fmt(row.cd_px * study.pixel_nm, 7)} nm`}`,
    );
    if (study.pixel_nm === null) out += "<p>픽셀 크기를 입력하면 같은 CD를 nm로도 볼 수 있습니다.</p>";
  } else {
    out += note(`CD 산출 보류 · ${human(row.status)}`);
    const failed = checks.filter(([, , , result]) => result === "미통과");
    if (failed.length) {
      const [name, value, limit] = failed[0];
      out += `<p>처음 통과하지 못한 항목은 <b>${esc(name)}</b>입니다. 이 타일의 값은 <b>${esc(value)}</b>이고 통과 기준은 <b>${esc(limit)}</b>입니다. 아래 표에는 실제로 확인한 단계까지의 값이 나옵니다.</p>`;
    }
  }
  out +=
    "<h3>CD를 보고할 근거가 충분한가요?</h3>" +
    table(["확인 항목", "이 타일의 값", "통과 기준", "판정"], checks);
  out +=
    "<p>‘모델 오차’는 예측이 실제 신호와 얼마나 가까운지 보여 줍니다. 오차가 작아도 다른 폭과 흐림이 비슷한 신호를 만들 수 있습니다. ‘조건수’가 너무 크거나 ‘크기 고유 민감도’가 너무 작으면 폭 하나를 안정적으로 정하기 어려워 CD 산출을 보류합니다.</p>";
  const reasons = new Map();
  for (const t of tiles) reasons.set(t.status, (reasons.get(t.status) || 0) + 1);
  out += fold(
    "전체 이미지의 타일 판정",
    table(
      ["판정", "타일 수"],
      [...reasons].map(([k, v]) => [human(k), v]),
    ),
  );
  out +=
    "<p>통과는 이 영상에서 해당 모델로 CD를 구할 근거가 충분하다는 뜻입니다. 실제 치수와의 오차는 독립적으로 측정한 홀과 비교하고, 반복 측정 시 편차는 같은 영역을 여러 번 촬영해 확인할 수 있습니다.</p>";
  return out;
}
const panes = [
  discoveryStep,
  latticeStep,
  windowStep,
  fourierStep,
  phaseStep,
  selectionStep,
  fitStep,
  qualificationStep,
];
function renderWalk() {
  $("walk").innerHTML = `<h2>${steps[stage]}</h2>` + panes[stage]();
  if ($("order"))
    $("order").onchange = (e) => {
      order = Number(e.target.value);
      renderWalk();
      requestDraw();
    };
  spectrum();
}
function setLayer(mode) {
  if (tileLayer(mode) && trace.mean === undefined) mode = "raw";
  $("layer").value = mode;
  $("layerhint").textContent = layerHints[mode];
  if (study.white_is_zero && mode === "raw")
    $("layerhint").textContent +=
      " 이 TIFF는 0이 흰색이므로 밝은 홀의 분석값이 커지도록 반전했습니다. 픽셀을 가리키면 저장값과 분석값을 함께 볼 수 있습니다.";
  $("stretch").disabled = mode !== "raw";
  requestDraw();
}
function chooseTile(idx, recenter) {
  tileIndex = idx;
  row = tiles[idx] || null;
  trace = row ? JSON.parse($(`tile-${idx}`).textContent) : {};
  order = 0;
  if (row && regions[regionIndex]?.id !== row.region_id) {
    regionIndex = regions.findIndex((r) => r.id === row.region_id);
    reg = regions[regionIndex];
    populateTiles();
  }
  $("region").value = String(regionIndex);
  $("tile").value = String(idx);
  $("selection").textContent = row
    ? `홀 ${row.n_sites}개 · ${human(row.status)}${row.status === "ok" ? ` · CD ${fmt(row.cd_px, 5)} px` : ""}`
    : "완전한 타일 없음";
  $("focus").disabled = !row;
  $("detail").disabled = !reg;
  $("outlines").disabled = row?.status !== "ok";
  for (const op of $("layer").options) if (tileLayer(op.value)) op.disabled = trace.mean === undefined;
  setLayer($("layer").value || "raw");
  if (recenter && row) fitTile();
  renderWalk();
}
function populateTiles() {
  const ids = tiles.flatMap((t, i) => (t.region_id === reg?.id ? [i] : []));
  $("tile").replaceChildren(
    ...ids.map((i) => new Option(`(${tiles[i].tile_i}, ${tiles[i].tile_j}) · ${human(tiles[i].status)}`, i)),
  );
  if (!ids.length) $("tile").add(new Option("없음", -1));
  $("tile").disabled = !ids.length;
  return ids;
}
function chooseRegion(idx) {
  regionIndex = idx;
  reg = regions[idx] || null;
  const ids = populateTiles();
  chooseTile(ids.find((i) => tiles[i].status === "ok") ?? ids[0] ?? -1, false);
}
function changeStage(n) {
  stage = clamp(n, 0, 7);
  $("stage").value = String(stage);
  $("prev").disabled = stage === 0;
  $("next").disabled = stage === 7;
  $("sites").checked = stage === 1;
  $("outlines").checked = stage === 7 && row?.status === "ok";
  setLayer(
    trace.mean !== undefined && stage === 2
      ? "weighted"
      : trace.mean !== undefined && stage === 3
        ? "real"
        : "raw",
  );
  if ((stage === 2 || stage === 3) && row) fitTile();
  renderWalk();
}
function holeDetail() {
  if (!reg) return;
  const x = row?.x ?? cam.x,
    y = row?.y ?? cam.y,
    p = reg.pitch;
  let target = [x, y],
    distance = Infinity;
  visitSites(reg, [x - 3 * p, y - 3 * p, x + 3 * p, y + 3 * p], (a, b) => {
    if (Math.hypot(a - x, b - y) < distance) {
      target = [a + 0.5, b + 0.5];
      distance = Math.hypot(a - x, b - y);
    }
  });
  fitBox(target[0] - 2 * p, target[1] - 2 * p, 4 * p, 4 * p);
}
$("source").textContent =
  `${study.file} · 페이지 ${study.page} (0부터 시작) · ${width.toLocaleString()} × ${height.toLocaleString()} px · ${study.bits}비트 흑백${study.origin ? " · " + human(study.origin) : ""}`;
$("yield").textContent = `${tiles.filter((t) => t.status === "ok").length} / ${tiles.length}`;
$("foot").textContent =
  `왼쪽 위 픽셀부터 ${tileSide} × ${tileSide} px씩 나눠 타일 하나당 CD 하나를 구합니다. 초록 테두리는 CD 산출, 주황 테두리는 판정 보류, 흰 테두리는 현재 선택입니다. 테두리가 없는 여백이나 영역 경계에는 온전한 타일이 들어가지 않습니다.`;
for (const [v, name] of Object.entries(layerNames)) $("layer").add(new Option(name, v));
regions.forEach((r, i) => $("region").add(new Option(`${r.id + 1} · ${human(r.shape)}`, i)));
if (!regions.length) {
  $("region").add(new Option("없음", 0));
  $("region").disabled = true;
}
steps.forEach((s, i) => $("stage").add(new Option(`${i + 1} / ${steps.length}   ${s}`, i)));
$("region").onchange = (e) => {
  chooseRegion(Number(e.target.value));
  if (reg) fitBox(reg.bounds[0], reg.bounds[1], reg.bounds[2] - reg.bounds[0], reg.bounds[3] - reg.bounds[1]);
};
$("tile").onchange = (e) => chooseTile(Number(e.target.value), true);
$("stage").onchange = (e) => changeStage(Number(e.target.value));
$("prev").onclick = () => changeStage(stage - 1);
$("next").onclick = () => changeStage(stage + 1);
$("layer").onchange = (e) => setLayer(e.target.value);
$("field").onclick = () => fitBox(0, 0, width, height);
$("focus").onclick = fitTile;
$("detail").onclick = holeDetail;
$("in").onclick = () => zoom(1.5);
$("out").onclick = () => zoom(1 / 1.5);
for (const id of ["boxes", "sites", "outlines", "stretch"]) $(id).onchange = requestDraw;
new ResizeObserver(requestDraw).observe(cv);
chooseRegion(
  Math.max(
    0,
    regions.findIndex((r) => tiles.some((t) => t.region_id === r.id && t.status === "ok")),
  ),
);
changeStage(0);
fitBox(0, 0, width, height);
