  // =====================================================================
  // draw.js: the close-ups (DRAW). Each draws on the 300 × 170 canvas from the live state: L.S is what the
  // 3D view drew this frame, L.st the beat clock, L.beat the stage (pb), and the LIVE values of apply.js.
  // Colours mean what they mean in the model: DN white to grey, reference sky, accepted mint, rejected red,
  // tile T and opening A gold, what a method measures violet, blur orange, instrument geometry teal,
  // background and dark level slate. Numbers marked 예시 are computed from the synthetic tile.
  // =====================================================================
  Object.assign(C, {
    sky: '#6CC8FF', mint: '#7FE0B0', red: '#FF6B6B', gold: '#FFC56B', violet: '#A99BFF',
    orange: '#FFA24C', teal: '#4FD1C5', slate: '#8C9BB4', pink: '#FF8FC7'
  });
  const cuLerp = (a, b, t) => a + (b - a) * t;
  const cuGrey = (v) => { const g = Math.round(26 + 220 * clamp01(v)); return 'rgb(' + g + ',' + g + ',' + g + ')'; };
  const cuFrame = (p, x, y, w, h, xl, yl) => {
    p.rect(x, y, w, h, '#10131A', C.grid, 4);
    if (xl) p.text(xl, x + w, y + h + 13, { align: 'right', size: 10.5, color: C.mute });
    if (yl) p.text(yl, x + 2, y - 5, { size: 10.5, color: C.mute });
  };
  // a curve y = fn(x) sampled over [x0, x1], mapped into the box (bx, by, bw, bh) with y range [y0, y1]
  const cuCurve = (p, fn, x0, x1, y0, y1, bx, by, bw, bh, col, w, dash, a) => {
    const pts = [];
    for (let i = 0; i <= 80; i++) {
      const x = cuLerp(x0, x1, i / 80);
      pts.push([bx + bw * i / 80, by + bh - bh * (fn(x) - y0) / (y1 - y0)]);
    }
    p.line(pts, col, w || 1.6, dash, a);
    return pts;
  };
  // a horizontal bar with its label on the left and its value on the right
  const cuBar = (p, y, label, f, col, val, k, lw) => {
    const x0 = lw || 112;
    p.text(label, x0 - 6, y + 12, { align: 'right', size: 10.5 });
    p.rect(x0, y, 280 - x0, 16, C.body, C.line, 3);
    p.rect(x0, y, Math.max(0.5, (280 - x0) * f * (k == null ? 1 : k)), 16, col, null, 3);
    const end = x0 + Math.max(4, (280 - x0) * f * (k == null ? 1 : k));
    // a long bar carries its value inside, so the text never runs past the panel
    if (val && f > 0.75) p.text(val, end - 5, y + 12, { align: 'right', size: 10.5, w: 700, color: '#0B0E14', alpha: k });
    else if (val) p.text(val, end + 4, y + 12, { size: 10.5, w: 700, color: C.white, alpha: k });
  };
  // a tile thumbnail: a square of holes on a lattice (pitch and diameter in thumbnail px)
  const cuHoles = (p, x, y, s, pitch, d, col, a) => {
    p.rect(x, y, s, s, '#232833', C.line, 2);
    for (let yy = y + pitch / 2; yy < y + s; yy += pitch) for (let xx = x + pitch / 2; xx < x + s; xx += pitch) p.dot(xx, yy, d / 2, col || '#E6E9EF', a);
  };

  const DRAW = {
    // intro 3: the seven methods in three families; the one the bench lights is bright
    families(p, L) {
      const lit = { raw: ['raw'], flux: ['flux'], contour: ['contour'], pooled: ['pooled'], fit: ['model', 'differential'], harm: ['harmonic'],
        fam0: ['raw', 'flux'], fam1: ['contour', 'pooled'], fam2: ['model', 'differential', 'harmonic'] }[L.S.emph] || [];
      [['밝기를 더함', ['raw', 'flux'], '블러 안 씀'], ['경계를 찾음', ['contour', 'pooled'], '블러 안 씀'], ['모델로 맞춤', ['model', 'differential', 'harmonic'], '블러를 씀']].forEach((g, gi) => {
        const x = 52 + gi * 98;
        const k = ent(L, 0.2 + gi * 0.4, 0.5);
        p.text(g[0], x, 22, { align: 'center', w: 700, alpha: k });
        g[1].forEach((m, i) => {
          const on = lit.indexOf(m) >= 0;
          p.fade(k);
          p.rect(x - 44, 34 + i * 30, 88, 22, on ? C.violet : C.body, on ? null : C.line, 5);
          p.fade(1);
          p.text(m, x, 50 + i * 30, { align: 'center', size: 11, w: 700, color: on ? '#14101F' : C.text, alpha: k });
        });
        p.text(g[2], x, 156, { align: 'center', size: 10.5, color: gi === 2 ? C.orange : C.slate, alpha: k });
      });
    },

    // scan 1: the field of view spans the stripe; four boards record its four columns, each into its own file
    boards4(p, L) {
      const x0 = 30, w = 96, y0 = 22, h = 136;
      p.rect(x0, y0, w, h, '#232833', C.teal, 3);
      for (let y = y0 + 6; y < y0 + h; y += 9) for (let x = x0 + 6; x < x0 + w; x += 9) p.dot(x, y, 1.5, cuGrey(0.6), 0.6);
      const fy = y0 + 8 + (h - 46) * frac((L.st || 0) / 5);
      ['#4FD1C5', '#2E8F87', '#4FD1C5', '#2E8F87'].forEach((c, b) => p.rect(x0 + b * w / 4, fy, w / 4, 30, c, null, 0));
      p.rect(x0, fy, w, 30, null, '#E8FBFF', 0);
      p.text('stripe 1', x0 + w / 2, 14, { align: 'center', size: 10.5, w: 700 });
      p.arrow(x0 + w + 8, y0 + 20, x0 + w + 8, y0 + h - 10, C.teal, 1.2, 5);
      for (let b = 0; b < 4; b++) {
        const k = ent(L, 0.4 + 0.25 * b, 0.4);
        const yy = 30 + b * 34;
        p.line([[x0 + (b + 0.5) * w / 4, fy + 15], [186, yy + 12]], 'rgba(79,209,197,0.55)', 1, [3, 3], k);
        p.fade(k);
        p.rect(186, yy, 98, 24, C.body, C.teal, 4);
        p.fade(1);
        p.text('1_1_' + (b + 1) + '.tiff', 235, yy + 16, { align: 'center', size: 11, w: 700, alpha: k });
      }
    },

    // scan 3, mapnext 1: the even stripe is scanned upward, so its file starts at the mask's bottom
    orient(p, L) {
      p.text('마스크 위', 70, 18, { align: 'center', w: 700 });
      [[34, 1], [74, -1]].forEach((s, i) => {
        p.rect(s[0], 28, 32, 120, '#232833', C.line, 2);
        for (let n = 0; n < 3; n++) {
          const yy = s[1] > 0 ? 48 + n * 40 : 128 - n * 40;
          p.text(String(n + 1), s[0] + 16, yy + 4, { align: 'center', size: 10.5, color: C.mute });
        }
        p.dot(s[0] + 9, 36, 3.5, C.gold);
        const ay = s[1] > 0 ? [40, 138] : [138, 40];
        p.arrow(s[0] + 26, ay[0], s[0] + 26, ay[1], C.teal, 1.4, 6);
        p.text('stripe ' + (i + 1), s[0] + 16, 162, { align: 'center', size: 10.5 });
      });
      const k = ent(L, 0.8, 0.6);
      p.text('저장된 영상', 218, 18, { align: 'center', w: 700, alpha: k });
      p.fade(k);
      [[182, 1], [222, -1]].forEach((s, i) => {
        p.rect(s[0], 28, 32, 120, '#232833', C.line, 2);
        for (let n = 0; n < 3; n++) p.text(String(n + 1), s[0] + 16, 52 + n * 40, { align: 'center', size: 10.5, color: C.mute });
        p.dot(s[0] + 9, s[1] > 0 ? 36 : 140, 3.5, C.gold);
        p.text(i ? '뒤집힘' : '그대로', s[0] + 16, 162, { align: 'center', size: 10.5, w: 700, color: i ? C.gold : C.text });
      });
      p.fade(1);
      p.arrow(118, 88, 170, 88, C.mute, 1.2, 6);
    },

    // scan 5: one board page and what it covers at the typical pixel size
    pageDims(p, L) {
      p.rect(40, 30, 81, 120, cuGrey(0.35), C.line, 2);
      for (let y = 38; y < 150; y += 8) for (let x = 46; x < 121; x += 8) p.dot(x, y, 2, cuGrey(0.85));
      p.text('1,376 px', 80, 24, { align: 'center', size: 10.5, color: C.teal, w: 700 });
      p.text('2,048', 34, 88, { align: 'right', size: 10.5, color: C.teal, w: 700 });
      p.text('px', 34, 101, { align: 'right', size: 10.5, color: C.teal });
      const rows = [['8-bit, 0~255 DN', C.text], ['21 nm/px일 때(예)', C.mute], ['28.9 × 43.0 µm', C.teal], ['1,500장 = 64.5 mm', C.teal]];
      rows.forEach((r, i) => p.text(r[0], 140, 50 + i * 26, { size: i === 1 ? 10.5 : 12, w: i === 1 ? 500 : 700, color: r[1], alpha: ent(L, 0.3 + 0.4 * i, 0.4) }));
    },

    // merge 2: each board gives up the 16 shared columns nearer its own edge
    overlap(p, L) {
      const g = ent(L, 0.8, 0.5);
      const m = ent(L, 1.6, 0.5);
      p.text('board 1', 18, 36, { size: 10.5, color: C.mute });
      p.rect(20, 40, 150, 26, cuGrey(0.4), C.line, 2);
      p.text('board 2', 280, 82, { align: 'right', size: 10.5, color: C.mute });
      p.rect(130, 86, 150, 26, cuGrey(0.4), C.line, 2);
      p.rect(130, 40, 40, 26, 'rgba(108,200,255,0.25)', C.sky, 0);
      p.rect(130, 86, 40, 26, 'rgba(108,200,255,0.25)', C.sky, 0);
      p.text('같은 32열', 150, 30, { align: 'center', size: 10.5, w: 700, color: C.sky });
      p.fade(g);
      p.rect(150, 40, 20, 26, 'rgba(12,14,19,0.75)', null, 0);
      p.rect(130, 86, 20, 26, 'rgba(12,14,19,0.75)', null, 0);
      p.text('16', 140, 57, { align: 'center', size: 10.5, w: 700, color: C.white });
      p.text('16', 160, 103, { align: 'center', size: 10.5, w: 700, color: C.white });
      p.fade(m);
      p.rect(20, 128, 130, 18, cuGrey(0.45), null, 2);
      p.rect(150, 128, 130, 18, cuGrey(0.4), null, 2);
      p.line([[150, 124], [150, 150]], C.teal, 2);
      p.text('seam', 150, 164, { align: 'center', size: 10.5, w: 700, color: C.teal });
      p.text('합친 페이지', 22, 164, { size: 10.5, color: C.mute });
      p.fade(1);
    },

    // merge 4: the 32 shared columns of a seam, correlated
    seamCorr(p, L) {
      [['같은 패턴', 0.97, C.mint, true], ['빈 페이지', 0.08, C.red, false]].forEach((c, i) => {
        const x = 30 + i * 140;
        p.text(c[0], x + 50, 20, { align: 'center', w: 700 });
        for (let s = 0; s < 2; s++) {
          p.rect(x + 22 + s * 30, 28, 24, 70, '#232833', C.line, 2);
          for (let n = 0; n < 7; n++) {
            if (c[3]) p.dot(x + 34 + s * 30, 34 + n * 10, 3, cuGrey(0.85));
            else p.dot(x + 28 + s * 30 + ((n * 7 + s * 13) % 12), 34 + n * 10, 1.2, cuGrey(0.4 + 0.1 * ((n + s) % 3)));
          }
        }
        const k = ent(L, 0.6 + 0.4 * i, 0.6);
        p.rect(x, 112, 100, 14, C.body, C.line, 3);
        p.rect(x, 112, 100 * c[1] * k, 14, c[2], null, 3);
        p.text(c[1].toFixed(2), x + 50, 142, { align: 'center', size: 12, w: 700, color: c[2], alpha: k });
      });
      p.text('상관계수, 예시 값', 150, 162, { align: 'center', size: 10.5, color: C.mute });
    },

    // merge 5: reading one page of each board in turn against 64 MB blocks
    readTime(p, L) {
      p.text('합성 segment 16.9 GB, SATA 디스크', 150, 20, { align: 'center', size: 10.5, color: C.mute });
      [['페이지씩 번갈아', 140, 150, C.slate], ['64 MB씩 묶어', 103, 109, C.mint]].forEach((r, i) => {
        const y = 46 + i * 46;
        const k = ent(L, 0.3 + 0.5 * i, 0.7);
        p.text(r[0], 104, y + 13, { align: 'right', size: 11, w: 700 });
        p.rect(110, y, 170, 18, C.body, C.line, 3);
        p.rect(110, y, 170 * r[1] / 160 * k, 18, r[3], null, 3);
        p.rect(110 + 170 * r[1] / 160 * k, y, 170 * (r[2] - r[1]) / 160 * k, 18, r[3] === C.mint ? 'rgba(127,224,176,0.4)' : 'rgba(140,155,180,0.4)', null, 0);
        p.text(r[1] + '~' + r[2] + ' s', 110, y + 34, { size: 10.5, w: 700, color: C.white, alpha: k });
      });
      p.text('2026-11 측정', 280, 162, { align: 'right', size: 10.5, color: C.faint });
    },

    // tiles 2: 10 µm at 21 nm becomes 476 px
    tileSize(p, L) {
      p.rect(24, 40, 96, 96, '#232833', C.gold, 3);
      for (let y = 46; y < 136; y += 7) for (let x = 30; x < 120; x += 7) p.dot(x, y, 1.6, cuGrey(0.8));
      p.text('476 px', 72, 32, { align: 'center', size: 11, w: 700, color: C.gold });
      p.text('타일 T', 72, 154, { align: 'center', size: 10.5, color: C.gold });
      [['10 µm ÷ 21 nm = 476.2', C.text], ['가장 가까운 짝수: 476', C.gold], ['한 변에 홀 약 70개', C.mute], ['stripe 폭에 11개', C.text]].forEach((r, i) => {
        p.text(r[0], 140, 54 + i * 26, { size: 11, w: i === 1 ? 700 : 500, color: r[1], alpha: ent(L, 0.3 + 0.4 * i, 0.4) });
      });
    },

    // tiles 3: eleven tiles centred, 86 columns left at each edge (not to scale)
    tileFit(p, L) {
      const x0 = 14, x1 = 286, mw = 34;
      p.rect(x0, 50, x1 - x0, 46, '#232833', C.line, 2);
      for (let i = 0; i < 11; i++) {
        const w = (x1 - x0 - 2 * mw) / 11;
        p.rect(x0 + mw + i * w + 1, 52, w - 2, 42, i === 5 ? 'rgba(255,197,107,0.25)' : 'rgba(255,255,255,0.06)', i === 5 ? C.gold : C.line, 1);
      }
      const k = ent(L, 0.5, 0.6);
      p.fade(k);
      [[x0, 1], [x1 - mw, -1]].forEach((m) => {
        p.rect(m[0], 50, mw, 46, 'rgba(140,155,180,0.28)', null, 0);
        p.rect(m[1] > 0 ? m[0] : m[0] + mw - 13, 50, 13, 46, 'rgba(108,200,255,0.35)', null, 0);
      });
      p.text('86열', x0 + mw / 2, 112, { align: 'center', size: 10.5, w: 700, color: C.slate });
      p.text('86열', x1 - mw / 2, 112, { align: 'center', size: 10.5, w: 700, color: C.slate });
      p.text('이웃과 공유하는 32열', 150, 128, { align: 'center', size: 10.5, color: C.sky });
      p.fade(1);
      p.text('11 × 476 px', 150, 42, { align: 'center', size: 10.5, w: 700, color: C.gold });
      p.text('5,408 − 11 × 476 = 172 = 2 × 86', 150, 154, { align: 'center', size: 11, w: 700, alpha: ent(L, 1.2, 0.5) });
      p.text('축척 아님', 286, 22, { align: 'right', size: 10.5, color: C.faint });
    },

    // tiles 4: a synthetic stack with a half-pitch jump at every page boundary
    jumpTest(p, L) {
      p.text('합성: 경계마다 반 pitch 건너뜀', 150, 16, { align: 'center', size: 10.5, color: C.mute });
      p.rect(20, 28, 92, 60, '#232833', C.line, 0);
      p.rect(20, 88, 92, 60, '#232833', C.line, 0);
      for (let y = 34; y < 88; y += 10) for (let x = 26; x < 112; x += 10) p.dot(x, y, 2, cuGrey(0.8));
      for (let y = 94; y < 148; y += 10) for (let x = 31; x < 112; x += 10) p.dot(x, y, 2, cuGrey(0.8));
      p.line([[16, 88], [116, 88]], C.teal, 1.6);
      p.rect(28, 34, 34, 34, null, C.mint, 0);
      p.rect(70, 72, 34, 34, null, C.red, 0);
      const k = ent(L, 0.6, 0.8);
      cuBar(p, 52, '페이지 안', 1.0, C.mint, '100%', k, 184);
      cuBar(p, 96, '경계를 넘음', 0.19, C.red, '19%', k, 184);
      p.text('통과한 타일의 비율', 232, 140, { align: 'center', size: 10.5, color: C.mute });
    },

    // screen 4, 5: four quadrant correlations; the lowest is the tile's score
    quads(p, L) {
      const isS = (L.beat || 0) >= 1;
      const v = isS ? AX_QUAD.S : AX_QUAD.T;
      const lo = Math.min.apply(null, v);
      const ok = lo >= AX.minCorr;
      p.text(isS ? '타일 S' : '타일 T', 80, 18, { align: 'center', w: 700, color: isS ? C.text : C.gold });
      v.forEach((c, i) => {
        const x = 30 + (i % 2) * 50;
        const y = 28 + Math.floor(i / 2) * 50;
        const blank = c < 0.5;
        p.rect(x, y, 50, 50, blank ? '#1A1D24' : '#262B36', C.line, 0);
        if (!blank) for (let yy = y + 6; yy < y + 50; yy += 9) for (let xx = x + 6; xx < x + 50; xx += 9) p.dot(xx, yy, 1.6, cuGrey(0.7), 0.5);
        const k = ent(L, 0.2 + 0.2 * i, 0.4);
        p.text(c.toFixed(2), x + 25, y + 30, { align: 'center', size: 12, w: 700, color: c === lo ? (ok ? C.mint : C.red) : C.white, alpha: k, bg: true });
      });
      const k = ent(L, 1.2, 0.5);
      p.text('가장 낮은 값', 210, 52, { align: 'center', size: 10.5, color: C.mute, alpha: k });
      p.text(lo.toFixed(2), 210, 80, { align: 'center', size: 18, w: 700, color: ok ? C.mint : C.red, alpha: k });
      p.text(ok ? '0.80 이상: 통과' : '0.80 미만: 탈락', 210, 106, { align: 'center', size: 11, w: 700, color: ok ? C.mint : C.red, alpha: k });
      p.text('예시 값', 210, 150, { align: 'center', size: 10.5, color: C.faint });
    },

    // raw 2: bigger holes, more bright pixels, a higher mean (example values)
    rawMix(p, L) {
      [[3.81, '작은 홀'], [4.4, '큰 홀']].forEach((h, i) => {
        const x = 34 + i * 140;
        const fr = Math.PI * h[0] * h[0] / 4 / (AX.pitchPx * AX.pitchPx);
        const mean = AX.dark + AX.span * fr;
        p.text(h[1], x + 40, 18, { align: 'center', w: 700 });
        cuHoles(p, x, 26, 80, 13.5, h[0] * 2, C.violet, 0.9);
        const k = ent(L, 0.4 + 0.5 * i, 0.5);
        p.text('홀 픽셀 ' + Math.round(fr * 100) + '%', x + 40, 124, { align: 'center', size: 10.5, color: C.mute, alpha: k });
        p.rect(x, 132, 80, 14, cuGrey((mean - 20) / 120), C.line, 2);
        p.text('평균 ' + Math.round(mean) + ' DN', x + 40, 162, { align: 'center', size: 11, w: 700, alpha: k });
      });
      p.text('예시', 150, 90, { align: 'center', size: 10.5, color: C.faint });
    },

    // raw 3: a bigger hole and a brighter lamp move the mean the same way
    twoCauses(p, L) {
      const lamp = L.S.lamp == null ? 1 : L.S.lamp;
      p.rect(14, 34, 100, 34, C.body, C.violet, 6);
      p.text('홀이 커짐', 64, 56, { align: 'center', size: 11, w: 700, color: C.violet });
      p.rect(14, 98, 100, 34, C.body, C.teal, 6);
      p.text('조명, gain', 64, 120, { align: 'center', size: 11, w: 700, color: C.teal });
      p.arrow(116, 51, 168, 78, C.violet, 1.4, 6);
      p.arrow(116, 115, 168, 92, C.teal, 1.4, 6);
      p.rect(172, 66, 112, 36, C.body, C.line, 6);
      p.rect(174, 68, 108 * clamp01(lamp), 32, cuGrey(0.25 + 0.4 * lamp), null, 5);
      p.text('평균 DN', 228, 89, { align: 'center', size: 11.5, w: 700, color: C.white, bg: true });
      p.text('raw만으로는 둘을 가를 수 없음', 150, 160, { align: 'center', size: 10.5, color: C.mute, alpha: ent(L, 1.0, 0.5) });
    },

    // flux 2, 3: the light round opening A above the background; a wider blur keeps the same sum
    fluxProfile(p, L) {
      const bx = 20, by = 26, bw = 260, bh = 112;
      const pc = AX.pitchPx;
      const prof = (sig) => (x) => axLight(AX.seedA[0] + x, AX.seedA[1], sig);
      let bg = 0;
      for (let a = 0; a < 16; a++) bg += axLight(AX.seedA[0] + 0.56 * pc * Math.cos(a * Math.PI / 8), AX.seedA[1] + 0.56 * pc * Math.sin(a * Math.PI / 8), AX.blurPx);
      bg /= 16;
      cuFrame(p, bx, by, bw, bh, '홀 A에서의 거리', '밝기');
      const xs = (x) => bx + bw * (x + pc) / (2 * pc);
      const ys = (v) => by + bh - bh * v * 0.9;
      const pts = [[xs(-pc / 2), ys(bg)]];
      for (let i = 0; i <= 40; i++) { const x = -pc / 2 + pc * i / 40; pts.push([xs(x), ys(Math.max(bg, prof(AX.blurPx)(x)))]); }
      pts.push([xs(pc / 2), ys(bg)]);
      p.poly(pts, 'rgba(169,155,255,0.35)', null, ent(L, 0.4, 0.6));
      cuCurve(p, prof(AX.blurPx), -pc, pc, 0, 1 / 0.9, bx, by, bw, bh, C.white, 1.6);
      if ((L.beat || 0) >= 1) cuCurve(p, prof(L.S.fSig || AX.blurPx), -pc, pc, 0, 1 / 0.9, bx, by, bw, bh, C.orange, 1.6);
      p.line([[bx, ys(bg)], [bx + bw, ys(bg)]], C.slate, 1.2, [4, 3], ent(L, 0.2, 0.4));
      p.text('배경', bx + bw - 4, ys(bg) - 4, { align: 'right', size: 10.5, color: C.slate });
      [-1, 1].forEach((s) => p.line([[xs(s * pc / 2), by], [xs(s * pc / 2), by + bh]], C.violet, 1, [3, 3]));
      p.text('pitch/2', xs(pc / 2) + 3, by + 12, { size: 10.5, color: C.violet });
      if ((L.beat || 0) >= 1) p.text('블러가 커져도 합은 거의 같음', 150, 164, { align: 'center', size: 10.5, w: 700, color: C.orange });
    },

    // flux 4: turning flux into an area needs levels a stripe run does not have
    fluxArea(p, L) {
      p.text('면적 = flux ÷ (밝은 기준 − 어두운 기준)', 150, 34, { align: 'center', size: 13, w: 700 });
      const k1 = ent(L, 0.5, 0.5);
      const k2 = ent(L, 1.1, 0.5);
      p.fade(k1);
      p.rect(20, 54, 120, 50, C.body, C.mint, 6);
      p.text('flux', 80, 74, { align: 'center', size: 11, w: 700, color: C.mint });
      p.text('타일에서 잼', 80, 92, { align: 'center', size: 10.5, color: C.mute });
      p.fade(k2);
      p.rect(160, 54, 120, 50, C.body, C.red, 6);
      p.text('밝은·어두운 기준', 220, 74, { align: 'center', size: 11, w: 700, color: C.red });
      p.text('따로 잰 값 없음', 220, 92, { align: 'center', size: 10.5, color: C.mute });
      p.fade(1);
      p.text('그래서 값은 DN·px²로 남음', 150, 140, { align: 'center', size: 11.5, w: 700, color: C.violet, alpha: ent(L, 1.7, 0.5) });
    },

    // contour 3: brightness along one ray; the first downward crossing is the boundary
    rayProfile(p, L) {
      const bx = 20, by = 24, bw = 260, bh = 110;
      const pc = AX.pitchPx;
      const sig = L.S.cSig || AX.blurPx;
      const fn = (r) => axLight(AX.seedA[0] + r, AX.seedA[1], sig);
      const top = fn(0);
      cuFrame(p, bx, by, bw, bh, '홀 A에서의 거리', '밝기');
      const xs = (r) => bx + bw * r / (1.3 * pc);
      const ys = (v) => by + bh - bh * v * 0.9;
      cuCurve(p, fn, 0, 1.3 * pc, 0, 1 / 0.9, bx, by, bw, bh, C.white, 1.6);
      const hv = top * AX.level;
      p.line([[bx, ys(hv)], [bx + bw, ys(hv)]], C.violet, 1.2, [4, 3]);
      p.text('한가운데', bx + 4, ys(hv) - 4, { size: 10.5, color: C.violet });
      p.line([[xs(AX.rayLen * pc), by], [xs(AX.rayLen * pc), by + bh]], C.teal, 1, [2, 3]);
      p.text('선의 끝', xs(AX.rayLen * pc) + 3, by + 12, { size: 10.5, color: C.teal });
      const r0 = axCross(0, sig, AX.level);
      p.dot(xs(r0), ys(hv), 4.5, C.mint, ent(L, 0.4, 0.4));
      let r1 = pc - r0;
      p.dot(xs(r1), ys(hv), 3.5, C.faint, ent(L, 1.0, 0.4));
      p.text('이웃 홀: 쓰지 않음', xs(r1) - 4, ys(hv) + 18, { align: 'right', size: 10.5, color: C.mute, alpha: ent(L, 1.0, 0.4) });
      p.text('경계', xs(r0) + 6, ys(hv) - 6, { size: 10.5, w: 700, color: C.mint, alpha: ent(L, 0.4, 0.4) });
    },

    // contour 4: the size from the polygon's area, by shape
    shapes(p, L) {
      const sh = [['원', '2√(A/π)'], ['정사각형', '√A'], ['타원', '긴 축']];
      sh.forEach((s, i) => {
        const cx = 52 + i * 98;
        const cy = 74;
        const k = ent(L, 0.2 + 0.4 * i, 0.5);
        const pts = [];
        for (let n = 0; n < 40; n++) {
          const a = n * Math.PI / 20;
          let r = 30;
          if (i === 1) r = 30 / Math.max(Math.abs(Math.cos(a)), Math.abs(Math.sin(a))) * 0.8;
          if (i === 2) r = 1 / Math.sqrt(Math.pow(Math.cos(a) / 38, 2) + Math.pow(Math.sin(a) / 22, 2));
          pts.push([cx + r * Math.cos(a), cy + r * Math.sin(a)]);
        }
        p.poly(pts, 'rgba(169,155,255,0.22)', C.violet, k);
        pts.forEach((q) => p.dot(q[0], q[1], 1.3, C.violet, k));
        if (i === 0) p.line([[cx - 30, cy], [cx + 30, cy]], C.gold, 1.6, null, k);
        if (i === 1) p.line([[cx - 24, cy + 28], [cx + 24, cy + 28]], C.gold, 1.6, null, k);
        if (i === 2) p.line([[cx - 38, cy], [cx + 38, cy]], C.gold, 1.6, null, k);
        p.text(s[0], cx, 132, { align: 'center', size: 11, w: 700, alpha: k });
        p.text(s[1], cx, 152, { align: 'center', size: 11, w: 700, color: C.gold, alpha: k });
      });
      p.text('점 40개의 다각형, A = 넓이', 150, 18, { align: 'center', size: 10.5, color: C.mute });
    },

    // contour 5 (pb 0), blur dive 4 (pb 1): page medians at two blur steps of the synthetic stack
    blurSteps(p, L) {
      const hi = (L.beat || 0) >= 1 ? 1 : 0;
      const rows = [['contour', -0.3, 0.2], ['model', 0.3, -2.8], ['differential', 0.3, -2.5]];
      const by = 30, bh = 104, y0 = -3.2, y1 = 1.0;
      const ys = (v) => by + bh * (y1 - v) / (y1 - y0);
      p.text('합성: 블러를 두 번 키웠을 때 중앙값의 변화', 150, 16, { align: 'center', size: 10.5, color: C.mute });
      p.line([[20, ys(0)], [286, ys(0)]], C.line, 1);
      p.text('0%', 18, ys(0) + 4, { align: 'right', size: 10.5, color: C.faint });
      rows.forEach((r, i) => {
        const on = i === (hi ? 1 : 0);
        const x = 44 + i * 86;
        const k = ent(L, 0.3 + 0.3 * i, 0.5);
        [1, 2].forEach((s) => {
          const v = r[s] * k;
          const xx = x + (s - 1) * 30;
          p.fade(on ? 1 : 0.45);
          p.rect(xx, Math.min(ys(0), ys(v)), 24, Math.abs(ys(v) - ys(0)) + 0.5, on ? C.violet : C.slate, null, 2);
          p.text((r[s] > 0 ? '+' : '') + r[s].toFixed(1) + '%', xx + 12, r[s] > 0 ? ys(v) - 4 : ys(v) + 13, { align: 'center', size: 10.5, w: 700, color: C.white, alpha: k });
          p.fade(1);
        });
        p.text(r[0], x + 27, 164, { align: 'center', size: 11, w: on ? 700 : 500, color: on ? C.violet : C.mute });
      });
    },

    // pooled 3: a pixel's share of the opening rises from dark + 28% to dark + 72%
    ramp(p, L) {
      const bx = 34, by = 22, bw = 240, bh = 104;
      cuFrame(p, bx, by, bw, bh, null, '점유율');
      const w = (v) => clamp01((v - 0.28) / 0.44);
      cuCurve(p, w, 0, 1, 0, 1, bx, by, bw, bh, C.violet, 2);
      [[0, 'dark'], [0.28, '+28%'], [0.72, '+72%'], [1, 'bright']].forEach((t) => {
        p.line([[bx + bw * t[0], by + bh], [bx + bw * t[0], by + bh + 4]], C.mute, 1);
        p.text(t[1], bx + bw * t[0], by + bh + 16, { align: 'center', size: 10.5, color: t[0] === 0 ? C.slate : C.mute });
      });
      p.text('1', bx - 6, by + 8, { align: 'right', size: 10.5, color: C.mute });
      p.text('0', bx - 6, by + bh, { align: 'right', size: 10.5, color: C.mute });
      const t = frac((L.st || 0) / 3);
      p.dot(bx + bw * t, by + bh - bh * w(t), 4.5, C.gold);
      p.text('몫을 모두 더하면 면적', 150, 164, { align: 'center', size: 10.5, w: 700, color: C.violet });
    },

    // pooled 4: across opening A, the window's border sits on the hole's own blurred edge
    densePitch(p, L) {
      const bx = 20, by = 22, bw = 260, bh = 104;
      const fn = (x) => axDisc(Math.abs(x), AX.holePx / 2, AX.blurPx);
      cuFrame(p, bx, by, bw, bh, '홀 A에서의 거리 (px)', '밝기');
      const xs = (x) => bx + bw * (x + 4.5) / 9;
      cuCurve(p, fn, -4.5, 4.5, 0, 1.1, bx, by, bw, bh, C.white, 1.6);
      const ys = (v) => by + bh - bh * v / 1.1;
      p.line([[bx, ys(0.28)], [bx + bw, ys(0.28)]], C.violet, 1, [3, 3]);
      p.text('+28%', bx + bw - 4, ys(0.28) - 4, { align: 'right', size: 10.5, color: C.violet });
      const v2 = fn(2);
      [-2, 2].forEach((s) => { p.line([[xs(s), by], [xs(s), by + bh]], C.red, 1.6); p.dot(xs(s), ys(v2), 4, C.red); });
      const k = ent(L, 0.8, 0.5);
      [-3, 3].forEach((s) => p.line([[xs(s), by], [xs(s), by + bh]], C.mint, 1.2, [3, 3], k));
      p.text('5 × 5 창 테두리: 밝기 ' + Math.round(v2 * 100) + '%', xs(2) + 4, by + 14, { size: 10.5, w: 700, color: C.red });
      p.text('7 × 7이면 여기', xs(-3) - 4, by + 30, { align: 'right', size: 10.5, color: C.mint, alpha: k });
      p.text('예시 계산', 150, 164, { align: 'center', size: 10.5, color: C.faint });
    },

    // fit 2: a sharp hole on a 5× grid, blurred, then integrated over native pixels
    libBlur(p, L) {
      const R = 7.2;
      const sig = AX.blurPx * 5;
      const cell = 3.4;
      const panel = (x, k, fn) => {
        p.fade(k);
        for (let j = 0; j < 20; j++) for (let i = 0; i < 20; i++) p.rect(x + i * cell, 40 + j * cell, cell, cell, cuGrey(fn(i, j)), null, 0);
        p.rect(x, 40, 20 * cell, 20 * cell, null, C.line, 0);
        p.fade(1);
      };
      const r = (i, j) => Math.hypot(i + 0.5 - 10, j + 0.5 - 10);
      panel(14, 1, (i, j) => (r(i, j) < R ? 0.95 : 0.05));
      panel(116, ent(L, 0.5, 0.5), (i, j) => 0.05 + 0.9 * axDisc(r(i, j), R, sig));
      panel(218, ent(L, 1.1, 0.5), (i, j) => {
        const I = Math.floor(i / 5) * 5 + 2;
        const J = Math.floor(j / 5) * 5 + 2;
        return 0.05 + 0.9 * axDisc(Math.hypot(I + 0.5 - 10, J + 0.5 - 10), R, sig);
      });
      p.text('5배 격자의 홀', 48, 30, { align: 'center', size: 10.5 });
      p.text('가우시안 블러', 150, 30, { align: 'center', size: 10.5, color: C.orange });
      p.text('픽셀 상자', 252, 30, { align: 'center', size: 10.5 });
      p.arrow(86, 74, 112, 74, C.mute, 1.2, 5);
      p.arrow(188, 74, 214, 74, C.mute, 1.2, 5);
      p.text('크기 9가지마다 하나: 템플릿', 150, 140, { align: 'center', size: 11, w: 700, color: C.violet, alpha: ent(L, 1.6, 0.5) });
      p.text('contour 크기의 0.48~1.72배', 150, 158, { align: 'center', size: 10.5, color: C.mute, alpha: ent(L, 1.6, 0.5) });
    },

    // fit 4: RMSE for each candidate blur on one page (example values); the lowest wins
    rmseBlur(p, L) {
      const names = ['0.45', '0.85', '1.25', '1.75', '0.7×1.15', '1.15×0.7'];
      const v = [0.091, 0.034, 0.052, 0.098, 0.047, 0.061];
      const cur = L.S.tBlur;
      const by = 26, bh = 104;
      p.text('RMSE (예시)', 18, 18, { size: 10.5, color: C.mute });
      names.forEach((n, i) => {
        const x = 22 + i * 46;
        const h = bh * v[i] / 0.1;
        const k = ent(L, 0.1 + 0.15 * i, 0.4);
        const best = i === 1;
        p.rect(x, by + bh - h * k, 32, h * k, best ? C.mint : 'rgba(255,162,76,0.55)', cur === i ? C.white : null, 2);
        p.text(n, x + 16, by + bh + 14, { align: 'center', size: 10.5, color: cur === i || cur === 9 ? C.orange : C.mute });
      });
      p.text('σ (px)', 286, by + bh + 30, { align: 'right', size: 10.5, color: C.mute });
      p.text('가장 작음', 22 + 46 + 16, by + bh - bh * v[1] / 0.1 - 6, { align: 'center', size: 10.5, w: 700, color: C.mint, alpha: ent(L, 1.2, 0.4) });
    },

    // fit 6: six damped updates against one linear update from the contour seed
    stepsCmp(p, L) {
      const bx = 34, by = 22, bw = 240, bh = 100;
      cuFrame(p, bx, by, bw, bh, '고친 횟수', '폭의 오차 (예시)');
      const m = [1, 0.42, 0.18, 0.08, 0.035, 0.016, 0.008];
      const xs = (i) => bx + bw * i / 6;
      const ys = (v) => by + bh - bh * v;
      const km = ent(L, 0.2, 1.0);
      const n = Math.max(1, Math.round(km * 6));
      p.line(m.slice(0, n + 1).map((v, i) => [xs(i), ys(v)]), C.violet, 2);
      m.slice(0, n + 1).forEach((v, i) => p.dot(xs(i), ys(v), 3, C.violet));
      const kd = ent(L, 1.0, 0.4);
      p.line([[xs(0), ys(1)], [xs(1), ys(0.22)]], C.pink, 2, null, kd);
      p.dot(xs(1), ys(0.22), 4, C.pink, kd);
      p.text('model: 6번', xs(6) - 2, ys(0.008) - 8, { align: 'right', size: 11, w: 700, color: C.violet });
      p.text('differential: 1번', xs(1) + 8, ys(0.22) - 4, { size: 11, w: 700, color: C.pink, alpha: kd });
      for (let i = 0; i <= 6; i++) p.text(String(i), xs(i), by + bh + 13, { align: 'center', size: 10.5, color: C.faint });
    },

    // harmonic 2: a round hole's form factor changes sign; orders beyond the zero are negative
    jinc(p, L) {
      const bx = 30, by = 22, bw = 250, bh = 106;
      const y0 = -0.25, y1 = 1.05;
      const fn = (f) => axJinc(Math.PI * AX.holePx * f);
      cuFrame(p, bx, by, bw, bh, 'cycles/px', 'form factor');
      const ys = (v) => by + bh - bh * (v - y0) / (y1 - y0);
      p.line([[bx, ys(0)], [bx + bw, ys(0)]], C.line, 1);
      const f0 = 3.8317 / (Math.PI * AX.holePx);
      p.rect(bx + bw * f0 / 0.445, ys(0), bw * (1 - f0 / 0.445), ys(y0) - ys(0), 'rgba(255,107,107,0.12)', null, 0);
      cuCurve(p, fn, 0, 0.445, y0, y1, bx, by, bw, bh, C.violet, 2);
      const seen = {};
      AX_ORDERS.forEach((o, i) => {
        const f = Math.hypot(o[2], o[3]);
        const key = f.toFixed(3);
        if (seen[key]) return;
        seen[key] = 1;
        const v = fn(f);
        p.dot(bx + bw * f / 0.445, ys(v), 3.2, v < 0 ? C.red : C.gold, ent(L, 0.3 + 0.08 * i, 0.3));
      });
      p.text('0', bx - 4, ys(0) + 4, { align: 'right', size: 10.5, color: C.faint });
      p.text('음수', bx + bw - 4, ys(y0) - 6, { align: 'right', size: 10.5, w: 700, color: C.red });
      p.text('점: 격자 차수', bx + bw - 4, by + 14, { align: 'right', size: 10.5, color: C.gold });
    },

    // harmonic 3: amplitude = form factor × blur MTF (× pixel); a bigger hole pulls the zero inward
    envelope(p, L) {
      const bx = 30, by = 22, bw = 250, bh = 106;
      const y0 = -0.25, y1 = 1.05;
      cuFrame(p, bx, by, bw, bh, 'cycles/px', null);
      const ys = (v) => by + bh - bh * (v - y0) / (y1 - y0);
      p.line([[bx, ys(0)], [bx + bw, ys(0)]], C.line, 1);
      const ff = (d) => (f) => axJinc(Math.PI * d * f);
      const mtf = (f) => Math.exp(-2 * Math.PI * Math.PI * AX.blurPx * AX.blurPx * f * f);
      cuCurve(p, ff(AX.holePx), 0, 0.445, y0, y1, bx, by, bw, bh, C.violet, 1.4, [4, 3]);
      cuCurve(p, mtf, 0, 0.445, y0, y1, bx, by, bw, bh, C.orange, 1.4, [4, 3]);
      cuCurve(p, (f) => ff(AX.holePx)(f) * mtf(f) * axSinc(f), 0, 0.445, y0, y1, bx, by, bw, bh, C.white, 2);
      const k = ent(L, 1.0, 0.6);
      cuCurve(p, ff(AX.holePx * 1.25), 0, 0.445, y0, y1, bx, by, bw, bh, C.gold, 1.4, [2, 3], k);
      p.text('form factor', bx + 6, by + 12, { size: 10.5, color: C.violet });
      p.text('MTF', bx + 6, by + 26, { size: 10.5, color: C.orange });
      p.text('곱', bx + 6, by + 40, { size: 10.5, w: 700, color: C.white });
      p.text('홀 1.25배: 0이 안쪽으로', bx + bw - 4, by + 12, { align: 'right', size: 10.5, color: C.gold, alpha: k });
    },

    // bins 3: one bin row's tiles; tile X lies beyond 1.5 σ and is left out
    sigmaBound(p, L) {
      const k = L.S.bMethod || 0;
      const v = [];
      for (let c = 0; c < 11; c++) v.push(axTileVal(c, AX_X[1], k));
      const mean = v.reduce((a, b) => a + b, 0) / v.length;
      const sd = Math.sqrt(v.reduce((a, b) => a + (b - mean) * (b - mean), 0) / (v.length - 1));
      const lo = Math.min.apply(null, v) - 0.05;
      const hi = Math.max.apply(null, v) + 0.05;
      const xs = (x) => 24 + 252 * (x - lo) / (hi - lo);
      const kb = ent(L, 0.5, 0.6);
      p.rect(xs(mean - 1.5 * sd), 40, xs(mean + 1.5 * sd) - xs(mean - 1.5 * sd), 56, 'rgba(127,224,176,0.14)', null, 0);
      p.line([[xs(mean), 34], [xs(mean), 102]], C.white, 1.2, null, kb);
      p.text('평균', xs(mean), 30, { align: 'center', size: 10.5, alpha: kb });
      p.text('±1.5 σ', xs(mean + 1.5 * sd) - 4, 112, { align: 'right', size: 10.5, color: C.mint, alpha: kb });
      p.line([[20, 68], [280, 68]], C.line, 1);
      v.forEach((x, c) => {
        const out = Math.abs(x - mean) > AX.rejectSigma * sd;
        p.dot(xs(x), 68, 5, out ? C.red : C.violet, out ? 1 : 0.85);
        if (out) p.text('타일 X', xs(x), 90, { align: 'center', size: 10.5, w: 700, color: C.red });
      });
      p.text('n개 중 하나가 갈 수 있는 끝: (n − 1)/√n σ', 150, 140, { align: 'center', size: 10.5, color: C.mute, alpha: ent(L, 1.4, 0.5) });
      p.text('타일 4개면 1.5 σ', 150, 158, { align: 'center', size: 10.5, color: C.mute, alpha: ent(L, 1.4, 0.5) });
    },

    // recap 1: what each method measures, its unit and how it treats the blur
    table7(p, L) {
      const rows = [
        ['raw', '타일의 평균 밝기', 'DN', '안 씀'],
        ['flux', '배경을 뺀 빛의 합', 'DN·px²', '안 씀'],
        ['contour', '반쯤 밝은 경계', 'px', '안 씀'],
        ['pooled', '점유율로 센 면적', 'px', '안 씀'],
        ['model', '템플릿, 6번 고침', 'px', '페이지마다'],
        ['differential', '템플릿, 1번 고침', 'px', '페이지마다'],
        ['harmonic', '격자 차수', 'px', '타일마다']
      ];
      const cx = [6, 84, 196, 240];
      ['방법', '무엇을', '단위', '블러'].forEach((h, i) => p.text(h, cx[i], 14, { size: 10.5, w: 700, color: C.mute }));
      rows.forEach((r, i) => {
        const y = 34 + i * 19.5;
        const k = ent(L, 0.1 + 0.12 * i, 0.4);
        r.forEach((c, j) => p.text(c, cx[j], y, { size: 10.5, w: j === 0 ? 700 : 500, color: j === 0 ? C.violet : (j === 3 && c !== '안 씀' ? C.orange : C.text), alpha: k }));
      });
    },

    // recap 2: GPU time per merged page, synthetic 2026-11
    times(p, L) {
      const rows = [['contour, model, diff.', 0.18], ['pooled', 0.06], ['harmonic', 0.03], ['flux', 0.02], ['선별', 0.015]];
      p.text('합친 페이지 한 장의 GPU 시간 (합성, RTX 4060 Ti)', 150, 14, { align: 'center', size: 10.5, color: C.mute });
      rows.forEach((r, i) => cuBar(p, 24 + i * 24, r[0], r[1] / 0.2, i === 4 ? C.sky : C.violet, r[1] + ' s', ent(L, 0.2 + 0.2 * i, 0.5), 132));
      p.text('모두 합쳐 0.33 s', 150, 162, { align: 'center', size: 12, w: 700, alpha: ent(L, 1.4, 0.5) });
    },

    // lattice 1: a row of the reference page; pixels above 47% of the local contrast make islands
    island(p, L) {
      const bx = 20, by = 22, bw = 260, bh = 100;
      cuFrame(p, bx, by, bw, bh, null, '밝기');
      const bgf = (x) => 0.16 + 0.12 * x;
      const fn = (x) => bgf(x) + 0.7 * Math.max(0, ...[0.12, 0.37, 0.62, 0.87].map((c) => axDisc(Math.abs(x - c) * 60, 4.5, 1.6)));
      const xs = (x) => bx + bw * x;
      const ys = (v) => by + bh - bh * v;
      cuCurve(p, fn, 0, 1, 0, 1, bx, by, bw, bh, C.white, 1.6);
      cuCurve(p, bgf, 0, 1, 0, 1, bx, by, bw, bh, C.slate, 1.2, [4, 3]);
      const thr = (x) => bgf(x) + 0.47 * 0.7;
      cuCurve(p, thr, 0, 1, 0, 1, bx, by, bw, bh, C.violet, 1.2, [3, 3], ent(L, 0.4, 0.5));
      const k = ent(L, 1.0, 0.6);
      p.fade(k);
      for (let i = 0; i < 200; i++) {
        const x = i / 200;
        if (fn(x) > thr(x)) p.rect(xs(x), by + bh + 6, bw / 200 + 0.6, 8, C.gold, null, 0);
      }
      p.fade(1);
      p.text('섬', bx + bw + 2, by + bh + 14, { align: 'right', size: 10.5, w: 700, color: C.gold, alpha: k });
      p.text('배경', bx + bw - 4, ys(bgf(1)) + 14, { align: 'right', size: 10.5, color: C.slate });
      p.text('대비의 47%', bx + 4, ys(thr(0)) - 4, { size: 10.5, color: C.violet });
      p.text('64 px 칸마다 배경과 대비를 다시 정함', 150, 160, { align: 'center', size: 10.5, color: C.mute });
    },

    // lattice 4: the shape from the islands' moments
    shapeMoments(p, L) {
      [['타원', '축 비 > 1.18'], ['정사각형', '4차 모멘트 > 0.205'], ['원', '둘 다 아님']].forEach((s, i) => {
        const x = 52 + i * 98;
        const k = ent(L, 0.2 + 0.4 * i, 0.5);
        p.fade(k);
        if (i === 0) p.ellipse(x, 58, 26, 15, 'rgba(169,155,255,0.6)');
        if (i === 1) p.rect(x - 19, 39, 38, 38, 'rgba(169,155,255,0.6)', null, 3);
        if (i === 2) p.dot(x, 58, 20, 'rgba(169,155,255,0.6)');
        p.fade(1);
        p.text(s[0], x, 100, { align: 'center', size: 11, w: 700, alpha: k });
        p.text(s[1], x, 118, { align: 'center', size: 10.5, color: C.mute, alpha: k });
      });
      p.text('못 정하면: model, differential, harmonic 크기 없음', 150, 156, { align: 'center', size: 10.5, w: 700, color: C.red, alpha: ent(L, 1.6, 0.5) });
    },

    // shift dive 1: the cross-correlation over shifts; peaks repeat every pitch, the largest is the shift
    xcorr(p, L) {
      const cx = 86, cy = 90, sc = 5.2, n = 11;
      const sx = 2.1, sy = -1.4;
      const pc = AX.pitchPx;
      p.rect(cx - n * sc - 4, cy - n * sc - 4, 2 * n * sc + 8, 2 * n * sc + 8, '#10131A', C.grid, 4);
      for (let j = -n; j <= n; j++) for (let i = -n; i <= n; i++) {
        const v = Math.pow(Math.max(0, Math.cos(Math.PI * (i - sx) / pc) * Math.cos(Math.PI * (j - sy) / pc)), 8) * Math.exp(-((i - sx) * (i - sx) + (j - sy) * (j - sy)) / 300);
        if (v > 0.05) p.dot(cx + i * sc, cy + j * sc, 0.6 + 2.2 * v, C.violet, 0.3 + 0.7 * v);
      }
      p.line([[cx - 4, cy], [cx + 4, cy]], C.mute, 1);
      p.line([[cx, cy - 4], [cx, cy + 4]], C.mute, 1);
      const k = ent(L, 0.6, 0.5);
      p.ring(cx + sx * sc, cy + sy * sc, 7, C.gold, 1.8, k);
      p.text('이동량 (예)', 172, 60, { size: 11, w: 700, color: C.gold, alpha: k });
      p.text('(+2.1, −1.4) px', 172, 78, { size: 10.5, color: C.gold, alpha: k });
      p.text('가운데 = 이동 0', 172, 112, { size: 10.5, color: C.mute });
      p.text('peak는 pitch마다 되풀이', 172, 130, { size: 10.5, color: C.violet });
    },

    // shift dive 3: a parabola through the peak and its two neighbours gives the sub-pixel shift
    parabola(p, L) {
      const ym = 0.82, y0 = 1.0, yp = 0.91;
      const d = (ym - yp) / (2 * (ym - 2 * y0 + yp));
      const a = (ym + yp - 2 * y0) / 2;
      const b = (yp - ym) / 2;
      const fn = (x) => a * x * x + b * x + y0;
      const bx = 40, by = 24, bw = 220, bh = 104;
      cuFrame(p, bx, by, bw, bh, '이동 (px)', '상관');
      const xs = (x) => bx + bw * (x + 1.5) / 3;
      const ys = (v) => by + bh - bh * (v - 0.6) / 0.5;
      cuCurve(p, fn, -1.5, 1.5, 0.6, 1.1, bx, by, bw, bh, C.violet, 1.6, null, ent(L, 0.5, 0.6));
      [[-1, ym], [0, y0], [1, yp]].forEach((q) => { p.line([[xs(q[0]), ys(0.6)], [xs(q[0]), ys(q[1])]], C.line, 6); p.dot(xs(q[0]), ys(q[1]), 4, C.white); });
      const k = ent(L, 1.1, 0.5);
      p.line([[xs(d), by], [xs(d), by + bh]], C.gold, 1.4, [3, 3], k);
      p.text('+' + d.toFixed(2) + ' px', xs(d) + 4, by + 14, { size: 11, w: 700, color: C.gold, alpha: k });
      ['−1', '0', '+1'].forEach((t, i) => p.text(t, xs(i - 1), by + bh + 13, { align: 'center', size: 10.5, color: C.faint }));
      p.text('±0.5 px 안으로 자름', 150, 164, { align: 'center', size: 10.5, color: C.mute });
    },

    // dense dive 1: the window grows with the pitch; red border pixels catch the hole's light
    winSize(p, L) {
      [[6.77, 2, 20], [8, 3, 160]].forEach((w, wi) => {
        const n = 2 * w[1] + 1;
        const cell = 84 / 7;
        const x0 = w[2] + (84 - n * cell) / 2 + 20;
        const y0 = 36 + (84 - n * cell) / 2;
        for (let j = 0; j < n; j++) for (let i = 0; i < n; i++) {
          const r = Math.hypot(i - w[1], j - w[1]);
          const v = axDisc(r, AX.holePx / 2, AX.blurPx);
          const border = i === 0 || j === 0 || i === n - 1 || j === n - 1;
          p.rect(x0 + i * cell, y0 + j * cell, cell - 1, cell - 1, cuGrey(0.08 + 0.85 * v), border ? (v > 0.28 ? C.red : C.mint) : null, 1);
        }
        p.text('pitch ' + w[0] + ' px', w[2] + 62, 22, { align: 'center', size: 11, w: 700, alpha: wi ? ent(L, 0.8, 0.5) : 1 });
        p.text(n + ' × ' + n + ' px', w[2] + 62, 142, { align: 'center', size: 11, w: 700, color: wi ? C.mint : C.red });
      });
      p.text('반폭 = max(2, ⌊(pitch − 1)/2⌋)', 150, 164, { align: 'center', size: 10.5, color: C.mute });
    },

    // blur dive 2: four more fits ±0.16 px round the best, and a parabola's vertex
    blurVertex(p, L) {
      const fn = (s) => 0.034 + 0.4 * (s - 0.88) * (s - 0.88);
      const bx = 34, by = 24, bw = 240, bh = 100;
      cuFrame(p, bx, by, bw, bh, 'σ (px)', 'RMSE (예시)');
      const xs = (s) => bx + bw * (s - 0.55) / 0.7;
      const ys = (v) => by + bh - bh * (v - 0.03) / 0.03;
      cuCurve(p, fn, 0.55, 1.25, 0.03, 0.06, bx, by, bw, bh, C.orange, 1.4, [4, 3], ent(L, 0.8, 0.6));
      [0.69, 0.85, 1.01].forEach((s, i) => p.dot(xs(s), ys(fn(s)), 4.2, i === 1 ? C.mint : C.orange, ent(L, 0.2 + 0.2 * i, 0.3)));
      const k = ent(L, 1.4, 0.5);
      p.line([[xs(0.88), by], [xs(0.88), by + bh]], C.gold, 1.4, [3, 3], k);
      p.text('꼭짓점 0.88', xs(0.88) + 4, by + 14, { size: 11, w: 700, color: C.gold, alpha: k });
      p.text('−0.16', xs(0.69), by + bh + 13, { align: 'center', size: 10.5, color: C.faint });
      p.text('+0.16', xs(1.01), by + bh + 13, { align: 'center', size: 10.5, color: C.faint });
      p.text('가로와 세로에 각각 두 번', 150, 164, { align: 'center', size: 10.5, color: C.mute });
    },

    // orders dive 2: the orders above the noise; at least five, one reaching 1.8/pitch
    orderReach(p, L) {
      const cx = 84, cy = 88, sc = 70 / 0.445;
      p.rect(cx - 72, cy - 72, 144, 144, '#10131A', C.grid, 4);
      const rr = 1.8 / AX.pitchPx;
      p.ring(cx, cy, rr * sc, C.mint, 1.4, ent(L, 0.4, 0.5), [4, 3]);
      let good = 0;
      let reach = false;
      AX_ORDERS.forEach((o) => {
        const a = Math.abs(axOrder(o[2], o[3]));
        const ok = a > 0.05;
        const fund = (Math.abs(o[0]) + Math.abs(o[1])) === 1;
        if (ok) { good++; if (Math.hypot(o[2], o[3]) >= rr) reach = true; }
        p.dot(cx + o[2] * sc, cy + o[3] * sc, 2 + 4 * a, fund ? C.gold : (ok ? C.mint : C.faint), ok ? 1 : 0.5);
      });
      const k = ent(L, 0.9, 0.5);
      p.text('좋은 차수 ' + good + '개 (예시)', 172, 64, { size: 11, w: 700, color: C.mint, alpha: k });
      p.text('1.8/pitch = ' + rr.toFixed(2), 172, 84, { size: 10.5, color: C.mint, alpha: k });
      p.text(reach ? '고리 밖까지 닿음' : '고리 밖에 없음', 172, 104, { size: 10.5, w: 700, color: reach ? C.mint : C.red, alpha: k });
      p.text('금색: 기본 차수', 172, 132, { size: 10.5, color: C.gold });
    },

    // runs dive 4: one scan's supervisor; segments end complete, failed or stalled, and get one retry
    supervisor(p, L) {
      const seg = [['완료', C.mint], ['완료', C.mint], ['실패', C.red], ['완료', C.mint], ['멈춤', C.orange], ['완료', C.mint], ['완료', C.mint]];
      p.text('스캔 1 → GPU 0', 18, 22, { size: 11, w: 700, color: C.teal });
      seg.forEach((s, i) => {
        const x = 18 + i * 38;
        const k = ent(L, 0.2 + 0.25 * i, 0.3);
        p.fade(k);
        p.rect(x, 36, 34, 30, 'rgba(255,255,255,0.04)', s[1], 4);
        p.fade(1);
        p.text(String(i + 1), x + 17, 56, { align: 'center', size: 10.5, w: 700, alpha: k });
        p.text(s[0], x + 17, 82, { align: 'center', size: 10.5, color: s[1], alpha: k });
      });
      p.text('segment마다 새 프로세스', 150, 104, { align: 'center', size: 10.5, color: C.mute });
      const k = ent(L, 2.2, 0.5);
      p.text('멈춤: 30분 동안 진행 없음', 18, 132, { size: 10.5, color: C.orange, alpha: k });
      p.text('마지막에 3, 5를 한 번 더', 18, 152, { size: 10.5, w: 700, color: C.text, alpha: k });
    },

    // mapnext dive 3: the edge strips of two neighbouring stripes overlap; matching them gives Δy
    edgeStrips(p, L) {
      const dy = 18 * ent(L, 0.4, 0.8);
      p.rect(40, 30, 96, 120, '#232833', C.line, 2);
      p.rect(124, 30 + dy, 96, 120, '#262B36', C.line, 2);
      p.rect(124, 30, 12, 120, 'rgba(79,209,197,0.35)', null, 0);
      p.rect(124, 30 + dy, 12, 120, 'rgba(79,209,197,0.25)', C.teal, 0);
      p.dot(130, 70, 3.5, C.gold);
      p.dot(130, 70 + dy, 3.5, C.gold, 0.8);
      p.text('stripe N', 88, 164, { align: 'center', size: 10.5 });
      p.text('N + 1', 172, 164, { align: 'center', size: 10.5 });
      p.arrow(228, 70, 228, 70 + Math.max(dy, 4), C.gold, 1.4, 5);
      p.text('Δy', 236, 84, { size: 11, w: 700, color: C.gold });
      p.text('양끝 32열', 236, 40, { size: 10.5, w: 700, color: C.teal });
      p.text('188 MB', 236, 120, { size: 10.5, color: C.mute });
      p.text('(읽은 양의 1.1%)', 236, 136, { size: 10.5, color: C.mute });
    }
  };
