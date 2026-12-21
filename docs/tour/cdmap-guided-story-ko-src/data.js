  // =====================================================================
  // data.js: numbers and pure helpers shared by the text, the close-ups and the scene. No THREE here.
  // The settings are the program's (research.md section 2); the tile's pixels are a synthetic example
  // computed from blurred discs, the repository's own test setting, not a measurement.
  // =====================================================================
  const AX = {
    // the scan
    pagePx: [1376, 2048],          // board page: columns × rows
    mergedPx: 5408,                 // 4 × 1,376 − 3 × 32
    overlapPx: 32,
    seams: [1360, 2704, 4048],
    tilePx: 476,                    // 10 µm at 21 nm, nearest even number
    tilesAcross: 11,
    marginPx: 86,
    // the synthetic tile T (research.md: 80 nm openings at 21 nm/px, pitch 6.77 px)
    pitchPx: 6.77,
    holePx: 3.81,
    blurPx: 0.9,
    dark: 30,
    span: 190,
    patchN: 34,                     // the patch drawn on the bench: 34 × 34 px of tile T
    seedA: [17.5, 17.5],            // opening A, at a pixel centre
    // settings read in the code
    minCorr: 0.8,
    rejectSigma: 1.5,
    rays: 40,
    rayLen: 0.64,
    level: 0.5,
    blurCand: [[0.45, 0.45], [0.85, 0.85], [1.25, 1.25], [1.75, 1.75], [0.7, 1.15], [1.15, 0.7]]
  };

  // the error function (Abramowitz and Stegun 7.1.26), enough for a drawing
  function axErf(x) {
    const s = x < 0 ? -1 : 1;
    const a = Math.abs(x);
    const t = 1 / (1 + 0.3275911 * a);
    const y = 1 - ((((1.061405429 * t - 1.453152027) * t + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t * Math.exp(-a * a);
    return s * y;
  }
  // how much of a blurred disc of radius R covers a point at distance r (0 … 1)
  function axDisc(r, R, sig) { return 0.5 * (1 - axErf((r - R) / (Math.SQRT2 * Math.max(0.05, sig)))); }

  // the sites of the patch: opening A and its neighbours on a square lattice
  const AX_SITES = [];
  for (let j = -3; j <= 3; j++) for (let i = -3; i <= 3; i++) AX_SITES.push([AX.seedA[0] + i * AX.pitchPx, AX.seedA[1] + j * AX.pitchPx, i === 0 && j === 0]);

  // brightness (0 … 1 of the span) at a point (x, y) in pixels, for a blur sig, a hole diameter d and a
  // pitch (default the patch's 6.77 px); opening A stays at seedA
  function axLight(x, y, sig, d, pitch) {
    const R = (d || AX.holePx) / 2;
    const p = pitch || AX.pitchPx;
    const i0 = Math.round((x - AX.seedA[0]) / p);
    const j0 = Math.round((y - AX.seedA[1]) / p);
    let v = 0;
    for (let j = j0 - 1; j <= j0 + 1; j++) for (let i = i0 - 1; i <= i0 + 1; i++) {
      if (Math.abs(i) > 3 || Math.abs(j) > 3) continue;
      v += axDisc(Math.hypot(x - AX.seedA[0] - i * p, y - AX.seedA[1] - j * p), R, sig);
    }
    return Math.min(1, v);
  }
  // DN of pixel (i, j) of the patch (its centre), with a gain on the span
  function axDN(i, j, sig, gain, d, pitch) { return AX.dark + AX.span * (gain == null ? 1 : gain) * axLight(i + 0.5, j + 0.5, sig, d, pitch); }

  // where brightness crosses a level along a ray from A (the first downward crossing), in pixels
  function axCross(ang, sig, level, d) {
    const lv = level == null ? 0.5 : level;
    const c = Math.cos(ang);
    const s = Math.sin(ang);
    const top = axLight(AX.seedA[0], AX.seedA[1], sig, d);
    const bot = 0;
    const target = bot + (top - bot) * lv;
    let prev = top;
    for (let r = 0.25; r <= AX.rayLen * AX.pitchPx; r += 0.05) {
      const v = axLight(AX.seedA[0] + c * r, AX.seedA[1] + s * r, sig, d);
      if (v < target) return r - 0.05 * (target - v) / Math.max(1e-6, prev - v);
      prev = v;
    }
    return AX.rayLen * AX.pitchPx;
  }

  // the amplitude of lattice order (fx, fy) in cycles/px: gain × form factor (2J1(z)/z) × Gaussian MTF × pixel
  function axJ1(x) {
    // series for small x, asymptotic beyond (enough for z < 12)
    if (Math.abs(x) < 8) {
      let sum = 0;
      let term = x / 2;
      for (let k = 0; k < 30; k++) {
        sum += term;
        term *= -(x * x / 4) / ((k + 1) * (k + 2));
      }
      return sum;
    }
    return Math.sqrt(2 / (Math.PI * x)) * Math.cos(x - 3 * Math.PI / 4);
  }
  function axJinc(z) { return Math.abs(z) < 1e-6 ? 1 : 2 * axJ1(z) / z; }
  function axSinc(x) { return Math.abs(x) < 1e-6 ? 1 : Math.sin(Math.PI * x) / (Math.PI * x); }
  function axOrder(fx, fy, d, sig) {
    const f = Math.hypot(fx, fy);
    const ff = axJinc(Math.PI * (d || AX.holePx) * f);
    const mtf = Math.exp(-2 * Math.PI * Math.PI * (sig == null ? AX.blurPx : sig) * (sig == null ? AX.blurPx : sig) * f * f);
    return ff * mtf * axSinc(fx) * axSinc(fy);
  }
  // the orders of the square lattice that stay below 0.445 cycles/px on both axes
  const AX_ORDERS = [];
  for (let j = -3; j <= 3; j++) for (let i = -3; i <= 3; i++) {
    if (!i && !j) continue;
    const fx = i / AX.pitchPx;
    const fy = j / AX.pitchPx;
    if (Math.abs(fx) < 0.445 && Math.abs(fy) < 0.445) AX_ORDERS.push([i, j, fx, fy]);
  }

  // the long image: four merged pages (5,408 × 8,192 px) and what lies where (an invented layout)
  const AX_LONG = { w: 5408, h: 8192, rows: 17 };
  const AX_AREAS = [
    ['lines', 3900, 0, 5408, 1700],
    ['pads', 0, 5800, 1500, 8192],
    ['blank', 2000, 7000, 3300, 8192],
    ['blank', 1300, 4000, 1752, 4522]
  ];
  // the tile at column c, row r of the grid: its pixel box
  function axTileBox(c, r) { const x = AX.marginPx + c * AX.tilePx; const y = r * AX.tilePx; return [x, y, x + AX.tilePx, y + AX.tilePx]; }
  // what a tile holds: 'holes' when no other area touches it, else the kind that covers most of it
  function axTileKind(c, r) {
    const b = axTileBox(c, r);
    let best = 'holes';
    let most = 0;
    AX_AREAS.forEach((a) => {
      const w = Math.max(0, Math.min(b[2], a[3]) - Math.max(b[0], a[1]));
      const h = Math.max(0, Math.min(b[3], a[4]) - Math.max(b[1], a[2]));
      if (w * h > most) { most = w * h; best = a[0]; }
    });
    return best;
  }
  // the followed tiles: T (accepted), R (lines), S (one blank quadrant), X (the outlier in its bin)
  const AX_T = [5, 5];
  const AX_R = [8, 1];
  const AX_S = [3, 8];
  const AX_X = [7, 13];

  // illustrative tile values for the bin plate (a slow trend, small scatter, one outlier); method k
  function axTileVal(c, r, k) {
    const base = 0.55 + 0.12 * Math.sin(0.35 * r + 0.6 * k) + 0.06 * Math.cos(0.5 * c + k);
    const noise = 0.05 * (Math.sin(c * 12.9898 + r * 78.233 + k * 3.1) * 43758.5453 % 1);
    const out = c === AX_X[0] && r === AX_X[1] ? 0.42 : 0;
    return Math.max(0.08, base + noise + out);
  }
  const AX_METHODS = ['raw', 'flux', 'contour', 'pooled', 'model', 'differential', 'harmonic'];
  // illustrative quadrant correlations (top left, top right, bottom left, bottom right) of tiles T and S
  const AX_QUAD = { T: [0.93, 0.91, 0.95, 0.9], S: [0.92, 0.94, 0.12, 0.91] };
