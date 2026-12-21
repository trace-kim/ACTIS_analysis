    // =====================================================================
    // direct.js: the state the beats animate (S) and one director per chapter and deep dive.
    // DEF is the model at rest (the intro): every station assembled, the pages merged, the tiles screened,
    // every method's apparatus in place, the bins filled.
    // =====================================================================
    const DEF = {
      emph: null,
      // scan
      fovZ: 0.5,       // the field of view along stripe 1, 0 (top) … 1 (bottom)
      laneHi: -1,      // the one lane drawn bright (−1: all alike)
      lanes: 1,        // how many lanes are drawn, 0 … 1
      share: 0.6,      // the shared strips between lanes
      arrows: 0,       // the scan arrows shown
      s2: 0,           // the stored copy of stripe 2 lifted (0 … 1)
      s2rot: 0,        // … and turned over (0 … 1)
      s2off: 0,        // … and moved along the stripe (the shift between stripes)
      stackN: 1,       // the board stacks' fill
      files: 1,        // the file names shown
      pageUp: 0,       // one page lifted off stack 1
      hdr: 0.5,        // the header card's brightness
      ghost: 0,        // the CD map that is not built yet
      // merge
      mLine: 2,        // 0 in the stacks, 1 spread on the merge tray, 2 joined
      band: 0.35,      // the shared bands
      give: 0,         // the given-up halves dimmed
      seamOn: 1,       // the seam lines
      mEdge: 1,        // the merged page's outline
      corr: 0,         // the seam agreement bars
      blocks: 0,       // read blocks running along the cable
      // tiles
      lstack: 4,       // pages on the long tray (0 … 4)
      grid: 1,         // the tile grid drawn (0 … 1)
      margin: 0.5,     // the side margins' strength
      cross: 0,        // the tile across a page boundary
      leftover: 0.5,   // the rows left over
      // screen
      smap: 2,         // 0 none, 1 what the tiles hold, 2 the verdict
      rs: 0,           // tiles R and S framed
      tmpl: 1,         // the template: 0 on the reference page, 1 on the stand
      tAlign: 1,       // … 0 at its first place, 1 moved by the shift
      tmplOn: 0,       // the template shown
      tArrow: 0,       // the shift arrow
      quad: 0,         // the quadrant panels
      showS: 0,        // tile S on the stand instead of T
      seeds: 1,        // the seeds dropped onto the tile
      led: 0,          // the stand's light: 1 accepted, −1 rejected
      lat: 0,          // the lattice dive: 1 islands, 2 centres, 3 basis, 4 shape
      jump: 0,         // the shift dive: the template one pitch off
      // the rail
      railT: -1,       // tile T's copies on the rail (−1 none, 0 … 1 along it)
      railAll: 0,      // copies go to every pedestal at once
      railRef: 0,      // the copies are the template, not tile T
      travel: -1,      // the tile travelling the whole path (−1 none)
      pathOn: 0,       // the gold path
      // raw
      rawFlat: 0,      // bars level to the mean
      rawSplit: 0,     // openings and background told apart
      lamp: 1,         // the illumination (the gain)
      // flux
      fDisc: 1, fBg: 1, fCaps: 1, fSig: AX.blurPx, fBad: 0, fLed: 0,
      // contour
      cDark: 1, cBright: 1, cHalf: 1, cRays: 1, cCross: 1, cPoly: 1, cSig: AX.blurPx, cLong: 0, cCut: 1,
      // pooled
      pWin: 1, pLevels: 1, pW: 1, pFail: 0, pPitch: AX.pitchPx,
      // fit
      tY: 0,           // the template's height above A (0 on A, 1 up at the gantry)
      tNb: 1,          // the neighbours' templates
      tLib: -1,        // the library ring lit (−1 none)
      tBlur: -1,       // the blur bell lit (−1 none, 9 all)
      tBad: 0,         // the page has no usable blur
      tStep: 6,        // the fit's progress, 0 … 6 steps
      tGaps: 1,        // the residual needles
      diff: 0,         // differential: one step
      // harmonic
      hSpec: 1, hSign: 1, hEnv: 1, hD: AX.holePx, hSig: AX.blurPx, hProbe: 0, hPass: 0, hFund: 0, hRing: 0, hStarts: 0,
      // bins
      bGrid: 1, bFrame: 1, bReject: 1, bMean: 1, bMethod: 0, bOut: 0, bBatch: 0
    };
    const S = Object.assign({}, DEF);
    const resetS = () => { Object.assign(S, DEF); };
    // a repeating step through n items, d seconds each
    const cyc = (st, d, n) => Math.floor(st / d) % n;

    const DIRECT = {
      intro(ph, st) {
        S.pathOn = 1;
        if (ph === 'travel') S.travel = clamp(st / 9, 0, 1);
        else if (ph === 'bench') { S.pathOn = 0; S.emph = ['raw', 'flux', 'contour', 'pooled', 'fit', 'harm'][cyc(st, 1.0, 6)]; }
        else if (ph === 'map') { S.pathOn = 0; S.ghost = sstep(0.4, 1.6, st); }
      },
      scan(ph, st) {
        S.hdr = 0.35;
        if (ph === 'pass') { S.laneHi = 0; S.lanes = 0.13; S.share = 0; S.fovZ = (st / 5) % 1; }
        else if (ph === 'lanes') { S.lanes = 0.13 + 0.87 * sstep(0.2, 2.6, st); S.share = sstep(2.6, 3.4, st); S.fovZ = 0; }
        else if (ph === 'dir') { S.arrows = 1; S.s2 = sstep(0.6, 1.4, st); S.s2rot = sstep(1.8, 3.4, st); }
        else if (ph === 'files') { S.stackN = sstep(0.2, 4.0, st); S.fovZ = clamp(st / 4.0, 0, 1); S.files = sstep(3.8, 4.4, st); }
        else if (ph === 'page') { S.pageUp = sstep(0.3, 1.4, st); S.hdr = 0.35 + 0.65 * sstep(1.4, 2.0, st); }
      },
      merge(ph, st) {
        S.band = 0;
        S.seamOn = 0;
        S.mEdge = 0;
        if (ph === 'line') S.mLine = sstep(0.3, 2.6, st);
        else if (ph === 'overlap') { S.mLine = 1 + sstep(0.2, 1.4, st); S.band = sstep(1.4, 2.0, st); S.give = sstep(2.4, 3.0, st); }
        else if (ph === 'join') { S.band = 0.25; S.give = 1; S.seamOn = sstep(0.2, 0.8, st); S.mEdge = sstep(0.6, 1.4, st); }
        else if (ph === 'corr') { S.seamOn = 1; S.mEdge = 1; S.band = 0.5 + 0.4 * Math.sin(st * 3); S.corr = sstep(0.3, 2.6, st); }
        else if (ph === 'gpu') { S.seamOn = 1; S.mEdge = 1; S.blocks = 1; }
      },
      tiles(ph, st) {
        S.smap = 0;
        S.seeds = 0;
        if (ph === 'stack') { S.lstack = 4 * sstep(0.2, 3.8, st); S.grid = 0; S.margin = 0; S.leftover = 0; }
        else if (ph === 'grid') { S.grid = sstep(0.3, 3.2, st); S.margin = 0; S.leftover = 0; }
        else if (ph === 'margin') { S.margin = 0.4 + 0.6 * sstep(0.2, 0.9, st); }
        else if (ph === 'cross') { S.cross = 0.6 + 0.4 * Math.sin(st * 3); S.leftover = sstep(1.2, 1.8, st) + 0.2; }
      },
      screen(ph, st) {
        S.seeds = 0;
        S.tmpl = 0;
        S.tmplOn = 1;
        if (ph === 'mixed') { S.smap = 1; S.rs = sstep(0.5, 1.2, st); S.tmplOn = 0; }
        else if (ph === 'ref') { S.smap = 0; S.tmpl = 0.12 * sstep(0.4, 1.4, st); }
        else if (ph === 'shift') { S.smap = 0; S.tmpl = sstep(0.3, 2.0, st); S.tAlign = sstep(2.6, 3.8, st); S.tArrow = sstep(2.2, 2.6, st) * (1 - sstep(4.2, 4.6, st)); }
        else if (ph === 'quad') { S.tmpl = 1; S.quad = sstep(0.3, 1.4, st); }
        else if (ph === 'fail') { S.tmpl = 1; S.quad = 1; S.showS = 1; S.led = st > 1.2 ? -1 : 0; S.rs = 1; }
        else if (ph === 'seeds') { S.tmpl = 1; S.tmplOn = 1 - sstep(0.2, 0.8, st); S.led = 1; S.seeds = sstep(0.6, 1.8, st); S.smap = 2; }
        else if (ph === 'check') { S.tmplOn = 0; S.seeds = 1; S.railRef = 1; S.railAll = 1; S.railT = clamp(st / 3.5, 0, 1); }
      },
      // the lattice dive: what discover() finds on the reference page
      lattice(ph, st) {
        S.tmplOn = 0;
        S.smap = 0;
        if (ph === 'islands') S.lat = 1 + 0 * st;
        else if (ph === 'centres') S.lat = 1 + sstep(0.2, 1.0, st);
        else if (ph === 'basis') S.lat = 2 + sstep(0.2, 1.0, st);
        else if (ph === 'shape') S.lat = 3 + sstep(0.2, 1.0, st);
      },
      // the shift dive: on the stand
      shiftd(ph, st) {
        S.tmpl = 1;
        S.tmplOn = 1;
        S.seeds = 0;
        if (ph === 'corr') { S.tAlign = sstep(0.4, 1.6, st); S.tArrow = 1; }
        else if (ph === 'pitch') { S.tAlign = 1; S.jump = st < 1.2 ? 0 : (st < 2.6 ? sstep(1.2, 1.6, st) : 1 - sstep(2.6, 3.0, st)); S.tArrow = 1; }
        else if (ph === 'sub') { S.tAlign = 0.85 + 0.15 * sstep(0.6, 1.6, st); S.tArrow = 1; }
      },
      raw(ph, st) {
        if (ph === 'flat') S.rawFlat = sstep(0.4, 2.2, st);
        else if (ph === 'whole') S.rawSplit = sstep(0.3, 1.0, st);
        else if (ph === 'gain') S.lamp = 1 - 0.45 * sstep(0.5, 2.0, st);
      },
      flux(ph, st) {
        if (ph === 'disc') { S.fDisc = sstep(0.2, 1.0, st); S.fBg = 0; S.fCaps = sstep(0.8, 1.6, st); }
        else if (ph === 'bg') { S.fBg = sstep(0.3, 1.2, st); }
        else if (ph === 'blur') { S.fSig = AX.blurPx + 0.9 * sstep(0.5, 2.5, st); }
        else if (ph === 'unit') { S.fLed = sstep(0.3, 0.6, st); S.fBad = sstep(1.0, 1.4, st); }
      },
      contour(ph, st) {
        if (ph === 'level') { S.cDark = sstep(0.3, 0.9, st); S.cBright = sstep(1.0, 1.6, st); S.cHalf = sstep(1.9, 2.6, st); S.cRays = 0; S.cCross = 0; S.cPoly = 0; S.cCut = 0; }
        else if (ph === 'rays') { S.cCut = 1; S.cRays = sstep(0.2, 1.4, st); S.cCross = 0; S.cPoly = 0; }
        else if (ph === 'cross') { S.cCross = sstep(0.2, 1.4, st); S.cPoly = 0; S.cLong = sstep(1.0, 1.6, st); }
        else if (ph === 'poly') { S.cPoly = sstep(0.2, 1.2, st); }
        else if (ph === 'blur') { S.cSig = AX.blurPx + 0.8 * sstep(0.5, 2.5, st); }
      },
      pooled(ph, st) {
        if (ph === 'window') { S.pWin = sstep(0.2, 1.0, st); S.pLevels = 0; S.pW = 0; }
        else if (ph === 'levels') { S.pLevels = sstep(0.2, 1.0, st); S.pW = 0; }
        else if (ph === 'weights') { S.pW = sstep(0.3, 2.0, st); }
        else if (ph === 'fail') { S.pFail = sstep(0.2, 0.8, st) * (0.8 + 0.2 * Math.sin(st * 4)); }   // stays above 0.6 once on
        // the dense dive
        else if (ph === 'size') { S.pW = 0; S.pLevels = 0; S.pWin = 1; }
        else if (ph === 'edge') { S.pFail = 1; }
        else if (ph === 'wide') { S.pPitch = AX.pitchPx + (8 - AX.pitchPx) * sstep(0.4, 1.8, st); }
      },
      fit(ph, st) {
        if (ph === 'lower') { S.tY = 1 - sstep(0.3, 2.0, st); S.tNb = 0; S.tGaps = 0; S.tStep = 0; }
        else if (ph === 'library') { S.tLib = cyc(st, 0.5, 9); S.tNb = 0; S.tStep = 0; S.tGaps = 0; }
        else if (ph === 'neigh') { S.tNb = sstep(0.2, 1.2, st); S.tStep = 0; S.tGaps = 0; }
        else if (ph === 'blur') { S.tBlur = st < 4.8 ? cyc(st, 0.8, 6) : 1; S.tStep = 0; S.tGaps = 0; }
        else if (ph === 'model') { S.tStep = clamp(st / 0.6, 0, 6); }
        else if (ph === 'diff') { S.diff = 1; S.tStep = st < 1 ? 0 : 6; }
        // the blur dive
        else if (ph === 'cands') { S.tBlur = 9; S.tStep = 0; S.tGaps = 0; }
        else if (ph === 'fine') { S.tBlur = 1; S.tStep = 6; }
        else if (ph === 'bad') { S.tBlur = 9; S.tBad = 1; S.tStep = 0; S.tGaps = 0; }
        else if (ph === 'step') { S.tBlur = 2; S.tStep = 6; }
      },
      harm(ph, st) {
        if (ph === 'spec') { S.hSpec = sstep(0.3, 1.6, st); S.hSign = 0; S.hEnv = 0; }
        else if (ph === 'sign') { S.hSign = sstep(0.3, 1.4, st); S.hEnv = 0; }
        else if (ph === 'env') { S.hEnv = sstep(0.3, 1.3, st); }
        else if (ph === 'fit') {
          const k = Math.min(2, Math.floor(st / 1.6));
          const d0 = [0.23, 0.46, 0.74][k] * AX.pitchPx;
          S.hD = d0 + (AX.holePx - d0) * sstep(0.3, 1.3, st - 1.6 * k);
          S.hStarts = k + 1;
        }
        else if (ph === 'test') { S.hProbe = sstep(0.2, 1.0, st); S.hPass = sstep(1.2, 2.0, st); }
        // the orders dive
        else if (ph === 'fund') { S.hFund = 0.6 + 0.4 * Math.sin(st * 3); }
        else if (ph === 'good') { S.hPass = 1; S.hRing = sstep(0.2, 1.0, st); }
        else if (ph === 'gpu') { S.hStarts = 3; }
      },
      bins(ph, st) {
        if (ph === 'grid') { S.bGrid = sstep(0.2, 2.6, st); S.bFrame = 0; S.bReject = 0; S.bMean = 0; }
        else if (ph === 'frame') { S.bFrame = sstep(0.3, 1.5, st); S.bReject = 0; S.bMean = 0; }
        else if (ph === 'reject') { S.bReject = sstep(0.5, 1.5, st); S.bMean = 0; }
        else if (ph === 'mean') { S.bMean = sstep(0.3, 1.6, st); S.bMethod = st > 3 ? 1 : 0; }
        else if (ph === 'files') { S.bOut = sstep(0.3, 1.4, st); }
        // the runs dive
        else if (ph === 'batch') { S.bBatch = st < 1.6 ? 1 : (st < 2.4 ? 0 : 2); }
        else if (ph === 'resume') { S.bGrid = 0.5 + 0.5 * sstep(1.0, 3.0, st); S.bOut = 1; }
        else if (ph === 'trial') { S.bOut = 1; S.bBatch = 3; }
        else if (ph === 'super') { S.bOut = 1; }
      },
      recap(ph, st) {
        if (ph === 'family') S.emph = ['fam0', 'fam1', 'fam2'][cyc(st, 2.0, 3)];
        else if (ph === 'pass') { S.railAll = 1; S.railT = clamp(st / 3.2, 0, 1); }
        else if (ph === 'compare') S.bMethod = cyc(st, 1.2, 7);
        else if (ph === 'next') { S.ghost = sstep(0.3, 1.2, st); S.s2 = sstep(0.8, 1.4, st); S.s2rot = sstep(1.6, 2.8, st); S.s2off = sstep(3.0, 3.8, st); }
        // the mapnext dive
        else if (ph === 'flip') { S.s2 = 1; S.s2rot = sstep(0.4, 2.0, st); S.arrows = 1; }
        else if (ph === 'offset') { S.s2 = 1; S.s2rot = 1; S.s2off = sstep(0.4, 1.8, st); }
        else if (ph === 'place') { S.ghost = sstep(0.2, 1.4, st); }
      },
      idle(t) {
        S.fovZ = (t / 8) % 1;
        S.blocks = 1;
      }
    };
