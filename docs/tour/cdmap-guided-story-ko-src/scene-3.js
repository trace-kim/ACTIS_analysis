    // =====================================================================
    // scene-3.js: the method bench. Six pedestals; five carry the same 34 × 34 px patch of tile T as pixel
    // bars (height = DN, 1 unit = 7.7 px), with opening A in its middle; the sixth carries the spectrum.
    // The pixel values are computed from blurred discs (data.js), an illustration, not a measurement.
    // =====================================================================
    const PY = 0.92;                     // the pedestals' top
    const PXU = 0.13;                    // one pixel
    const NP = AX.patchN;
    const HMAX = 1.5;
    const dnH = (dn) => 0.02 + dn / 255 * HMAX;
    const PZ = BZ + 0.5;                 // the patch's middle (the back of each pedestal holds its panels)
    const pedestal = (grp, x, name, sub) => {
      const g0 = group(x, 0, BZ);
      const body = roundBoxGeo(5, 0.84, 6, 0.16);
      mesh(body, finish(grp, 'granite'), 0, 0.44, 0, g0);
      edges(body, lineMat(grp, 0x0b0d10, 0.45), 0, 0.44, 0, g0, 25);
      mesh(roundBoxGeo(5.2, 0.06, 6.2, 0.2), finish(grp, 'dark'), 0, 0.03, 0, g0);
      mesh(roundBoxGeo(4.9, 0.06, 5.9, 0.12), finish(grp, 'steel'), 0, 0.89, 0, g0);
      mesh(boltsGeo(0.05, 1, 0.06, V(2.3, 0.92, 2.8)), finish(grp, 'steel'), 0, 0, 0, g0);
      mesh(boltsGeo(0.05, 1, 0.06, V(-2.3, 0.92, 2.8)), finish(grp, 'steel'), 0, 0, 0, g0);
      mesh(boltsGeo(0.05, 1, 0.06, V(2.3, 0.92, -2.8)), finish(grp, 'steel'), 0, 0, 0, g0);
      mesh(boltsGeo(0.05, 1, 0.06, V(-2.3, 0.92, -2.8)), finish(grp, 'steel'), 0, 0, 0, g0);
      mesh(new T.PlaneGeometry(1.6, 0.8), basic(grp, { map: textTex(name, sub, '#A99BFF') }), 0, 0.45, 3.012, g0);
      blobShadow(grp, x, 0, BZ, 3.4, 3.9);
      return g0;
    };
    // a patch of pixel bars
    const barGeo = new T.BoxGeometry(PXU * 0.9, 1, PXU * 0.9).translate(0, 0.5, 0);
    const PATCH = {};
    const patchAt = (grp, x) => {
      const m = inst(barGeo, solid(grp, 0xffffff, { roughness: 0.5, metalness: 0.1 }), NP * NP);
      const P = { m: m, x: x, left: x - NP / 2 * PXU, top: PZ - NP / 2 * PXU, key: '' };
      PATCH[grp] = P;
      return P;
    };
    const pxW = (P, u) => P.left + u * PXU;      // a pixel coordinate (continuous) to world x
    const pyW = (P, v) => P.top + v * PXU;       // … to world z
    const AXW = (P) => V(pxW(P, AX.seedA[0]), PY, pyW(P, AX.seedA[1]));
    const PITCHW = AX.pitchPx * PXU;
    // a panel showing the whole tile, on a post at the back of a pedestal
    const tilePanel = (grp, x) => {
      mesh(strutGeo(V(x, PY, BZ - 2.45), V(x, 2.0, BZ - 2.45), 0.05), finish(grp, 'steel'), 0, 0, 0);
      mesh(new T.CylinderGeometry(0.16, 0.18, 0.05, 20), finish(grp, 'graphite'), x, PY + 0.025, BZ - 2.45);
      const pg = new T.BoxGeometry(1.84, 1.84, 0.04);
      mesh(pg, finish(grp, 'graphite'), x, 2.85, BZ - 2.5);
      mesh(new T.PlaneGeometry(1.7, 1.7), pageMat(grp, TEX_T), x, 2.85, BZ - 2.475);
      const fm = lineMat(grp, COL.gold, 1);
      staticLine([V(x - 0.86, 1.99, BZ - 2.47), V(x + 0.86, 1.99, BZ - 2.47), V(x + 0.86, 3.71, BZ - 2.47), V(x - 0.86, 3.71, BZ - 2.47)], fm, null, true);
      return fm;
    };

    // ---------- raw: the mean lid, the whole tile, the lamp ----------
    pedestal('raw', PED.raw, 'raw', '평균 밝기');
    const P_RAW = patchAt('raw', PED.raw);
    tilePanel('raw', PED.raw);
    const lidGeo = new T.BoxGeometry(NP * PXU, 0.02, NP * PXU);
    const lidMat = glass('raw', COL.violet, 0.4);
    const lid = mesh(lidGeo, lidMat, PED.raw, 1, PZ);
    edges(lidGeo, lineMat('raw', 0xd8d2ff, 0.95), 0, 0, 0, lid);
    // the lamp on its arm over the patch
    const LAMP = V(PED.raw + 0.9, 3.6, PZ + 0.3);
    mesh(strutGeo(V(PED.raw + 2.25, PY, BZ - 2.6), V(PED.raw + 2.25, 3.9, BZ - 2.6), 0.06), finish('raw', 'steel'), 0, 0, 0);
    mesh(pipeGeo([V(PED.raw + 2.25, 3.9, BZ - 2.6), V(PED.raw + 2.25, 3.9, LAMP.z), V(LAMP.x, 3.9, LAMP.z)], 0.05, 0.3), finish('raw', 'steel'), 0, 0, 0);
    mesh(latheGeo([[0.05, 0.3], [0.12, 0.28], [0.32, 0.02], [0.34, 0], [0.3, 0], [0.1, 0.25], [0.05, 0.27]], 40), finish('raw', 'graphite'), LAMP.x, LAMP.y - 0.02, LAMP.z);
    const lampFace = glow('raw', 0xfff3d6, 1);
    mesh(discGeo(0.3, 32).rotateX(Math.PI), lampFace, LAMP.x, LAMP.y - 0.005, LAMP.z);
    const lampBeam = beamMat('raw', 0.35);
    mesh(slabGeo(V(LAMP.x, LAMP.y, LAMP.z), V(LAMP.x - 0.6, PY + 1.6, PZ), 1.2, 1.2, new T.Color(0xfff3d6), (f) => fadeEnds(f, 0.02, 0.6, 0.6)), lampBeam, 0, 0, 0);

    // ---------- flux: the disc, the ring, the background, the caps ----------
    pedestal('flux', PED.flux, 'flux', '빛의 양');
    const P_FLUX = patchAt('flux', PED.flux);
    const FA = AXW(P_FLUX);
    const fluxR = 0.5 * PITCHW;
    const fluxCol = glass('flux', COL.violet, 0.12);
    const fluxColGeo = new T.CylinderGeometry(fluxR, fluxR, 1.7, 48, 1, true);
    mesh(fluxColGeo, fluxCol, FA.x, PY + 0.85, FA.z);
    const fluxRim = lineMat('flux', COL.violet, 1);
    const fluxRimLo = staticLine(circlePts(fluxR, 64), fluxRim);
    fluxRimLo.position.set(FA.x, PY + 0.24, FA.z);
    const fluxRimHi = staticLine(circlePts(fluxR, 64), fluxRim);
    fluxRimHi.position.set(FA.x, PY + 1.7, FA.z);
    const bgRingMat = flat('flux', COL.slate, 0.55);
    const bgRing = mesh(ringGeo(0.48 * PITCHW, 0.64 * PITCHW, 64), bgRingMat, FA.x, PY + 0.25, FA.z);
    const bgPlaneMat = glass('flux', COL.slate, 0.35);
    const bgPlane = mesh(discGeo(0.64 * PITCHW, 64), bgPlaneMat, FA.x, PY + 0.25, FA.z);
    const FCAP_N = 81;
    const fluxCaps = inst(new T.BoxGeometry(PXU * 0.94, 1, PXU * 0.94).translate(0, 0.5, 0), solid('flux', 0xffffff, { roughness: 0.4, emissive: COL.violet, emissiveIntensity: 0.25 }), FCAP_N);
    const fluxBadMat = lineMat('flux', COL.red, 1);
    const fluxBad = staticLine(circlePts(fluxR, 48), fluxBadMat);
    fluxBad.position.set(FA.x + PITCHW + 0.3, PY + 0.24, FA.z - PITCHW + 0.2);
    const fLedOk = basic('flux', { color: COL.mint });
    const fLedBad = basic('flux', { color: COL.red });
    mesh(roundBoxGeo(0.16, 0.06, 0.04, 0.02), fLedOk, PED.flux + 1.2, 0.62, BZ + 3.02);
    mesh(roundBoxGeo(0.16, 0.06, 0.04, 0.02), fLedBad, PED.flux + 1.5, 0.62, BZ + 3.02);

    // ---------- contour: the dark, bright and half-way planes, the rays, the polygon ----------
    pedestal('contour', PED.contour, 'contour', '반쯤 밝은 경계');
    const P_CON = patchAt('contour', PED.contour);
    const CA = AXW(P_CON);
    const RAYLEN = AX.rayLen * PITCHW;
    const conDark = glass('contour', COL.slate, 0.42);
    const conBright = glass('contour', 0xffffff, 0.3);
    const conHalf = glass('contour', COL.violet, 0.4);
    const darkPl = mesh(flatGeo(new T.PlaneGeometry(2.3, 2.3)), conDark, CA.x, 1, CA.z);
    const brightPl = mesh(flatGeo(new T.PlaneGeometry(1.0, 1.0)), conBright, CA.x, 1, CA.z);
    const halfPl = mesh(discGeo(RAYLEN + 0.05, 64), conHalf, CA.x, 1, CA.z);
    const halfRim = staticLine(circlePts(RAYLEN + 0.05, 64), lineMat('contour', 0xd8d2ff, 0.9));
    const rays = liveLine(AX.rays * 2, lineMat('contour', 0xe6ebf5, 0.9), true);
    const crossDots = inst(new T.SphereGeometry(0.03, 10, 8), basic('contour', { color: COL.violet }), AX.rays);
    const polyLine = liveLine(AX.rays + 1, lineMat('contour', COL.violet, 1));
    const eqCircle = liveLine(65, dashMat('contour', 0xffffff, 0.9, 0.05));
    // one ray carried on into the neighbour (contour.cross)
    const longRay = liveLine(2, lineMat('contour', COL.gold, 1));

    // ---------- pooled: the window cage, the core, the border samples, the weights ----------
    pedestal('pooled', PED.pooled, 'pooled', '점유율의 합');
    const P_POOL = patchAt('pooled', PED.pooled);
    const PA = AXW(P_POOL);
    const WIN_HALF = Math.max(2, Math.floor((AX.pitchPx - 1) / 2));     // 2 at 6.77 px
    const WIN = 2 * WIN_HALF + 1;
    const wi0 = Math.floor(AX.seedA[0]) - WIN_HALF;                       // the window's first pixel
    const wj0 = Math.floor(AX.seedA[1]) - WIN_HALF;
    const winX = pxW(P_POOL, wi0 + WIN / 2);
    const winZ = pyW(P_POOL, wj0 + WIN / 2);
    const cageW = WIN * PXU + 0.03;
    const CAGE = group(winX, PY, winZ);   // scaled in x and z when the window grows (the dense dive)
    mesh(frameGeo(cageW + 0.06, cageW + 0.06, 0.04, 0.05), finish('pooled', 'steel'), 0, 0, 0, CAGE);
    mesh(frameGeo(cageW + 0.06, cageW + 0.06, 0.04, 0.04), finish('pooled', 'steel'), 0, 1.62, 0, CAGE);
    [[1, 1], [1, -1], [-1, 1], [-1, -1]].forEach(([sx, sz]) => mesh(strutGeo(V(sx * cageW / 2, 0, sz * cageW / 2), V(sx * cageW / 2, 1.64, sz * cageW / 2), 0.018), finish('pooled', 'steel'), 0, 0, 0, CAGE));
    const coreLine = staticLine(rectPts(-1.5 * PXU, -1.5 * PXU, 1.5 * PXU, 1.5 * PXU, 0), lineMat('pooled', 0xffffff, 1), null, true);
    const BORDER = [];
    for (let k = 0; k < WIN; k++) { BORDER.push([wi0 + k, wj0], [wi0 + k, wj0 + WIN - 1]); }
    for (let k = 1; k < WIN - 1; k++) { BORDER.push([wi0, wj0 + k], [wi0 + WIN - 1, wj0 + k]); }
    const borderDots = inst(new T.SphereGeometry(0.035, 10, 8), basic('pooled', { color: COL.slate }), BORDER.length);
    const wCaps = inst(new T.BoxGeometry(PXU * 0.7, 1, PXU * 0.7).translate(0, 0.5, 0), solid('pooled', COL.violet, { roughness: 0.35, emissive: COL.violet, emissiveIntensity: 0.3 }), WIN * WIN);
    const pLedOk = basic('pooled', { color: COL.mint });
    const pLedBad = basic('pooled', { color: COL.red });
    mesh(roundBoxGeo(0.16, 0.06, 0.04, 0.02), pLedOk, PED.pooled + 1.2, 0.62, BZ + 3.02);
    mesh(roundBoxGeo(0.16, 0.06, 0.04, 0.02), pLedBad, PED.pooled + 1.5, 0.62, BZ + 3.02);

    // ---------- fit (model, differential): gantry, template, neighbours, library, blur rack ----------
    pedestal('fit', PED.fit, 'model · differential', '블러 템플릿 맞춤');
    const P_FIT = patchAt('fit', PED.fit);
    const TA = AXW(P_FIT);
    // the gantry over the patch
    [-1, 1].forEach((sx) => {
      mesh(strutGeo(V(PED.fit + sx * 2.3, PY, PZ), V(PED.fit + sx * 2.3, 3.5, PZ), 0.06), finish('fit', 'steel'), 0, 0, 0);
      mesh(roundBoxGeo(0.3, 0.06, 0.3, 0.05), finish('fit', 'graphite'), PED.fit + sx * 2.3, PY + 0.03, PZ);
    });
    mesh(new T.BoxGeometry(4.8, 0.14, 0.18), finish('fit', 'graphite'), PED.fit, 3.5, PZ);
    const carriage = mesh(roundBoxGeo(0.4, 0.24, 0.36, 0.05), finish('fit', 'steel'), TA.x, 3.36, PZ);
    const rod = mesh(new T.CylinderGeometry(0.025, 0.025, 1, 12), finish('fit', 'steel'), TA.x, 3, TA.z);
    // the template: a blurred opening as a surface over a 9 × 9 px stamp, drawn as a wire mesh
    const STAMP = 9;
    const stampW = STAMP * PXU;
    const tmplGeo = flatGeo(new T.PlaneGeometry(stampW, stampW, 36, 36));
    const tmplBase = Float32Array.from(tmplGeo.attributes.position.array);
    const fitWire = flat('fit', COL.violet, 0.95);
    fitWire.wireframe = true;
    const fitTmpl = mesh(tmplGeo, fitWire, TA.x, 0, TA.z);
    const fitRim = liveLine(49, lineMat('fit', COL.orange, 1), false, true);
    // the neighbours' templates (fixed, at rest size and blur)
    const nbGeo = flatGeo(new T.PlaneGeometry(stampW, stampW, 24, 24));
    { const a = nbGeo.attributes.position.array;
      for (let i = 0; i < a.length; i += 3) a[i + 1] = dnH(AX.dark + AX.span * axLight(AX.seedA[0] + a[i] / PXU, AX.seedA[1] + a[i + 2] / PXU, AX.blurPx)) - dnH(AX.dark); }
    const nbWire = flat('fit', COL.violet, 0.4);
    nbWire.wireframe = true;
    const NB = [];
    [[-1, -1], [0, -1], [1, -1], [-1, 0], [1, 0], [-1, 1], [0, 1], [1, 1]].forEach(([i, j]) => NB.push(mesh(nbGeo, nbWire, TA.x + i * PITCHW, PY + dnH(AX.dark) + 0.02, TA.z + j * PITCHW)));
    mesh(frameGeo(stampW + 0.08, stampW + 0.08, 0.04, 0.05), finish('fit', 'steel'), TA.x, PY, TA.z);
    const gaps = inst(new T.BoxGeometry(0.03, 1, 0.03).translate(0, 0.5, 0), basic('fit', { color: 0xff9db0 }), STAMP * STAMP);
    // the library rack: nine sizes from 0.48 to 1.72 times the contour size, on pegs at the back
    const LIB_N = 9;
    const libRings = [];
    mesh(roundBoxGeo(4.2, 0.08, 0.3, 0.05), finish('fit', 'graphite'), PED.fit - 0.2, PY + 0.04, BZ - 2.5);
    for (let k = 0; k < LIB_N; k++) {
      const f = 0.48 + k * (1.72 - 0.48) / (LIB_N - 1);
      const r = f * AX.holePx * PXU * 0.5 * 1.6;
      const x = PED.fit - 2.0 + k * 0.47;
      mesh(strutGeo(V(x, PY + 0.08, BZ - 2.5), V(x, PY + 0.55 + r, BZ - 2.5), 0.02), finish('fit', 'steel'), 0, 0, 0);
      const rm = solid('fit', COL.violet, { roughness: 0.35, metalness: 0.3, emissive: COL.violet, emissiveIntensity: 0.1 });
      mesh(torusGeo(r, 0.022, V(x, PY + 0.6 + r, BZ - 2.5), V(0, 0, 1)), rm, 0, 0, 0);
      libRings.push(rm);
    }
    // the blur rack: six Gaussian bells (the candidate blurs), on a shelf at the back right
    mesh(roundBoxGeo(1.2, 0.06, 2.5, 0.05), finish('fit', 'graphite'), PED.fit + 1.95, PY + 0.9, BZ - 1.55);
    mesh(strutGeo(V(PED.fit + 1.95, PY, BZ - 2.6), V(PED.fit + 1.95, PY + 0.88, BZ - 2.6), 0.04), finish('fit', 'steel'), 0, 0, 0);
    mesh(strutGeo(V(PED.fit + 1.95, PY, BZ - 0.5), V(PED.fit + 1.95, PY + 0.88, BZ - 0.5), 0.04), finish('fit', 'steel'), 0, 0, 0);
    const bellMats = [];
    AX.blurCand.forEach((b, k) => {
      const sg = (b[0] + b[1]) / 2;
      const prof = [];
      for (let i = 0; i <= 16; i++) { const r = i / 16 * 0.36; prof.push([r, 0.34 * Math.exp(-(r * r) / (2 * Math.pow(sg * 0.13, 2)))]); }
      const geo = latheGeo(prof, 20);
      if (b[0] !== b[1]) geo.scale(b[0] / sg, 1, b[1] / sg);
      const bm = flat('fit', COL.orange, 0.85);
      bm.wireframe = true;
      bellMats.push(bm);
      mesh(geo, bm, PED.fit + 1.95 + (k % 2 ? 0.27 : -0.27), PY + 0.93, BZ - 2.4 + Math.floor(k / 2) * 0.82);
    });

    // ---------- harmonic: the whole tile, the spectrum table, the orders, the envelope ----------
    pedestal('harm', PED.harm, 'harmonic', '격자 차수');
    tilePanel('harm', PED.harm);
    const SPY = PY + 0.95;                // the spectrum plane
    const FU = 5;                         // 1 unit = 0.2 cycles/px
    const specGeo = roundBoxGeo(4.6, 0.04, 4.6, 0.1);
    mesh(specGeo, glass('harm', 0x2a3350, 0.55), PED.harm, SPY - 0.02, PZ);
    edges(specGeo, lineMat('harm', 0x8090b0, 0.8), PED.harm, SPY - 0.02, PZ, null, 25);
    [[1, 1], [1, -1], [-1, 1], [-1, -1]].forEach(([sx, sz]) => mesh(strutGeo(V(PED.harm + sx * 2.1, PY, PZ + sz * 2.1), V(PED.harm + sx * 2.1, SPY - 0.04, PZ + sz * 2.1), 0.04), finish('harm', 'steel'), 0, 0, 0));
    const specGrid = [];
    for (let k = -3; k <= 3; k++) {
      const u = k / AX.pitchPx * FU;
      specGrid.push(V(PED.harm + u, SPY + 0.003, PZ - 2.25), V(PED.harm + u, SPY + 0.003, PZ + 2.25), V(PED.harm - 2.25, SPY + 0.003, PZ + u), V(PED.harm + 2.25, SPY + 0.003, PZ + u));
    }
    staticSegs(specGrid, lineMat('harm', 0x56627e, 0.6));
    const lim = 0.445 * FU;
    staticLine(rectPts(PED.harm - lim, PZ - lim, PED.harm + lim, PZ + lim, SPY + 0.006), dashMat('harm', 0xc8d0e0, 0.9, 0.1), null, true).computeLineDistances();
    const spikes = inst(new T.BoxGeometry(0.11, 1, 0.11).translate(0, 0.5, 0), solid('harm', 0xffffff, { roughness: 0.35, emissive: COL.violet, emissiveIntensity: 0.25 }), AX_ORDERS.length);
    const PROBES = [];
    AX_ORDERS.forEach((o) => { if (Math.abs(o[0]) + Math.abs(o[1]) <= 2) PROBES.push([o[2] + 0.035, o[3] + 0.03]); });
    const probes = inst(new T.BoxGeometry(0.08, 1, 0.08).translate(0, 0.5, 0), solid('harm', COL.slate, { roughness: 0.5 }), PROBES.length);
    const envGeo = flatGeo(new T.PlaneGeometry(4.4, 4.4, 44, 44));
    const envBase = Float32Array.from(envGeo.attributes.position.array);
    const envWire = flat('harm', COL.violet, 0.5);
    envWire.wireframe = true;
    const envMesh = mesh(envGeo, envWire, PED.harm, SPY, PZ);
    const envMtfLine = liveLine(60, lineMat('harm', COL.orange, 1));
    const hLedOk = basic('harm', { color: COL.mint });
    mesh(roundBoxGeo(0.16, 0.06, 0.04, 0.02), hLedOk, PED.harm + 1.2, 0.62, BZ + 3.02);
