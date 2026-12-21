    // =====================================================================
    // scene-2.js: the long tray of tiles, the screening station, the rail to the bench, the bin plate.
    // =====================================================================

    // =====================================================================
    // 4. the tiles station: four merged pages end to end (5,408 × 8,192 px), the 10 µm grid over them
    // =====================================================================
    standTray('tiles', AT.tiles, 6.2, 9.0, RY);
    const LY = RY + 0.1;                 // the image surface
    const imgX = (px) => AT.tiles.x - AX_LONG.w / 2000 + px / 1000;
    const imgZ = (py) => AT.tiles.z - AX_LONG.h / 2000 + py / 1000;
    const tileC = (c, r) => V(imgX(AX.marginPx + (c + 0.5) * AX.tilePx), LY, imgZ((r + 0.5) * AX.tilePx));
    const LPAGE = [];                     // the four pages, each its own body, so they can slide in
    for (let k = 0; k < 4; k++) {
      const gp = group(0, 0, 0);
      const bodyGeo = new T.BoxGeometry(AX_LONG.w / 1000, 0.03, AX.pagePx[1] / 1000);
      mesh(bodyGeo, finish('tiles', 'dark'), 0, -0.016, 0, gp);
      edges(bodyGeo, lineMat('tiles', 0x55607a, 0.6), 0, -0.016, 0, gp);
      mesh(flatGeo(new T.PlaneGeometry(AX_LONG.w / 1000, AX.pagePx[1] / 1000)), pageMat('tiles', sliceTex(0, AX_LONG.w, k * 2048, (k + 1) * 2048)), 0, 0, 0, gp);
      LPAGE.push(gp);
    }
    // page boundaries (dashed), the tile grid, the side margins and the rows left over
    const bndMat = dashMat('tiles', 0xbfc8d8, 0.9, 0.1);
    [2048, 4096, 6144].forEach((py) => staticLine([V(imgX(0) - 0.15, LY + 0.01, imgZ(py)), V(imgX(AX_LONG.w) + 0.15, LY + 0.01, imgZ(py))], bndMat));
    const GRID_ROWS = AX_LONG.rows;
    const gridRowMats = [];
    for (let r = 0; r <= GRID_ROWS; r++) {
      const gm = lineMat('tiles', 0xe6ebf5, 0.75);
      gridRowMats.push(gm);
      staticLine([V(imgX(AX.marginPx), LY + 0.012, imgZ(r * AX.tilePx)), V(imgX(AX.marginPx + 11 * AX.tilePx), LY + 0.012, imgZ(r * AX.tilePx))], gm);
    }
    const gridCols = liveLine(24, lineMat('tiles', 0xe6ebf5, 0.75), true);
    const hatchTex = canvasTex(32, 256, (ctx, w, h) => {
      ctx.fillStyle = 'rgba(8,10,14,0.85)';
      ctx.fillRect(0, 0, w, h);
      ctx.strokeStyle = 'rgba(170,180,200,0.55)';
      ctx.lineWidth = 3;
      for (let y = -w; y < h; y += 10) { ctx.beginPath(); ctx.moveTo(0, y); ctx.lineTo(w, y + w); ctx.stroke(); }
    });
    hatchTex.wrapT = T.RepeatWrapping;
    hatchTex.repeat.set(1, 18);
    const marginMat = reg(new T.MeshBasicMaterial({ map: hatchTex, transparent: true, depthWrite: false, toneMapped: false }), 'tiles');
    const sharedMat = flat('tiles', COL.teal, 0.8);
    [[AX.marginPx / 2, 32], [AX_LONG.w - AX.marginPx / 2, AX_LONG.w - 32]].forEach(([mx, sx]) => {
      mesh(flatGeo(new T.PlaneGeometry(AX.marginPx / 1000, AX_LONG.h / 1000)), marginMat, imgX(mx), LY + 0.006, AT.tiles.z);
      mesh(flatGeo(new T.PlaneGeometry(0.032, AX_LONG.h / 1000)), sharedMat, imgX(sx < 100 ? 16 : AX_LONG.w - 16), LY + 0.008, AT.tiles.z);
    });
    const leftMat = flat('tiles', 0x05070a, 0.8);
    mesh(flatGeo(new T.PlaneGeometry(11 * AX.tilePx / 1000, (AX_LONG.h - GRID_ROWS * AX.tilePx) / 1000)), leftMat, imgX(AX_LONG.w / 2), LY + 0.007, imgZ((AX_LONG.h + GRID_ROWS * AX.tilePx) / 2));
    // a tile that runs across a page boundary (row 4 spans rows 1,904 … 2,380 of the image)
    const crossMat = lineMat('tiles', COL.teal, 1);
    const tileLoop = (c, r, mat, y, grow) => {
      const p = tileC(c, r);
      const h = AX.tilePx / 2000 + (grow || 0);
      return lineLoop(rectPts(p.x - h, p.z - h, p.x + h, p.z + h, y || LY + 0.02), mat);
    };
    tileLoop(5, 4, crossMat, LY + 0.022, 0.01);
    // the page boundary that tile runs across, drawn solid while the tile is followed
    const bndHi = flat('tiles', COL.teal, 0.9);
    mesh(flatGeo(new T.PlaneGeometry(AX_LONG.w / 1000 + 0.3, 0.014)), bndHi, imgX(AX_LONG.w / 2), LY + 0.018, imgZ(2048));
    const crossFill = flat('tiles', COL.teal, 0.55);
    mesh(flatGeo(new T.PlaneGeometry(0.47, 0.47)), crossFill, tileC(5, 4).x, LY + 0.015, tileC(5, 4).z);
    // tile T: the followed tile, framed in gold
    const tGold = lineMat('tileT', COL.gold, 1);
    tileLoop(AX_T[0], AX_T[1], tGold, LY + 0.024, 0.012);
    tileLoop(AX_T[0], AX_T[1], tGold, LY + 0.024, 0.03);
    const tFill = flat('tileT', COL.gold, 0.22);
    mesh(flatGeo(new T.PlaneGeometry(0.47, 0.47)), tFill, tileC(AX_T[0], AX_T[1]).x, LY + 0.016, tileC(AX_T[0], AX_T[1]).z);
    // the screen's verdict on every tile (mint accepted, red rejected), and what the rejected ones hold
    const NT = 11 * GRID_ROWS;
    const verdict = inst(flatGeo(new T.PlaneGeometry(0.44, 0.44)), flat('screen', 0xffffff, 0.42), NT);
    const TILE_KIND = [];
    for (let r = 0; r < GRID_ROWS; r++) for (let c = 0; c < 11; c++) {
      const p = tileC(c, r);
      putInst(verdict, r * 11 + c, p.x, LY + 0.014, p.z, 1, 0, 1, 1);
      TILE_KIND.push(axTileKind(c, r));
    }
    const rsMat = lineMat('screen', COL.red, 1);
    tileLoop(AX_R[0], AX_R[1], rsMat, LY + 0.026, 0.012);
    tileLoop(AX_S[0], AX_S[1], rsMat, LY + 0.026, 0.012);

    // =====================================================================
    // 5. the screening station: the reference on its easel, the stand where a tile is compared
    // =====================================================================
    const EASEL = group(AT.screen.x, 0, AT.screen.z - 2.4);
    [-1, 1].forEach((sx) => {
      mesh(strutGeo(V(sx * 0.75, 0, 0.35), V(sx * 0.5, 3.1, -0.2), 0.045), finish('screen', 'steel'), 0, 0, 0, EASEL);
      mesh(new T.CylinderGeometry(0.09, 0.1, 0.05, 16), finish('screen', 'dark'), sx * 0.75, 0.025, 0.35, EASEL);
    });
    mesh(strutGeo(V(0, 0, -1.0), V(0, 2.9, -0.24), 0.04), finish('screen', 'steel'), 0, 0, 0, EASEL);
    mesh(roundBoxGeo(1.9, 0.08, 0.28, 0.04), finish('screen', 'graphite'), 0, 0.86, 0.12, EASEL);
    const REFP = group(0, 0.9 + PH / 2, 0.05, EASEL);
    REFP.rotation.x = -0.16;
    const refGeo = new T.BoxGeometry(PW, PH, 0.02);
    mesh(refGeo, finish('screen', 'dark'), 0, 0, -0.012, REFP);
    mesh(new T.PlaneGeometry(PW, PH), pageMat('screen', TEX_REF), 0, 0, 0.001, REFP);
    lineLoop([V(-PW / 2, -PH / 2, 0.004), V(PW / 2, -PH / 2, 0.004), V(PW / 2, PH / 2, 0.004), V(-PW / 2, PH / 2, 0.004)], lineMat('screen', COL.sky, 1), REFP);
    mesh(roundBoxGeo(0.5, 0.08, 0.12, 0.03), finish('screen', 'graphite'), 0, PH / 2 + 0.03, 0.02, REFP);
    // the template's place in the middle of the reference page
    const tmplHome = lineLoop([V(-0.238, -0.238, 0.006), V(0.238, -0.238, 0.006), V(0.238, 0.238, 0.006), V(-0.238, 0.238, 0.006)], lineMat('screen', COL.sky, 1), REFP);
    // the stand
    const STAND = V(AT.screen.x, 0, AT.screen.z + 2.2);
    const SY = 1.56;
    mesh(roundBoxGeo(1.5, 0.12, 1.5, 0.12), finish('screen', 'granite'), STAND.x, 0.06, STAND.z);
    mesh(strutGeo(V(STAND.x, 0.12, STAND.z), V(STAND.x, 1.46, STAND.z), 0.1), finish('screen', 'steel'), 0, 0, 0);
    mesh(torusGeo(0.14, 0.035, V(STAND.x, 0.9, STAND.z)), finish('screen', 'steel'), 0, 0, 0);
    const standTop = roundBoxGeo(2.2, 0.1, 2.2, 0.1);
    mesh(standTop, finish('screen', 'ceramic'), STAND.x, 1.51, STAND.z);
    edges(standTop, lineMat('screen', 0x0b0d10, 0.4), STAND.x, 1.51, STAND.z, null, 25);
    const ledOk = basic('screen', { color: COL.mint });
    const ledBad = basic('screen', { color: COL.red });
    mesh(roundBoxGeo(0.16, 0.06, 0.04, 0.02), ledOk, STAND.x - 0.2, 1.51, STAND.z + 1.11);
    mesh(roundBoxGeo(0.16, 0.06, 0.04, 0.02), ledBad, STAND.x + 0.2, 1.51, STAND.z + 1.11);
    blobShadow('screen', STAND.x, 0, STAND.z, 1.2);
    blobShadow('screen', AT.screen.x, 0, AT.screen.z - 2.5, 1.2);
    // tile T and tile S on the stand, magnified (1.6 units for 476 px), with the call-out from the grid
    const ZT = 1.6;
    const zMatT = pageMat('zoomT', TEX_T);
    const zMatS = pageMat('zoomT', TEX_S);
    mesh(flatGeo(new T.PlaneGeometry(ZT, ZT)), zMatT, STAND.x, SY + 0.004, STAND.z);
    mesh(flatGeo(new T.PlaneGeometry(ZT, ZT)), zMatS, STAND.x, SY + 0.005, STAND.z);
    const zFrame = lineMat('zoomT', COL.gold, 1);
    lineLoop(rectPts(STAND.x - ZT / 2 - 0.02, STAND.z - ZT / 2 - 0.02, STAND.x + ZT / 2 + 0.02, STAND.z + ZT / 2 + 0.02, SY + 0.012), zFrame);
    const sFrame = lineMat('zoomT', COL.red, 1);
    lineLoop(rectPts(STAND.x - ZT / 2 - 0.05, STAND.z - ZT / 2 - 0.05, STAND.x + ZT / 2 + 0.05, STAND.z + ZT / 2 + 0.05, SY + 0.013), sFrame);
    callout('zoomT', tileC(AX_T[0], AX_T[1]).clone().setY(LY + 0.03), V(STAND.x, SY + 0.05, STAND.z), ZT, 0.1, 0.3);
    // four quadrant panels over the tile on the stand
    const quadMats = [0, 1, 2, 3].map(() => flat('screen', COL.mint, 0.32));
    const QD = [[-1, -1], [1, -1], [-1, 1], [1, 1]];
    QD.forEach(([qx, qz], k) => mesh(flatGeo(new T.PlaneGeometry(ZT / 2 - 0.03, ZT / 2 - 0.03)), quadMats[k], STAND.x + qx * ZT / 4, SY + 0.03, STAND.z + qz * ZT / 4));
    const quadLine = lineMat('screen', 0xe8eef8, 0.85);
    staticSegs([V(STAND.x, SY + 0.035, STAND.z - ZT / 2), V(STAND.x, SY + 0.035, STAND.z + ZT / 2), V(STAND.x - ZT / 2, SY + 0.035, STAND.z), V(STAND.x + ZT / 2, SY + 0.035, STAND.z)], quadLine);
    // the template: lifted from the reference page, it slides over the tile (holes add sky light)
    const tmplMat = reg(new T.MeshBasicMaterial({ map: TEX_REFTILE, color: COL.sky, transparent: true, opacity: 0.9, blending: T.AdditiveBlending, depthWrite: false, toneMapped: false }), 'screen');
    const TMPL = group(0, 0, 0);
    mesh(new T.PlaneGeometry(1, 1), tmplMat, 0, 0, 0, TMPL);
    lineLoop([V(-0.5, -0.5, 0.002), V(0.5, -0.5, 0.002), V(0.5, 0.5, 0.002), V(-0.5, 0.5, 0.002)], lineMat('screen', COL.sky, 1), TMPL);
    const tmplArrow = arrowSet(1, flat('screen', COL.sky), 0.05, 0.16);
    // where the template starts and lands (world points)
    REFP.updateMatrixWorld(true);
    const TMPL_FROM = REFP.localToWorld(V(0, 0, 0.03));
    const TMPL_SHIFT = [0.21, -0.14];     // the drawn shift on the stand (illustrative)
    // the seeds: the reference's hole centres moved by the shift, dropped onto tile T
    const tb = axTileBox(AX_T[0], AX_T[1]);
    const SEEDS = [];
    for (let j = Math.floor(tb[1] / HOLE_PITCH); (j + 0.5) * HOLE_PITCH < tb[3]; j++) {
      for (let i = Math.floor(tb[0] / HOLE_PITCH); (i + 0.5) * HOLE_PITCH < tb[2]; i++) {
        const x = (i + 0.5) * HOLE_PITCH;
        const y = (j + 0.5) * HOLE_PITCH;
        if (x < tb[0] || y < tb[1]) continue;
        SEEDS.push([STAND.x - ZT / 2 + (x - tb[0]) / AX.tilePx * ZT, STAND.z - ZT / 2 + (y - tb[1]) / AX.tilePx * ZT]);
      }
    }
    const seedDots = inst(new T.SphereGeometry(0.025, 10, 8), basic('screen', { color: COL.sky }), SEEDS.length);
    // opening A: the seed nearest the tile's middle
    let seedA = 0;
    SEEDS.forEach((s, k) => { if (Math.hypot(s[0] - STAND.x, s[1] - STAND.z) < Math.hypot(SEEDS[seedA][0] - STAND.x, SEEDS[seedA][1] - STAND.z)) seedA = k; });
    const seedRing = staticLine(circlePts(0.06, 24), lineMat('screen', COL.gold, 1));
    seedRing.position.set(SEEDS[seedA][0], SY + 0.05, SEEDS[seedA][1]);

    // =====================================================================
    // 6. the rail: tile T's copies go from the stand to every pedestal; values go on to the bins
    // =====================================================================
    const RLY = 0.55;                     // rail height
    const RZ = -5.4;                      // the rail along the bench
    const spur = [V(STAND.x + 1.15, SY - 0.06, STAND.z), V(STAND.x + 2.2, 0.9, STAND.z), V(STAND.x + 2.6, RLY, STAND.z - 1.2), V(STAND.x + 2.6, RLY, RZ)];
    const railMain = [V(PED.raw - 2.4, RLY, RZ), V(AT.bins.x - 3.4, RLY, RZ)];
    [-0.13, 0.13].forEach((o) => {
      mesh(pipeGeo(railMain.map((p) => p.clone().add(V(0, 0, o))), 0.05), finish('rail', 'steel'), 0, 0, 0);
      mesh(tubeGeo(spur.map((p) => p.clone().add(V(o, 0, 0))), 0.05, 60), finish('rail', 'steel'), 0, 0, 0);
    });
    mesh(new T.BoxGeometry(railMain[1].x - railMain[0].x, 0.04, 0.22), finish('rail', 'graphite'), (railMain[0].x + railMain[1].x) / 2, RLY - 0.02, RZ);
    for (let x = railMain[0].x + 0.4; x < railMain[1].x; x += 3.5) {
      mesh(strutGeo(V(x, 0, RZ), V(x, RLY - 0.04, RZ), 0.04), finish('rail', 'steel'), 0, 0, 0);
      mesh(roundBoxGeo(0.36, 0.04, 0.36, 0.06), finish('rail', 'dark'), x, 0.02, RZ);
      mesh(new T.BoxGeometry(0.06, 0.06, 0.4), finish('rail', 'graphite'), x, RLY - 0.05, RZ);
    }
    // a stop at every pedestal
    Object.keys(PED).forEach((k) => {
      mesh(roundBoxGeo(0.5, 0.22, 0.12, 0.03), finish('rail', 'steel'), PED[k], RLY + 0.08, RZ - 0.2);
      ledDot('rail', COL.mint, PED[k] + 0.15, RLY + 0.14, RZ - 0.13, null, 0.04);
    });
    // tile T's copies on the rail (their texture is tile T)
    const railTileMat = pageMat('rail', TEX_T);
    const railTiles = inst(new T.BoxGeometry(0.42, 0.03, 0.42), railTileMat, 6);
    const railPath = pathOf(spur.concat([V(STAND.x + 2.6, RLY, RZ)]), false);
    // the whole path of tile T, for the opening chapter (gold dashes) and the tile that travels it
    const PATH_PTS = [V(AT.scan.x + laneX(0), MY + 0.3, AT.scan.z - 1.5), V(AT.raw0.x - 2.6, 1.4, AT.raw0.z), V(AT.merge.x - 2.0, 1.3, AT.merge.z), V(tileC(AX_T[0], AX_T[1]).x, 1.1, tileC(AX_T[0], AX_T[1]).z),
      V(STAND.x, SY + 0.4, STAND.z), V(STAND.x + 2.6, 0.9, STAND.z - 1.5), V(STAND.x + 2.6, RLY + 0.3, RZ), V(AT.bins.x - 3.4, RLY + 0.3, RZ), V(AT.bins.x, 1.6, AT.bins.z)];
    const tourPath = pathOf(PATH_PTS);
    const pathLine = staticLine(Array.from({ length: 161 }, (_, i) => tourPath.at(i / 160)), dashMat('path', COL.gold, 0.9, 0.25));
    pathLine.computeLineDistances();
    const traveller = mesh(new T.BoxGeometry(0.5, 0.04, 0.5), pageMat('path', TEX_T), 0, 0, 0);
    const travFrame = lineLoop(rectPts(-0.27, -0.27, 0.27, 0.27, 0.03), lineMat('path', COL.gold, 1), traveller);

    // =====================================================================
    // 7. the bin plate: one segment's tile values, the bins over them, the files written
    // =====================================================================
    standTray('bins', AT.bins, 6.4, 10.6, RY);
    const BPY = RY + 0.08;
    const BROWS = 20;
    const BP = 0.46;                      // tile pitch on the plate
    const binC = (c, r) => V(AT.bins.x + (c - 5) * BP, BPY, AT.bins.z + (r - (BROWS - 1) / 2) * BP);
    const binPlate = roundBoxGeo(5.5, 0.06, 9.7, 0.08);
    mesh(binPlate, finish('bins', 'dark'), AT.bins.x, BPY - 0.02, AT.bins.z);
    edges(binPlate, lineMat('bins', 0x55607a, 0.6), AT.bins.x, BPY - 0.02, AT.bins.z, null, 25);
    const sockets = inst(flatGeo(new T.PlaneGeometry(0.4, 0.4)), flat('bins', 0x232833), 11 * BROWS);
    const cols = inst(new T.BoxGeometry(0.38, 1, 0.38).translate(0, 0.5, 0), solid('bins', 0xffffff, { roughness: 0.4, metalness: 0.1 }), 11 * BROWS);
    const BIN_KIND = [];
    for (let r = 0; r < BROWS; r++) for (let c = 0; c < 11; c++) {
      const p = binC(c, r);
      putInst(sockets, r * 11 + c, p.x, BPY + 0.012, p.z, 1, 0, 1, 1);
      BIN_KIND.push(r < GRID_ROWS ? axTileKind(c, r) : 'holes');
    }
    // the bin frames: 10 tile rows by the whole stripe
    const BIN_FRAMES = [];
    for (let k = 0; k < 2; k++) {
      const f = group(AT.bins.x, 0, AT.bins.z + (k - 0.5) * 10 * BP);
      const fg = frameGeo(11 * BP + 0.12, 10 * BP + 0.08, 0.06, 0.1);
      mesh(fg, finish('bins', 'steel'), 0, 0, 0, f);
      BIN_FRAMES.push(f);
    }
    const binBlockMat = glass('bins', COL.violet, 0.45);
    const binBlocks = [0, 1].map((k) => {
      const bg = new T.BoxGeometry(11 * BP, 0.12, 10 * BP - 0.06);
      const m = mesh(bg, binBlockMat, AT.bins.x, 2, AT.bins.z + (k - 0.5) * 10 * BP);
      edges(bg, lineMat('bins', 0xd8d2ff, 0.9), 0, 0, 0, m);
      return m;
    });
    // the method tabs: which method's values the plate shows
    const tabMats = [];
    AX_METHODS.forEach((name, k) => {
      const tm = basic('bins', { map: textTex(name, null, '#A99BFF') });
      tabMats.push(tm);
      const m = mesh(new T.PlaneGeometry(1.0, 0.5), tm, AT.bins.x - 3.75, RY + 0.35, AT.bins.z - 3.6 + k * 1.2);
      m.rotation.x = -Math.PI / 2;
      m.rotation.z = Math.PI / 2;
    });
    mesh(roundBoxGeo(0.7, 0.08, 8.6, 0.06), finish('bins', 'graphite'), AT.bins.x - 3.75, RY + 0.28, AT.bins.z);
    mesh(strutGeo(V(AT.bins.x - 3.75, 0, AT.bins.z - 3.9), V(AT.bins.x - 3.75, RY + 0.24, AT.bins.z - 3.9), 0.05), finish('bins', 'steel'), 0, 0, 0);
    mesh(strutGeo(V(AT.bins.x - 3.75, 0, AT.bins.z + 3.9), V(AT.bins.x - 3.75, RY + 0.24, AT.bins.z + 3.9), 0.05), finish('bins', 'steel'), 0, 0, 0);
    // the files written for the segment
    const OUT = group(AT.bins.x + 4.3, 0, AT.bins.z + 1.6);
    mesh(strutGeo(V(0, 0, 0), V(0, 1.6, 0), 0.05), finish('bins', 'steel'), 0, 0, 0, OUT);
    mesh(new T.CylinderGeometry(0.26, 0.3, 0.06, 20), finish('bins', 'graphite'), 0, 0.03, 0, OUT);
    const outMats = [basic('bins', { map: textTex('1_1.npz', 'bin · tile 값', '#A99BFF') }), basic('bins', { map: textTex('stripes.json', '설정 · segment 목록', '#A99BFF') })];
    outMats.forEach((om, k) => {
      const m = mesh(new T.PlaneGeometry(1.3, 0.65), om, 0, 1.9 - k * 0.8, 0.05, OUT);
      m.rotation.y = -0.5;
    });
    mesh(new T.BoxGeometry(0.06, 1.5, 0.06), finish('bins', 'graphite'), 0, 1.55, 0, OUT);
    const outLine = liveLine(2, dashMat('bins', COL.violet, 0.9, 0.1));
    blobShadow('bins', OUT.position.x, 0, OUT.position.z, 0.8);
