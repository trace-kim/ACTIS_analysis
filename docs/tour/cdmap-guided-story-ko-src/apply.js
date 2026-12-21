    // =====================================================================
    // apply.js: writes S into the meshes, every frame after the director. E is an eased copy of S, so parts
    // travel between beats. Patches are rebuilt only when what they show has changed (P.key).
    // LIVE holds values computed here for the labels and close-ups (HOOK.live in views.js).
    // =====================================================================
    const E = Object.assign({}, DEF);
    const RATE = { lanes: 4, share: 4, arrows: 4, s2: 4, s2rot: 4, s2off: 4, stackN: 4, files: 4, pageUp: 4, hdr: 4, ghost: 3,
      mLine: 3, band: 5, give: 5, seamOn: 5, mEdge: 5, corr: 4, blocks: 4, lstack: 3, grid: 3, margin: 5, cross: 6, leftover: 5,
      tmpl: 3, tAlign: 4, tmplOn: 5, tArrow: 6, quad: 5, showS: 6, seeds: 4, lat: 4, jump: 6, rawFlat: 3, rawSplit: 4, lamp: 4,
      fDisc: 5, fBg: 5, fCaps: 5, fSig: 3, fBad: 5, fLed: 6, cDark: 5, cBright: 5, cHalf: 5, cRays: 5, cCross: 5, cPoly: 5, cSig: 3, cLong: 5, cCut: 4,
      pWin: 5, pLevels: 5, pW: 4, pFail: 8, pPitch: 3, tY: 3, tNb: 4, tStep: 6, tGaps: 4, hSpec: 4, hSign: 4, hEnv: 4, hD: 5, hProbe: 5,
      hPass: 5, hFund: 8, hRing: 5, bGrid: 3, bFrame: 3, bReject: 4, bMean: 3, bOut: 4 };
    const LIVE = { rawMean: 0, fluxSum: 0, bgDN: 0, conD: 0, cross0: 0, poolA: 0, poolOk: 1, fitD: 0, fitStep: 6, hD: AX.holePx, xTop: 1, binMean: [0, 0] };
    const setK = (m, k) => { m.userData.k = clamp(k, 0, 1); };
    const cLo = new T.Color(0x2b313c);
    const cHi = new T.Color(0xeef2f8);
    const cSlate = new T.Color(COL.slate);
    const cViolet = new T.Color(COL.violet);
    const cVioletLo = new T.Color(0x4b3f9a);
    const cVioletHi = new T.Color(0xdcd6ff);
    const cMint = new T.Color(COL.mint);
    const cRed = new T.Color(COL.red);
    const cGold = new T.Color(COL.gold);
    const greyOf = (dn, out) => out.copy(cLo).lerp(cHi, clamp((dn - AX.dark) / AX.span, 0, 1));
    const hide = (m, i) => putInst(m, i, 0, -50, 0, 0.0001, 0, 0.0001, 0.0001);
    // rebuild a patch's bars when its key changes: h(i, j) its height, c(i, j, colour) its colour
    const patchSet = (P, key, h, c) => {
      if (P.key === key) return false;
      P.key = key;
      for (let j = 0; j < NP; j++) for (let i = 0; i < NP; i++) {
        const k = j * NP + i;
        putInst(P.m, k, P.left + (i + 0.5) * PXU, PY, P.top + (j + 0.5) * PXU, 1, 0, 1, Math.max(0.005, h(i, j)));
        P.m.setColorAt(k, c(i, j, tmpC));
      }
      P.m.instanceColor.needsUpdate = true;
      return true;
    };
    // the patch at rest: one table of DN, reused by the stations that do not change it
    const DN0 = new Float32Array(NP * NP);
    for (let j = 0; j < NP; j++) for (let i = 0; i < NP; i++) DN0[j * NP + i] = axDN(i, j, AX.blurPx);
    let rawMean0 = 0;
    DN0.forEach((v) => { rawMean0 += v; });
    rawMean0 /= DN0.length;
    const median = (a) => { const s = a.slice().sort((x, y) => x - y); return s[Math.floor(s.length / 2)]; };
    // the template over A (fit): a single blurred opening of diameter d, moved by (dx, dy) px, with a gain
    const fitParams = (p) => ({ d: AX.holePx * (0.8 + 0.2 * p), dx: 0.7 * (1 - p), dy: -0.5 * (1 - p), gain: 0.8 + 0.2 * p });
    let fitKey = '';
    let envKey = '';
    let conKey = '';
    let verdictKey = '';
    let colsKey = '';
    let stackKeyN = -1;
    const CROSS = new Float32Array(AX.rays);
    const TMPL_STAND = V(STAND.x, SY + 0.06, STAND.z);
    const A0 = [-(tb[0] % HOLE_PITCH) / AX.tilePx * ZT, -(tb[1] % HOLE_PITCH) / AX.tilePx * ZT];
    const PITCH_ON_STAND = HOLE_PITCH / AX.tilePx * ZT;

    function apply(dt, all) {
      follow(E, RATE, dt, all);
      const t = g.time;

      // ---------------- the scan station ----------------
      FOV.position.z = -2.4 + 4.8 * S.fovZ;
      for (let i = 0; i < 8; i++) setK(laneMats[i], clamp(E.lanes * 8 - i + 1, 0, 1) * (S.laneHi >= 0 && i !== S.laneHi ? 0.25 : 1));
      setK(shareMat, E.share);
      setK(scanArrows.shaft.material, E.arrows);
      for (let i = 0; i < 8; i++) {
        const u = (t * 0.35 + i * 0.13) % 1;
        const down = i % 2 === 0;
        putArrow(scanArrows, i, laneX(i), MY + 0.03, down ? -2.3 + 3.6 * u : 2.3 - 3.6 * u, 0, down ? 0.9 : -0.9);
      }
      doneArrows(scanArrows);
      S2.position.y = MY + 0.06 + 1.0 * E.s2;
      S2.position.z = 0.9 * E.s2off;
      S2.rotation.x = Math.PI * E.s2rot;
      const s2k = clamp(E.s2 * 4, 0, 1);
      setK(s2Mat, s2k);
      setK(s2Arrow.shaft.material, s2k);
      S2.children[1].material.userData.k = s2k;
      if (all) { putArrow(s2Arrow, 0, 0, 0.02, 1.4, 0, -2.4); doneArrows(s2Arrow); }
      // the stacks grow with the pages written
      const n = Math.round(NSHEET * E.stackN);
      if (n !== stackKeyN || all) {
        stackKeyN = n;
        for (let b = 0; b < 4; b++) for (let k = 0; k < NSHEET; k++) {
          const i = b * NSHEET + k;
          if (k < n) { putInst(sheets, i, stackX(b), RY + 0.06 + k * SHEET_DY, AT.raw0.z, 1, 0, 1, 1); putInst(sheetEdge, i, stackX(b), RY + 0.067 + k * SHEET_DY, AT.raw0.z, 1, 0, 1, 1); }
          else { hide(sheets, i); hide(sheetEdge, i); }
        }
      }
      for (let b = 0; b < 4; b++) {
        const top = stackTops[b];
        top.position.set(stackX(b), RY + 0.06 + n * SHEET_DY, AT.raw0.z);
        top.rotation.x = 0;
        setK(top.material, n > 0 ? 1 : 0);
        setK(fileTiles[b].material, E.files);
      }
      if (E.pageUp > 0.001) {
        const top = stackTops[0];
        // the page lifts off board 1's stack and turns its face toward the viewer
        top.position.y += 1.1 * E.pageUp;
        top.position.z += 0.5 * E.pageUp;
        top.rotation.x = 0.8 * E.pageUp;
      }
      setK(hdrMat, E.hdr);
      setK(ghostMat, E.ghost);
      mats.forEach((m) => { if (m.userData.grp === 'ghost' && m !== ghostMat) m.userData.k = E.ghost; });

      // ---------------- the merge station ----------------
      for (let b = 0; b < 4; b++) {
        const gp = MPAGE[b];
        const from = V(stackX(b), RY + 0.07 + NSHEET * SHEET_DY, AT.raw0.z);
        const mid = V(joinX(b) + (b - 1.5) * 0.34, MY2 + b * 0.002, AT.merge.z);
        const end = V(joinX(b), MY2 + b * 0.002, AT.merge.z);
        if (E.mLine <= 1) {
          const u = ease(clamp(E.mLine, 0, 1));
          gp.position.lerpVectors(from, mid, u);
          gp.position.y += 0.9 * Math.sin(Math.PI * u);
        } else gp.position.lerpVectors(mid, end, ease(clamp(E.mLine - 1, 0, 1)));
        gp.visible = E.mLine > 0.01;
      }
      setK(bandMat, E.band);
      setK(giveMat, 0.85 * E.give);
      setK(seamMat, E.seamOn);
      setK(mergedEdge, E.mEdge);
      for (let i = 0; i < CORR.length; i++) {
        if (E.corr < 0.01) { hide(corrBars, i); continue; }
        putInst(corrBars, i, seamX[0] - 1.4 + i * 0.255, RY + 0.11, AT.merge.z - 1.75, 1, 0, 1, Math.max(0.02, 1.2 * CORR[i] * E.corr));
        corrBars.setColorAt(i, CORR[i] > 0.5 ? cMint : cSlate);
      }
      corrBars.instanceColor.needsUpdate = true;
      for (let i = 0; i < 5; i++) {
        if (E.blocks < 0.02) { hide(blocks, i); continue; }
        const p = cablePath.at((t * 0.22 + i / 5) % 1, tmpV);
        putInst(blocks, i, p.x, p.y + 0.09, p.z, E.blocks, 0, E.blocks, E.blocks);
      }
      fanBlades.forEach((bl, k) => { bl.rotation.y = t * (2 + 6 * E.blocks) * (k ? -1 : 1); });

      // ---------------- the tiles station ----------------
      for (let k = 0; k < 4; k++) {
        const u = clamp(E.lstack - k, 0, 1);
        LPAGE[k].position.set(AT.tiles.x - 6.5 * (1 - ease(u)), LY + 0.6 * (1 - u), imgZ((k + 0.5) * 2048));
        LPAGE[k].visible = u > 0.01;
      }
      for (let r = 0; r <= GRID_ROWS; r++) setK(gridRowMats[r], clamp(E.grid * (GRID_ROWS + 2) - r, 0, 1));
      const gz = imgZ(clamp(E.grid * (GRID_ROWS + 2) / (GRID_ROWS + 1), 0, 1) * GRID_ROWS * AX.tilePx);
      const gpts = [];
      for (let c = 0; c <= 11; c++) { const x = imgX(AX.marginPx + c * AX.tilePx); gpts.push(V(x, LY + 0.012, imgZ(0)), V(x, LY + 0.012, gz)); }
      setPts(gridCols, gpts);
      setK(gridCols.material, E.grid > 0.01 ? 1 : 0);
      setK(marginMat, E.margin);
      setK(sharedMat, E.margin);
      setK(crossMat, E.cross);
      setK(crossFill, 0.85 * E.cross);
      setK(bndHi, E.cross);
      // tile T steps back while the tile across the boundary is followed
      setK(tFill, 1 - E.cross);
      setK(tGold, 1 - 0.85 * E.cross);
      setK(leftMat, E.leftover);
      const vk = S.smap + '|' + (all ? 1 : 0);
      if (vk !== verdictKey) {
        verdictKey = vk;
        for (let i = 0; i < NT; i++) {
          const p = tileC(i % 11, Math.floor(i / 11));
          const holes = TILE_KIND[i] === 'holes';
          if (S.smap === 0 || (S.smap === 1 && holes)) { hide(verdict, i); continue; }
          putInst(verdict, i, p.x, LY + 0.014, p.z, 1, 0, 1, 1);
          verdict.setColorAt(i, holes ? cMint : cRed);
        }
        verdict.instanceColor.needsUpdate = true;
      }
      setK(rsMat, E.rs);

      // ---------------- the screening station ----------------
      const u = ease(clamp(E.tmpl, 0, 1));
      const offX = A0[0] + (1 - E.tAlign) * TMPL_SHIFT[0] + E.jump * PITCH_ON_STAND;
      const offZ = A0[1] + (1 - E.tAlign) * TMPL_SHIFT[1];
      const land = V(TMPL_STAND.x + offX, TMPL_STAND.y, TMPL_STAND.z + offZ);
      TMPL.position.lerpVectors(TMPL_FROM, land, u);
      TMPL.position.y += 1.2 * Math.sin(Math.PI * u) + 0.4 * clamp(E.tmpl / 0.12, 0, 1) * (1 - u);
      TMPL.position.z += 0.35 * clamp(E.tmpl / 0.12, 0, 1) * (1 - u);
      TMPL.rotation.x = lerp(-0.16, -Math.PI / 2, u);
      const sc = lerp(AX.tilePx / 1000, ZT, u);
      TMPL.scale.set(sc, sc, sc);
      setK(tmplMat, E.tmplOn);
      setK(TMPL.children[1].material, E.tmplOn);
      setK(tmplArrow.shaft.material, E.tArrow);
      putArrow(tmplArrow, 0, TMPL_STAND.x + A0[0] + TMPL_SHIFT[0], SY + 0.1, TMPL_STAND.z + A0[1] + TMPL_SHIFT[1], -TMPL_SHIFT[0], -TMPL_SHIFT[1]);
      doneArrows(tmplArrow);
      const QV = S.showS ? [0.91, 0.9, 0.08, 0.89] : [0.93, 0.91, 0.94, 0.92];
      quadMats.forEach((qm, k) => { setK(qm, E.quad); qm.color.copy(QV[k] >= AX.minCorr ? cMint : cRed); });
      setK(quadLine, E.quad);
      setK(zMatT, 1 - E.showS);
      setK(zFrame, 1 - E.showS);
      setK(zMatS, E.showS);
      setK(sFrame, E.showS);
      for (let i = 0; i < SEEDS.length; i++) {
        if (E.seeds < 0.01) { hide(seedDots, i); continue; }
        const drop = 0.9 * (1 - ease(clamp(E.seeds * 1.3 - (i % 12) * 0.02, 0, 1)));
        putInst(seedDots, i, SEEDS[i][0], SY + 0.045 + drop, SEEDS[i][1], 1, 0, 1, 1);
      }
      setK(seedRing.material, E.seeds);
      setK(ledOk, S.led > 0 ? 1 : 0.15);
      setK(ledBad, S.led < 0 ? 1 : 0.15);
      // the lattice dive on the reference page
      const isl = clamp(2 - E.lat, 0, 1) * clamp(E.lat, 0, 1);
      for (let k = 0; k < LAT.length; k++) {
        if (E.lat < 0.01) { hide(latIsl, k); hide(latDots, k); continue; }
        putInst(latIsl, k, LAT[k][0], 0.001, LAT[k][1], Math.max(0.0001, isl), 0, Math.max(0.0001, isl), 1);
        const dk = clamp(E.lat - 1, 0, 1);
        putInst(latDots, k, LAT[k][0], 0.003, LAT[k][1], Math.max(0.0001, dk), 0, Math.max(0.0001, dk), Math.max(0.0001, dk));
      }
      const ba = clamp(E.lat - 2, 0, 1);
      const pm = HOLE_PITCH / 1000;
      putArrow(latArrows, 0, LAT[latMid][0], 0.004, LAT[latMid][1], pm * ba, 0);
      putArrow(latArrows, 1, LAT[latMid][0], 0.004, LAT[latMid][1], 0, pm * ba);
      doneArrows(latArrows);
      setK(latArrows.shaft.material, ba);
      setK(latShapeMat, clamp(E.lat - 3, 0, 1));

      // ---------------- the rail ----------------
      const junction = V(STAND.x + 2.6, RLY + 0.06, RZ);
      const stops = [PED.raw, PED.flux, PED.contour, PED.pooled, PED.fit, PED.harm];
      [railTiles, railRefs].forEach((set, si) => {
        const on = S.railT >= 0 && S.railAll && (si === 1 ? S.railRef : !S.railRef);
        for (let k = 0; k < 6; k++) {
          if (!on) { hide(set, k); continue; }
          let p;
          if (S.railT < 0.3) p = railPath.at(S.railT / 0.3, tmpV).clone().add(V(0, 0.08, 0));
          else p = V(lerp(junction.x, stops[k], ease((S.railT - 0.3) / 0.7)), RLY + 0.08, RZ);
          putInst(set, k, p.x, p.y, p.z, 1, 0, 1, 1);
        }
      });
      traveller.visible = S.travel >= 0;
      if (S.travel >= 0) { traveller.position.copy(tourPath.at(S.travel, tmpV)); traveller.position.y += 0.05; }
      setK(pathLine.material, E.pathOn);
      setK(traveller.material, 1);
      setK(travFrame.material, 1);

      // ---------------- raw ----------------
      const gainR = E.lamp;
      let meanR = 0;
      for (let k = 0; k < DN0.length; k++) meanR += AX.dark + (DN0[k] - AX.dark) * gainR;
      meanR /= DN0.length;
      LIVE.rawMean = meanR;
      patchSet(P_RAW, [E.rawFlat.toFixed(3), gainR.toFixed(3), E.rawSplit.toFixed(2)].join(), (i, j) => {
        const dn = AX.dark + (DN0[j * NP + i] - AX.dark) * gainR;
        return dnH(lerp(dn, meanR, ease(E.rawFlat)));
      }, (i, j, c) => {
        const v = (DN0[j * NP + i] - AX.dark) / AX.span;
        greyOf(AX.dark + (DN0[j * NP + i] - AX.dark) * gainR, c);
        if (E.rawSplit > 0 && v < 0.5) c.lerp(cSlate, 0.7 * E.rawSplit);
        return c;
      });
      lid.position.y = PY + dnH(meanR) + 0.012;
      setK(lampFace, 0.25 + 0.75 * gainR);
      setK(lampBeam, gainR - 0.2);

      // ---------------- flux ----------------
      const fs = E.fSig;
      const fluxDN = (i, j) => axDN(i, j, fs);
      const ringV = [];
      for (let j = 10; j < 25; j++) for (let i = 10; i < 25; i++) {
        const r = Math.hypot(i + 0.5 - AX.seedA[0], j + 0.5 - AX.seedA[1]);
        if (r >= 0.48 * AX.pitchPx && r <= 0.64 * AX.pitchPx) ringV.push(fluxDN(i, j));
      }
      const bgDN = median(ringV);
      LIVE.bgDN = bgDN;
      const bgY = PY + dnH(bgDN);
      bgPlane.position.y = bgY + 0.004;
      bgRing.position.y = bgY + 0.008;
      setK(bgPlaneMat, 0.9 * E.fBg);
      setK(bgRingMat, E.fBg);
      setK(fluxCol, E.fDisc);
      setK(fluxRim, E.fDisc);
      fluxRimLo.position.y = bgY + 0.01;
      // pixels beyond the background ring take no part in flux: they sink as the disc appears
      const fluxOut = (i, j) => Math.hypot(i + 0.5 - AX.seedA[0], j + 0.5 - AX.seedA[1]) > 0.64 * AX.pitchPx;
      patchSet(P_FLUX, fs.toFixed(3) + '|' + E.fDisc.toFixed(2), (i, j) => dnH(fluxDN(i, j)) * (fluxOut(i, j) ? 1 - 0.75 * E.fDisc : 1), (i, j, c) => {
        greyOf(fluxDN(i, j), c);
        if (fluxOut(i, j)) c.multiplyScalar(1 - 0.45 * E.fDisc);
        return c;
      });
      let sum = 0;
      let ci = 0;
      for (let j = 13; j < 22; j++) for (let i = 13; i < 22; i++, ci++) {
        const r = Math.hypot(i + 0.5 - AX.seedA[0], j + 0.5 - AX.seedA[1]);
        const w = clamp(AX.pitchPx / 2 + 0.5 - r, 0, 1);
        const dn = fluxDN(i, j);
        const base = E.fBg > 0.5 ? bgDN : AX.dark * 0;
        const h = dnH(dn) - dnH(base);
        sum += w * (dn - bgDN);
        if (w <= 0 || h <= 0.003 || E.fCaps < 0.01) { hide(fluxCaps, ci); continue; }
        putInst(fluxCaps, ci, P_FLUX.left + (i + 0.5) * PXU, PY + dnH(base), P_FLUX.top + (j + 0.5) * PXU, 1.02, 0, 1.02, h + 0.003);
        fluxCaps.setColorAt(ci, tmpC.copy(cVioletLo).lerp(cViolet, w));
      }
      fluxCaps.instanceColor.needsUpdate = true;
      setK(fluxCaps.material, E.fCaps);
      LIVE.fluxSum = sum;
      setK(fluxBadMat, E.fBad);
      setK(fLedOk, E.fLed > 0.5 ? 1 : 0.15);
      setK(fLedBad, E.fBad > 0.5 ? 1 : 0.15);

      // ---------------- contour ----------------
      const cs = E.cSig;
      const conDN = (i, j) => axDN(i, j, cs);
      const topDN = AX.dark + AX.span * axLight(AX.seedA[0], AX.seedA[1], cs);
      const halfDN = (AX.dark + topDN) / 2;
      // once the rays are cast, the bars are cut at the half level so the rays and crossings show from above
      const cutH = dnH(halfDN);
      patchSet(P_CON, cs.toFixed(3) + '|' + E.cCut.toFixed(2), (i, j) => {
        const h = dnH(conDN(i, j));
        return h > cutH ? lerp(h, cutH, E.cCut) : h;
      }, (i, j, c) => {
        greyOf(conDN(i, j), c);
        if (dnH(conDN(i, j)) > cutH) c.multiplyScalar(1 - 0.55 * E.cCut);
        return c;
      });
      darkPl.position.y = PY + dnH(AX.dark) + 0.01;
      brightPl.position.y = PY + dnH(topDN) + 0.004;
      halfPl.position.y = PY + dnH(halfDN);
      halfRim.position.set(CA.x, halfPl.position.y, CA.z);
      setK(conDark, 0.9 * E.cDark);
      setK(conBright, E.cBright * (1 - E.cCut));
      setK(conHalf, E.cHalf);
      setK(halfRim.material, E.cHalf);
      if (conKey !== cs.toFixed(3)) {
        conKey = cs.toFixed(3);
        for (let k = 0; k < AX.rays; k++) CROSS[k] = axCross(2 * Math.PI * k / AX.rays, cs, AX.level);
      }
      LIVE.cross0 = CROSS[0];
      const hy = halfPl.position.y + 0.006;
      const rpts = [];
      const ppts = [];
      let area = 0;
      for (let k = 0; k < AX.rays; k++) {
        const a = 2 * Math.PI * k / AX.rays;
        const ca = Math.cos(a);
        const sa = Math.sin(a);
        rpts.push(V(CA.x, hy, CA.z), V(CA.x + ca * RAYLEN * E.cRays, hy, CA.z + sa * RAYLEN * E.cRays));
        const r = CROSS[k] * PXU;
        ppts.push(V(CA.x + ca * r, hy + 0.004, CA.z + sa * r));
        if (E.cCross < 0.01) hide(crossDots, k);
        else putInst(crossDots, k, CA.x + ca * r, hy, CA.z + sa * r, E.cCross, 0, E.cCross, E.cCross);
        const a2 = 2 * Math.PI * (k + 1) / AX.rays;
        area += 0.5 * CROSS[k] * CROSS[(k + 1) % AX.rays] * Math.sin(a2 - a);
      }
      setPts(rays, rpts);
      setK(rays.material, E.cRays > 0.02 ? 0.9 : 0);
      ppts.push(ppts[0].clone());
      setPts(polyLine, ppts);
      setK(polyLine.material, E.cPoly);
      const req = Math.sqrt(area / Math.PI);
      LIVE.conD = 2 * req;
      setPts(eqCircle, circlePts(req * PXU, 64, hy + 0.008).map((p) => p.add(V(CA.x, 0, CA.z))));
      setK(eqCircle.material, E.cPoly);
      setPts(longRay, [V(CA.x, hy + 0.01, CA.z), V(CA.x + 1.3 * PITCHW, hy + 0.01, CA.z)]);
      setK(longRay.material, E.cLong);

      // ---------------- pooled ----------------
      const pp = E.pPitch;
      const half = Math.max(2, Math.floor((pp - 1) / 2));
      const win = 2 * half + 1;
      const pi0 = Math.floor(AX.seedA[0]) - half;
      const pj0 = Math.floor(AX.seedA[1]) - half;
      const poolDN = (i, j) => axDN(i, j, AX.blurPx, 1, null, pp);
      const inWin = (i, j) => i >= pi0 && i < pi0 + win && j >= pj0 && j < pj0 + win;
      const onBorder = (i, j) => inWin(i, j) && (i === pi0 || j === pj0 || i === pi0 + win - 1 || j === pj0 + win - 1);
      const borderV = [];
      for (let j = pj0; j < pj0 + win; j++) for (let i = pi0; i < pi0 + win; i++) if (onBorder(i, j)) borderV.push(poolDN(i, j));
      const coreV = [];
      for (let j = 16; j <= 18; j++) for (let i = 16; i <= 18; i++) coreV.push(poolDN(i, j));
      coreV.sort((x, y) => y - x);
      const pDark = median(borderV);
      const pBright = coreV[1];
      const pc = Math.max(1, pBright - pDark);
      const wOf = (i, j) => clamp((poolDN(i, j) - (pDark + 0.28 * pc)) / (0.44 * pc), 0, 1);
      patchSet(P_POOL, [pp.toFixed(3), E.pWin.toFixed(2), E.pFail.toFixed(2)].join(), (i, j) => dnH(poolDN(i, j)) * (inWin(i, j) ? 1 : 1 - 0.75 * E.pWin), (i, j, c) => {
        greyOf(poolDN(i, j), c);
        if (!inWin(i, j)) c.multiplyScalar(1 - 0.65 * E.pWin);
        // the border pixels brighter than the dark level lie on the hole's own blurred edge
        else if (onBorder(i, j) && E.pFail > 0 && poolDN(i, j) > pDark) c.lerp(cRed, E.pFail);
        return c;
      });
      CAGE.scale.set(win / WIN, 1, win / WIN);
      coreLine.position.set(pxW(P_POOL, AX.seedA[0]), PY + dnH(pBright) + 0.03, pyW(P_POOL, AX.seedA[1]));
      setK(coreLine.material, E.pLevels);
      let bi = 0;
      for (let j = pj0; j < pj0 + win; j++) for (let i = pi0; i < pi0 + win; i++) {
        if (!onBorder(i, j)) continue;
        if (bi < BORDER.length) {
          if (E.pLevels < 0.01) hide(borderDots, bi);
          else putInst(borderDots, bi, pxW(P_POOL, i + 0.5), PY + dnH(poolDN(i, j)) + 0.04, pyW(P_POOL, j + 0.5), 1, 0, 1, 1);
          borderDots.setColorAt(bi, E.pFail > 0.3 && poolDN(i, j) > pDark ? cRed : cSlate);
        }
        bi++;
      }
      for (; bi < BORDER.length; bi++) hide(borderDots, bi);
      borderDots.instanceColor.needsUpdate = true;
      setK(borderDots.material, E.pLevels);
      let pA = 0;
      let wi = 0;
      for (let j = 0; j < WIN; j++) for (let i = 0; i < WIN; i++, wi++) {
        const ii = Math.floor(AX.seedA[0]) - WIN_HALF + i;
        const jj = Math.floor(AX.seedA[1]) - WIN_HALF + j;
        const w = wOf(ii, jj);
        pA += w;
        if (E.pW < 0.01 || w <= 0.01) { hide(wCaps, wi); continue; }
        putInst(wCaps, wi, pxW(P_POOL, ii + 0.5), PY + dnH(poolDN(ii, jj)) + 0.01, pyW(P_POOL, jj + 0.5), 1, 0, 1, 0.5 * w * E.pW);
      }
      LIVE.poolA = pA;
      LIVE.poolOk = E.pFail > 0.3 ? 0 : 1;
      setK(pLedOk, E.pFail > 0.3 ? 0.15 : 1);
      setK(pLedBad, E.pFail > 0.3 ? 1 : 0.15);

      // ---------------- fit (model, differential) ----------------
      // once the template is down, the pixels beyond A's eight neighbours sink and darken, so the templates show
      const fo = clamp(1 - E.tY, 0, 1);
      const fitFar = (i, j) => Math.hypot(i + 0.5 - AX.seedA[0], j + 0.5 - AX.seedA[1]) > 12;
      patchSet(P_FIT, fo.toFixed(2), (i, j) => dnH(DN0[j * NP + i]) * (fitFar(i, j) ? 1 - 0.75 * fo : 1), (i, j, c) => {
        greyOf(DN0[j * NP + i], c);
        if (fitFar(i, j)) c.multiplyScalar(1 - 0.5 * fo);
        return c;
      });
      const prog = S.diff ? (E.tStep >= 0.98 ? 0.88 : 0) : 1 - Math.pow(0.35, E.tStep);
      const fp = fitParams(prog);
      LIVE.fitD = fp.d;
      LIVE.fitStep = S.diff ? (E.tStep >= 0.98 ? 1 : 0) : Math.min(6, Math.round(E.tStep));
      const fk = prog.toFixed(3);
      if (fk !== fitKey) {
        fitKey = fk;
        const a = tmplGeo.attributes.position.array;
        for (let i = 0; i < a.length; i += 3) {
          const px = tmplBase[i] / PXU;
          const pz = tmplBase[i + 2] / PXU;
          a[i + 1] = dnH(AX.dark + AX.span * fp.gain * axDisc(Math.hypot(px - fp.dx, pz - fp.dy), fp.d / 2, AX.blurPx)) + 0.012;
        }
        tmplGeo.attributes.position.needsUpdate = true;
        const rp = circlePts((fp.d / 2 + 2 * AX.blurPx) * PXU, 48, 0).map((p) => p.add(V(TA.x + fp.dx * PXU, 0, TA.z + fp.dy * PXU)));
        setPts(fitRim, rp);
        let gi = 0;
        for (let j = 0; j < STAMP; j++) for (let i = 0; i < STAMP; i++, gi++) {
          const ii = Math.floor(AX.seedA[0]) - 4 + i;
          const jj = Math.floor(AX.seedA[1]) - 4 + j;
          const dData = DN0[jj * NP + ii];
          const dModel = AX.dark + AX.span * fp.gain * axDisc(Math.hypot(ii + 0.5 - AX.seedA[0] - fp.dx, jj + 0.5 - AX.seedA[1] - fp.dy), fp.d / 2, AX.blurPx);
          const y0 = dnH(Math.min(dData, dModel));
          const hh = Math.abs(dnH(dData) - dnH(dModel));
          if (hh < 0.01) { hide(gaps, gi); continue; }
          putInst(gaps, gi, pxW(P_FIT, ii + 0.5), PY + y0, pyW(P_FIT, jj + 0.5), 1, 0, 1, hh);
        }
      }
      fitTmpl.position.y = PY + 1.9 * E.tY;
      fitRim.position.y = PY + dnH(AX.dark) + 0.02 + 1.9 * E.tY;
      setK(fitRim.material, 1);
      const tmplTop = PY + 1.9 * E.tY + dnH(AX.dark + AX.span);
      rod.scale.y = Math.max(0.01, 3.26 - tmplTop);
      rod.position.set(TA.x, (3.26 + tmplTop) / 2, TA.z);
      setK(nbWire, 0.45 * E.tNb);
      setK(gaps.material, E.tGaps * (1 - E.tY));
      libRings.forEach((rm, k) => { rm.emissiveIntensity = k === S.tLib ? 1.3 : 0.08; });
      bellMats.forEach((bm, k) => {
        setK(bm, S.tBlur === 9 || S.tBlur === k ? 1 : 0.25);
        bm.color.copy(S.tBad ? cRed : tmpC.set(COL.orange));
      });

      // ---------------- harmonic ----------------
      LIVE.hD = E.hD;
      AX_ORDERS.forEach((o, k) => {
        const A = axOrder(o[2], o[3], E.hD, E.hSig);
        const v = lerp(Math.abs(A), A, E.hSign) * 2.5 * E.hSpec;
        if (Math.abs(v) < 0.004) { hide(spikes, k); return; }
        putInst(spikes, k, PED.harm + o[2] * FU, v >= 0 ? SPY : SPY + v, PZ + o[3] * FU, 1, 0, 1, Math.abs(v));
        const fund = Math.abs(o[0]) + Math.abs(o[1]) === 1;
        tmpC.copy(cViolet);
        if (E.hPass > 0.01 && Math.abs(A) > 0.03) tmpC.lerp(cMint, E.hPass);
        if (E.hFund > 0.01 && fund) tmpC.lerp(cGold, E.hFund);
        spikes.setColorAt(k, tmpC);
      });
      spikes.instanceColor.needsUpdate = true;
      PROBES.forEach((p, k) => {
        if (E.hProbe < 0.01) { hide(probes, k); return; }
        putInst(probes, k, PED.harm + p[0] * FU, SPY, PZ + p[1] * FU, 1, 0, 1, (0.03 + 0.03 * hash(k, 2, 5)) * E.hProbe);
      });
      const ek = E.hD.toFixed(3) + '|' + E.hSig.toFixed(3) + '|' + E.hEnv.toFixed(2);
      if (ek !== envKey) {
        envKey = ek;
        const a = envGeo.attributes.position.array;
        for (let i = 0; i < a.length; i += 3) a[i + 1] = axOrder(envBase[i] / FU, envBase[i + 2] / FU, E.hD, E.hSig) * 2.5 * E.hEnv + 0.004;
        envGeo.attributes.position.needsUpdate = true;
        const mp = [];
        for (let k = 0; k < 60; k++) {
          const f = k / 59 * 0.44;
          mp.push(V(PED.harm + f * FU, SPY + 2.5 * Math.exp(-2 * Math.PI * Math.PI * E.hSig * E.hSig * f * f) * E.hEnv + 0.01, PZ - 2.3));
        }
        setPts(envMtfLine, mp);
      }
      setK(envWire, 0.55 * E.hEnv);
      setK(envMtfLine.material, E.hEnv);
      setK(hRingMat, E.hRing);
      setK(probes.material, E.hProbe);

      // ---------------- bins ----------------
      const ck = [E.bGrid.toFixed(3), E.bReject.toFixed(3), S.bMethod, S.bBatch].join();
      if (ck !== colsKey) {
        colsKey = ck;
        const sums = [[0, 0], [0, 0]];
        for (let r = 0; r < BROWS; r++) for (let c = 0; c < 11; c++) {
          const i = r * 11 + c;
          const p = binC(c, r);
          const grow = clamp(E.bGrid * (BROWS + 3) - r, 0, 1);
          if (BIN_KIND[i] !== 'holes' || grow <= 0.01) { hide(cols, i); continue; }
          const v = axTileVal(c, r, S.bMethod);
          const isX = c === AX_X[0] && r === AX_X[1];
          const lift = isX ? 0.5 * E.bReject : 0;
          putInst(cols, i, p.x, BPY + 0.012 + lift, p.z, 1, 0, 1, v * 2.2 * grow);
          tmpC.copy(cVioletLo).lerp(cVioletHi, clamp((v - 0.35) / 0.55, 0, 1));
          if (isX) { tmpC.lerp(cRed, E.bReject); LIVE.xTop = BPY + lift + v * 2.2 * grow + 0.05; }
          if (S.bBatch === 1 && r < 4) tmpC.copy(cRed);
          if (S.bBatch === 2 && r < 4) tmpC.copy(cMint);
          if (S.bBatch === 3 && (r === 9 || r === 10)) tmpC.copy(cHi);
          cols.setColorAt(i, tmpC);
          if (!(isX && E.bReject > 0.5)) { sums[r < 10 ? 0 : 1][0] += v; sums[r < 10 ? 0 : 1][1]++; }
        }
        cols.instanceColor.needsUpdate = true;
        LIVE.binMean = sums.map((s) => (s[1] ? s[0] / s[1] : 0));
      }
      BIN_FRAMES.forEach((f) => { f.position.y = BPY + 0.03 + 3.2 * (1 - ease(clamp(E.bFrame, 0, 1))); f.visible = E.bFrame > 0.01; });
      binBlocks.forEach((b, k) => { b.position.y = BPY + 0.08 + LIVE.binMean[k] * 2.2 * ease(clamp(E.bMean, 0, 1)) + 0.1; });
      setK(binBlockMat, E.bMean);
      binBlocks.forEach((b) => { b.children[0].material.userData.k = clamp(E.bMean, 0, 1); });
      tabMats.forEach((tm, k) => setK(tm, k === S.bMethod ? 1 : 0.3));
      outMats.forEach((om) => setK(om, 0.35 + 0.65 * E.bOut));
      const o0 = V(AT.bins.x + 2.75, BPY + 0.3, AT.bins.z + 1.6);
      const o1 = V(OUT.position.x - 0.5, 1.6, OUT.position.z);
      setPts(outLine, [o0, o0.clone().lerp(o1, clamp(E.bOut, 0, 1))]);
      setK(outLine.material, E.bOut);
    }
