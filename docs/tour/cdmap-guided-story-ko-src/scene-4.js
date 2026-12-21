    // =====================================================================
    // scene-4.js: the parts only deep dives use, the anchors the notes and names point at, the pick regions.
    // =====================================================================
    const EMPH_FAM = { fam0: ['raw', 'flux', 'rail'], fam1: ['contour', 'pooled', 'rail'], fam2: ['fit', 'harm', 'rail'] };
    Object.assign(EMPH, EMPH_FAM);

    // ---------- the lattice dive: islands, centres and basis drawn on the reference page ----------
    // A child of the page turned so that its xz plane is the page: x along the columns, z down the rows.
    const LATG = group(0, 0, 0.006, REFP);
    LATG.rotation.x = Math.PI / 2;
    const LAT = [];
    const tile0 = [(AX.pagePx[0] - AX.tilePx) / 2, (AX.pagePx[1] - AX.tilePx) / 2];
    for (let j = 0; (j + 0.5) * HOLE_PITCH < AX.pagePx[1]; j++) for (let i = 0; (i + 0.5) * HOLE_PITCH < AX.pagePx[0]; i++) {
      const x = (i + 0.5) * HOLE_PITCH;
      const y = (j + 0.5) * HOLE_PITCH;
      if (x < tile0[0] || x > tile0[0] + AX.tilePx || y < tile0[1] || y > tile0[1] + AX.tilePx) continue;
      LAT.push([(x - AX.pagePx[0] / 2) / 1000, (y - AX.pagePx[1] / 2) / 1000]);
    }
    const latIsl = inst(flatGeo(new T.CircleGeometry(0.016, 16)), flat('screen', COL.sky, 0.55), LAT.length, LATG);
    // the centres, in violet (what the step measures): a white dot vanished on the white holes
    const latDots = inst(new T.SphereGeometry(0.006, 8, 6), basic('screen', { color: COL.violet }), LAT.length, LATG);
    const latArrows = arrowSet(2, flat('screen', COL.gold), 0.006, 0.018, LATG);
    let latMid = 0;
    LAT.forEach((p, k) => { if (Math.hypot(p[0], p[1]) < Math.hypot(LAT[latMid][0], LAT[latMid][1])) latMid = k; });
    const latShape = torusGeo(0.0135, 0.002, V(LAT[latMid][0], 0.004, LAT[latMid][1]));
    const latShapeMat = basic('screen', { color: COL.violet });
    mesh(latShape, latShapeMat, 0, 0, 0, LATG);
    // the hole in the middle of the reference tile: the dive's view and names are set on it
    LATG.updateMatrixWorld(true);
    const LAT_MID = LATG.localToWorld(V(LAT[latMid][0], 0.004, LAT[latMid][1]));

    // ---------- the template's copies on the rail (screen.check) ----------
    const railRefs = inst(new T.BoxGeometry(0.42, 0.03, 0.42), pageMat('rail', TEX_REFTILE), 6);

    // ---------- the orders dive: the ring at 1.8 / pitch ----------
    const hRingMat = lineMat('harm', COL.mint, 1);
    const hRing = staticLine(circlePts(1.8 / AX.pitchPx * FU, 72), hRingMat, null, true);
    hRing.position.set(PED.harm, SPY + 0.01, PZ);

    // =====================================================================
    // anchors (on the edge that faces the note: most notes stand east of their subject)
    // =====================================================================
    // the whole floor, the path
    anc('binsE', V(AT.bins.x + 3.1, 1.0, AT.bins.z));
    ancFn('travel', () => (S.travel < 0 ? null : traveller.position.clone().add(V(0.3, 0, 0))));
    anc('benchE', V(PED.harm + 2.6, 1.2, BZ));
    // scan
    anc('maskE', V(AT.scan.x + 3.05, MY, AT.scan.z));
    ancFn('fovE', () => V(AT.scan.x + laneX(0) + 0.33, MY + 0.05, AT.scan.z + FOV.position.z));
    anc('lane2', V(AT.scan.x + laneX(1) + 0.33, MY, AT.scan.z - 1.6));
    anc('lanesE', V(AT.scan.x + laneX(7) + 0.36, MY + 0.02, AT.scan.z + 0.9));
    ancEach('laneTop', 8, (i) => V(AT.scan.x + laneX(i), MY + 0.02, AT.scan.z - 2.85));
    anc('arrowsE', V(AT.scan.x + laneX(7) + 0.36, MY + 0.05, AT.scan.z - 0.8));
    ancFn('s2E', () => V(AT.scan.x + laneX(1) + 0.34, S2.position.y, AT.scan.z + S2.position.z + 1.2));
    anc('rawE', V(AT.raw0.x + 3.75, RY + 0.25, AT.raw0.z));
    ancEach('board', 4, (b) => V(stackX(b), RY + 0.35, AT.raw0.z - PH / 2 - 0.05));
    anc('filesE', V(stackX(3) + 0.66, RY + 0.42, AT.raw0.z + 1.34));
    ancFn('pageUpE', () => stackTops[0].position.clone().add(V(PW / 2, 0, 0)));
    anc('hdrE', V(hdr.position.x + 0.62, 1.4, hdr.position.z));
    // merge
    anc('mergeE', V(AT.merge.x + AX.mergedPx / 2000 + 0.05, MY2, AT.merge.z));
    const ANCHOR_NAMES = ['mp0', 'mp1', 'mp2', 'mp3'];
    for (let b = 0; b < 4; b++) ancFn(ANCHOR_NAMES[b], () => (MPAGE[b].visible ? MPAGE[b].position.clone().add(V(0, 0.02, -PH / 2)) : null));
    anc('seamE', V(seamX[0] + 0.08, MY2, AT.merge.z + 0.35));
    ancEach('seamCol', 3, (k) => V(seamX[k], MY2, AT.merge.z + PH / 2 + 0.03));
    anc('corrE', V(seamX[0] + 1.7, RY + 0.9, AT.merge.z - 1.75));
    anc('cableM', cablePath.at(0.55));
    anc('gpuE', V(AT.gpu.x + 1.02, 0.95, AT.gpu.z));
    anc('diskE', V(AT.disk.x + 0.76, 0.9, AT.disk.z + 0.2));
    // tiles
    anc('longE', V(imgX(AX_LONG.w) + 0.06, LY, AT.tiles.z));
    anc('gridE', V(imgX(AX.marginPx + 11 * AX.tilePx), LY + 0.01, imgZ(1.5 * AX.tilePx)));
    anc('marginE', V(imgX(AX_LONG.w) + 0.02, LY, imgZ(5000)));
    anc('crossE', V(tileC(5, 4).x + 0.25, LY, tileC(5, 4).z));
    anc('leftE', V(imgX(AX.marginPx + 11 * AX.tilePx), LY, imgZ(8150)));
    ancEach('pageB', 3, (k) => V(imgX(AX_LONG.w) + 0.08, LY, imgZ(2048 * (k + 1))));
    anc('tileTE', V(tileC(AX_T[0], AX_T[1]).x + 0.26, LY + 0.02, tileC(AX_T[0], AX_T[1]).z));
    // screen
    anc('tileRE', V(tileC(AX_R[0], AX_R[1]).x + 0.26, LY + 0.02, tileC(AX_R[0], AX_R[1]).z));
    anc('tileSE', V(tileC(AX_S[0], AX_S[1]).x + 0.26, LY + 0.02, tileC(AX_S[0], AX_S[1]).z));
    anc('kLines', tileC(9, 2));
    anc('kPads', tileC(1, 14));
    anc('kBlank', tileC(5, 15));
    anc('kHoles', tileC(6, 9));
    anc('easelE', V(AT.screen.x + 0.72, 1.95, AT.screen.z - 2.35));
    const LAT_C = REFP.localToWorld(V(PW / 2, 0, 0.02));
    anc('latE', LATG.localToWorld(V(LAT[latMid][0] + 0.075, 0.004, LAT[latMid][1])));
    anc('latPitchE', LATG.localToWorld(V(LAT[latMid][0] + HOLE_PITCH / 2000, 0.004, LAT[latMid][1] - 0.012)));
    anc('refPageE', LAT_C);
    anc('standE', V(STAND.x + 1.12, SY, STAND.z));
    anc('quadE', V(STAND.x + ZT / 2, SY + 0.03, STAND.z + ZT / 4));
    anc('quadBad', V(STAND.x - ZT / 4, SY + 0.03, STAND.z + ZT / 4));
    ancEach('q', 4, (k) => V(STAND.x + QD[k][0] * ZT / 4, SY + 0.04, STAND.z + QD[k][1] * ZT / 4));
    anc('seedA', V(SEEDS[seedA][0] + 0.06, SY + 0.05, SEEDS[seedA][1]));
    ancFn('tmplE', () => (S.tmplOn < 0.05 ? null : TMPL.position.clone().add(V(TMPL.scale.x / 2, 0, 0))));
    anc('railJ', V(STAND.x + 2.6, RLY + 0.1, RZ));
    // raw
    ancFn('lidE', () => V(PED.raw + NP * PXU / 2, lid.position.y, PZ));
    anc('panelRaw', V(PED.raw + 0.9, 2.85, BZ - 2.45));
    anc('lampE', V(LAMP.x + 0.36, LAMP.y - 0.1, LAMP.z));
    // flux
    anc('fluxE', V(FA.x + fluxR, PY + 1.0, FA.z));
    ancFn('fluxBgE', () => V(FA.x + 0.64 * PITCHW, bgPlane.position.y, FA.z));
    anc('fluxCapE', V(FA.x + 0.15, PY + 1.25, FA.z + 0.1));
    anc('fluxBadE', V(fluxBad.position.x + fluxR, PY + 0.24, fluxBad.position.z));
    anc('fluxLed', V(PED.flux + 1.35, 0.62, BZ + 3.03));
    // contour
    ancFn('conHalfE', () => V(CA.x + RAYLEN + 0.06, halfPl.position.y, CA.z));
    ancFn('conDarkE', () => V(CA.x + 1.15, darkPl.position.y, CA.z));
    ancFn('conBrightE', () => V(CA.x + 0.5, brightPl.position.y, CA.z));
    ancFn('conCrossE', () => (crossDots.count ? V(CA.x + LIVE.cross0 * PXU, halfPl.position.y, CA.z) : null));
    ancFn('conLongE', () => V(CA.x + 0.95 * PITCHW, halfPl.position.y, CA.z));
    // pooled
    anc('poolWinE', V(winX + cageW / 2 + 0.03, PY + 1.0, winZ));
    anc('poolCoreE', V(PA.x + 0.2, PY + 1.35, PA.z));
    anc('poolBorderE', V(winX + cageW / 2, PY + 0.45, winZ + 0.13));
    anc('poolCapsE', V(winX + 0.2, PY + 1.55, winZ));
    anc('poolLed', V(PED.pooled + 1.35, 0.62, BZ + 3.03));
    // fit
    ancFn('tmplFitE', () => V(TA.x + stampW / 2, fitTmpl.position.y + 0.6, TA.z));
    anc('libE', V(PED.fit + 1.8, PY + 1.0, BZ - 2.5));
    anc('nbE', V(TA.x + PITCHW + 0.5, PY + 0.4, TA.z));
    anc('bellE', V(PED.fit + 2.45, PY + 1.1, BZ - 1.6));
    anc('carriageE', V(TA.x + 0.22, 3.36, PZ));
    // harmonic
    anc('specE', V(PED.harm + 2.3, SPY, PZ));
    anc('negE', V(PED.harm + 2 / AX.pitchPx * FU + 0.07, SPY - 0.1, PZ + 1 / AX.pitchPx * FU));
    anc('envE', V(PED.harm + 1.2, SPY + 0.7, PZ));
    // the blur's MTF curve along the plate's back edge: its top, where it starts at zero frequency
    anc('mtfE', V(PED.harm + 0.05, SPY + 2.5, PZ - 2.3));
    anc('probeE', V(PED.harm + 0.95, SPY + 0.05, PZ + 0.3));
    anc('harmPanel', V(PED.harm + 0.9, 2.85, BZ - 2.45));
    anc('ringE', V(PED.harm + 1.8 / AX.pitchPx * FU, SPY + 0.01, PZ));
    // bins
    anc('binFrameE', V(AT.bins.x + 2.62, BPY + 0.15, AT.bins.z + 2.3));
    ancFn('tileXE', () => cols ? V(binC(AX_X[0], AX_X[1]).x + 0.2, LIVE.xTop, binC(AX_X[0], AX_X[1]).z) : null);
    ancFn('binBlockE', () => V(AT.bins.x + 2.55, binBlocks[1].position.y, binBlocks[1].position.z));
    anc('outE', V(OUT.position.x + 0.62, 1.9, OUT.position.z));
    ancFn('tabE', () => V(AT.bins.x - 3.5, RY + 0.4, AT.bins.z - 3.6 + S.bMethod * 1.2));

    // =====================================================================
    // pick regions: a click on a part opens its chapter
    // =====================================================================
    proxy('scan', AT.scan.x, 1, AT.scan.z, 7.4, 2.2, 7.4);
    proxy('scan', AT.raw0.x - 0.6, 1, AT.raw0.z, 8.8, 2, 3.2);
    proxy('merge', AT.merge.x, 1, AT.merge.z, 6.6, 1.8, 2.9);
    proxy('merge', AT.gpu.x, 0.8, (AT.disk.z + AT.gpu.z) / 2, 2, 1.8, 6.2);
    proxy('tiles', AT.tiles.x, 0.6, AT.tiles.z, 6.2, 1.4, 9);
    proxy('screen', AT.screen.x, 1.5, AT.screen.z - 2.4, 2, 3.2, 1.6);
    proxy('screen', STAND.x, 0.9, STAND.z, 2.2, 1.9, 2.2);
    // the build reads these place names literally, so one line per pedestal
    proxy('raw', PED.raw, 1.3, BZ, 5, 2.8, 6);
    proxy('flux', PED.flux, 1.3, BZ, 5, 2.8, 6);
    proxy('contour', PED.contour, 1.3, BZ, 5, 2.8, 6);
    proxy('pooled', PED.pooled, 1.3, BZ, 5, 2.8, 6);
    proxy('fit', PED.fit, 1.3, BZ, 5, 2.8, 6);
    proxy('harmonic', PED.harm, 1.3, BZ, 5, 2.8, 6);
    proxy('bins', AT.bins.x, 0.9, AT.bins.z, 6.4, 2, 10.6);
