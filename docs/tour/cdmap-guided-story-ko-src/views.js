    // =====================================================================
    // views.js: the camera's views and the 자유 탐색 markers.
    // VIEWS[key] = [target, theta, phi, width, height, dock]
    // =====================================================================
    const TT = tileC(AX_T[0], AX_T[1]);
    const VIEWS = {
      all: [V(-3.2, 1.0, -2.0), 0.06, 0.72, 62, 17, 'e'],
      // scan
      scanMask: [V(-27.3, 1.5, 3.0), 0.28, 0.72, 7.2, 5.6, 'e'],
      scanTop: [V(-27.5, 1.4, 3.0), 0.04, 1.08, 6.4, 6.2, 'e'],
      scanRaw: [V(-21.2, 1.0, 0.7), 0.16, 0.72, 9.6, 3.8, 'e'],
      scanPage: [V(stackX(0) + 1.0, 1.45, AT.raw0.z - 0.2), 0.16, 0.42, 5.6, 3.4, 'e'],
      // merge
      mergeView: [V(-20.6, 1.0, 3.6), 0.12, 0.88, 7.6, 6.8, 'e'],
      mergeSeam: [V(seamX[0] - 0.5, MY2, AT.merge.z), 0.1, 1.15, 2.4, 2.2, 'e'],
      mergeCorr: [V(seamX[0] - 0.2, 1.1, AT.merge.z - 1.0), 0.15, 0.45, 4.0, 3.0, 'e'],
      mergeGpu: [V(-16.3, 0.9, 2.8), 0.62, 0.5, 5.2, 5.6, 'e'],
      // tiles
      tilesView: [V(-10.4, 0.9, 3.2), 0.3, 0.78, 7.2, 8.0, 'e'],
      tilesTop: [V(-10.4, 0.9, 3.2), 0.03, 1.2, 5.8, 8.6, 'e'],
      tilesEdge: [V(imgX(AX_LONG.w) - 0.3, LY, imgZ(5000)), 0.04, 1.15, 1.0, 1.1, 'e'],
      tilesCross: [V(tileC(5, 4).x, LY, tileC(5, 4).z), 0.12, 1.0, 2.6, 2.2, 'e'],
      // screen
      screenTiles: [V(-10.2, 0.9, 3.2), 0.12, 1.05, 6.2, 8.4, 'e'],
      screenRef: [V(AT.screen.x, 1.9, AT.screen.z - 2.3), 0.22, 0.22, 2.8, 3.2, 'e'],
      latZoom: [LAT_MID, 0.1, 0.12, 0.34, 0.34, 'e'],
      screenStand: [V(STAND.x, SY, STAND.z), 0.16, 0.95, 2.6, 2.4, 'e'],
      screenSeeds: [V(STAND.x, SY, STAND.z), 0.05, 1.2, 1.9, 1.9, 'e'],
      shiftWide: [V((AT.screen.x + TT.x) / 2, 1.3, (STAND.z + TT.z) / 2), 0.2, 0.7, 9.0, 4.5, 'e'],
      bench: [V(-6.6, 1.4, BZ), 0.02, 0.62, 42, 8, 's'],
      // raw
      rawView: [V(PED.raw, 1.5, PZ), 0.28, 0.5, 5.2, 3.8, 'e'],
      rawWide: [V(PED.raw + 0.3, 2.3, BZ - 0.6), 0.25, 0.32, 5.4, 4.6, 'e'],
      // flux
      fluxView: [V(PED.flux, 1.3, PZ), 0.25, 0.62, 4.6, 3.6, 'e'],
      fluxClose: [V(FA.x, 1.25, FA.z), 0.3, 0.42, 3.2, 2.6, 'e'],
      // contour
      contourView: [V(CA.x, 1.4, CA.z), 0.3, 0.42, 3.2, 2.4, 'e'],
      contourTop: [V(CA.x, 1.3, CA.z), 0.08, 1.2, 2.7, 2.7, 'e'],
      // pooled
      pooledView: [V(PA.x, 1.3, PA.z), 0.3, 0.55, 3.4, 3.0, 'e'],
      pooledTop: [V(PA.x, 1.3, PA.z), 0.06, 1.15, 2.3, 2.3, 'e'],
      // fit
      fitView: [V(TA.x, 1.6, TA.z), 0.25, 0.7, 3.4, 3.2, 'e'],
      fitLib: [V(PED.fit + 0.3, 1.5, BZ - 2.0), 0.22, 0.38, 5.0, 2.4, 'e'],
      fitTop: [V(TA.x, 1.4, TA.z), 0.08, 1.0, 3.0, 3.0, 'e'],
      fitClose: [V(TA.x, 1.3, TA.z), 0.25, 0.8, 2.2, 2.0, 'e'],
      // harmonic
      harmView: [V(PED.harm, 2.0, PZ - 0.6), 0.3, 0.42, 5.2, 4.2, 'e'],
      harmTop: [V(PED.harm, SPY, PZ), 0.08, 0.9, 4.8, 4.2, 'e'],
      // bins
      binsView: [V(AT.bins.x, 1.4, AT.bins.z), 0.35, 0.62, 7.2, 7.0, 'e'],
      binsTop: [V(AT.bins.x, 1.0, AT.bins.z), 0.04, 1.15, 6.0, 9.8, 'e'],
      binsClose: [V(binC(AX_X[0], AX_X[1]).x, 1.2, binC(AX_X[0], AX_X[1]).z), 0.3, 0.75, 4.6, 4.2, 'e'],
      binsFiles: [V(AT.bins.x + 2.4, 1.4, AT.bins.z + 1.2), 0.42, 0.4, 5.2, 3.8, 'e']
    };
    // the 자유 탐색 markers (one per place in PARTS)
    const MARK = {
      scan: V(AT.scan.x - 3.2, MY + 0.1, AT.scan.z + 3.2),
      merge: V(AT.merge.x - 3.0, RY + 0.2, AT.merge.z + 1.5),
      tiles: V(AT.tiles.x - 3.0, RY + 0.2, AT.tiles.z + 4.4),
      screen: V(STAND.x - 1.1, SY, STAND.z + 1.1),
      raw: V(PED.raw - 2.4, PY + 0.1, BZ + 2.9),
      flux: V(PED.flux - 2.4, PY + 0.1, BZ + 2.9),
      contour: V(PED.contour - 2.4, PY + 0.1, BZ + 2.9),
      pooled: V(PED.pooled - 2.4, PY + 0.1, BZ + 2.9),
      fit: V(PED.fit - 2.4, PY + 0.1, BZ + 2.9),
      harmonic: V(PED.harm - 2.4, PY + 0.1, BZ + 2.9),
      bins: V(AT.bins.x - 3.1, RY + 0.2, AT.bins.z + 5.2)
    };
    // the model goes on above these views (gantry, lamp, panels) and to the west of nearly all of them
    HOOK.covers = (key) => ({ n: /^(fitView|rawWide|rawView|fluxView|harmView|screenRef|scanPage|mergeSeam|mergeView)$/.test(key), w: key !== 'all' && key !== 'bench' });
    // values computed in apply() for the labels and close-ups
    HOOK.live = () => LIVE;
