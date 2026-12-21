  // =====================================================================
  // labels.js: names and values pinned to the model (DATA). Each set reads the live state, so a value
  // follows the model: the raw mean drops with the lamp, the fitted width moves with each update.
  // The pixel values behind them are the synthetic tile's, so the numbers are examples, not measurements.
  // =====================================================================
  const lbN = (x, d) => Number(x || 0).toLocaleString('en-US', { maximumFractionDigits: d || 0, minimumFractionDigits: d || 0 });
  const lbHalf = (pitch) => Math.max(2, Math.floor((pitch - 1) / 2));

  const DATA = {
    // merge 3: where the seams fall in the merged page
    seamCols: (L) => (L.S.seamOn < 0.5 ? [] : [
      ['1,360', 'seamCol0', 's', 'is-num'],
      ['2,704', 'seamCol1', 'n', 'is-num'],
      ['4,048', 'seamCol2', 's', 'is-num'],
      ['5,408열', 'mergeE', 'n', 'is-num is-hot']
    ]),
    // screen 1: what the tiles hold
    kinds: (L) => {
      const v = L.S.rs > 0.5;
      return [
        ['선', 'kLines', 'n', v ? 'is-bad' : 'is-dim'],
        ['패드', 'kPads', 'n', v ? 'is-bad' : 'is-dim'],
        ['빈 곳', 'kBlank', 'n', v ? 'is-bad' : 'is-dim'],
        ['홀 배열', 'kHoles', 'n', v ? 'is-mint' : 'is-dim']
      ];
    },
    // screen 4, 5: the four quadrant correlations of tile T, then of tile S
    quadVals: (L) => {
      if (L.S.quad < 0.6) return [];
      const v = L.S.showS ? AX_QUAD.S : AX_QUAD.T;
      const lo = Math.min.apply(null, v);
      return v.map((c, i) => [c.toFixed(2), 'q' + i, 'n', c === lo ? (c < AX.minCorr ? 'is-num is-bad' : 'is-num is-hot') : 'is-num']);
    },
    // raw: the tile's mean, which drops with the lamp
    rawMean: (L) => [['평균 ' + lbN(L.rawMean) + ' DN', 'lidE', 'nw', 'is-num is-hot']],
    // flux 3: the sum above the background and the background itself
    fluxSum: (L) => [
      ['합 ' + lbN(L.fluxSum) + ' DN·px²', 'fluxCapE', 'e', 'is-num is-hot'],
      ['배경 ' + lbN(L.bgDN) + ' DN', 'fluxBgE', 'e', 'is-num is-dim']
    ],
    // contour 1: the two levels and the one half way between
    conLevels: (L) => [
      L.S.cBright > 0.5 ? ['밝은 값', 'conBrightE', 'e', 'is-num'] : null,
      L.S.cDark > 0.5 ? ['어두운 값', 'conDarkE', 'e', 'is-num is-dim'] : null,
      L.S.cHalf > 0.5 ? ['한가운데 밝기', 'conHalfE', 'e', 'is-violet'] : null
    ].filter(Boolean),
    // contour 4, 5: the equal-area diameter of the polygon
    conSize: (L) => (L.S.cPoly < 0.5 && L.ph !== 'blur' ? [] : [['크기 ' + lbN(L.conD, 2) + ' px', 'conHalfE', 's', 'is-num is-hot']]),
    // pooled 3: the sum of the shares, or no value when the opening fails
    poolArea: (L) => (L.poolOk ? [['면적 ' + lbN(L.poolA, 1) + ' px²', 'poolCapsE', 'e', 'is-num is-hot']] : [['무효', 'poolCapsE', 'e', 'is-bad']]),
    // fit 5, 6: the number of updates and the width they reach
    fitStep: (L) => [
      ['고친 횟수 ' + L.fitStep, 'carriageE', 'e', 'is-num'],
      ['폭 ' + lbN(L.fitD, 2) + ' px', 'tmplFitE', 'e', 'is-num is-hot']
    ],
    // harmonic 4: the width the fit reaches from each start
    harmD: (L) => [
      ['폭 ' + lbN(L.hD, 2) + ' px · 출발점 ' + (L.S.hStarts || 1) + ' / 3', 'envE', 's', 'is-num is-hot'],
      ['블러의 MTF', 'mtfE', 'w', 'is-orange']
    ],
    // bins 4: the bin's mean and the method it belongs to
    binMean: (L) => [
      L.S.bMean > 0.5 ? ['bin 평균', 'binBlockE', 'e', 'is-hot'] : null,
      [AX_METHODS[L.S.bMethod || 0], 'tabE', 'w', 'is-violet']
    ].filter(Boolean),
    // recap 3: the method whose values stand on the plate
    methodTab: (L) => [[AX_METHODS[L.S.bMethod || 0], 'tabE', 'w', 'is-violet']],
    // lattice dive 3: the pitch and the lattice found on the reference page
    latBasis: (L) => (L.S.lat < 2.5 ? [] : [
      ['pitch ' + AX.pitchPx + ' px (합성)', 'latPitchE', 'n', 'is-num is-hot'],
      ['정사각 격자', 'latE', 's', 'is-cat']
    ]),
    // dense dive 3: the window as the pitch widens
    poolWin: (L) => {
      const pc = L.S.pPitch || AX.pitchPx;
      const n = 2 * lbHalf(pc) + 1;
      return [
        ['pitch ' + lbN(pc, 2) + ' px', 'poolWinE', 'n', 'is-num'],
        ['창 ' + n + ' × ' + n + ' px', 'poolBorderE', 'e', n > 5 ? 'is-num is-mint' : 'is-num is-bad']
      ];
    },
    // blur dive 1: the candidate the bells light now
    blurCands: (L) => {
      const c = AX.blurCand[L.S.tBlur];
      const s = !c ? '후보 여섯 개' : 'σ ' + (c[0] === c[1] ? c[0] : c[0] + ' × ' + c[1]) + ' px';
      return [[s, 'bellE', 'n', 'is-num is-orange']];
    },
    // orders dive 3: one GPU thread per start and tile
    harmStarts: (L) => [['출발점 3개 = 스레드 3개', 'envE', 's', 'is-num']],
    // mapnext dive 2: the even stripe slides by the offset between stripes
    stripeOffset: (L) => (L.S.s2off < 0.3 ? [] : [['어긋남 (예)', 'lane2', 'w', 'is-gold']])
  };
