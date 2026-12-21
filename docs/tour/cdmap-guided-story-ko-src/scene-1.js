    // =====================================================================
    // scene-1.js: emphasis, layout, the shared page pictures, the scan station and the merge station.
    // Stations stand on one floor in two rows. Front row (z ≈ 3), left to right: the mask, the RAW tray with
    // the merge tray in front of it, the long tray of tiles, the screening stand. Back row (z = −9): the six
    // method pedestals. The bin plate stands at the right end. Units differ per station (brief.md §2):
    // mask 1 unit = 25 mm; pages 1 unit = 1,000 px; method patches 1 unit = 7.7 px.
    // =====================================================================

    // ---------- emphasis ----------
    const EMPH = {
      scan: ['scan', 'stacks', 'path'],
      raw0: ['stacks', 'scan'],
      merge: ['stacks', 'merge'],
      tiles: ['tiles', 'tileT', 'merge'],
      screen: ['tiles', 'tileT', 'screen', 'zoomT'],
      stand: ['screen', 'zoomT', 'tileT'],
      bench: ['rail', 'raw', 'flux', 'contour', 'pooled', 'fit', 'harm', 'screen', 'zoomT'],
      raw: ['raw', 'rail'],
      flux: ['flux', 'rail'],
      contour: ['contour', 'rail'],
      pooled: ['pooled', 'rail'],
      fit: ['fit', 'rail'],
      harm: ['harm', 'rail'],
      bins: ['bins', 'rail'],
      map: ['scan', 'ghost', 'bins', 'stacks'],
      path: ['path', 'scan', 'stacks', 'merge', 'tiles', 'tileT', 'screen', 'rail', 'raw', 'flux', 'contour', 'pooled', 'fit', 'harm', 'bins']
    };
    const DIM = 0.13;
    const DIMG = { floor: 1, ghost: 0, path: 0, zoomT: 0 };

    // ---------- layout ----------
    const AT = {
      scan: V(-27.5, 0, 3),
      raw0: V(-20.5, 0, 0.3),
      merge: V(-20.5, 0, 5.1),
      disk: V(-15.8, 0, 0.4),
      gpu: V(-15.6, 0, 5.1),
      tiles: V(-10.4, 0, 3.2),
      screen: V(-3.4, 0, 3),
      bins: V(19.6, 0, -1.2)
    };
    const PED = { raw: -24.5, flux: -17.5, contour: -10.5, pooled: -3.5, fit: 3.5, harm: 11.3 };
    const BZ = -9;                       // the bench row
    floorGrid(0, 66, 30, 1, -4, -3);

    // the colours by meaning (brief.md §2)
    const COL = { sky: 0x6cc8ff, mint: 0x7fe0b0, red: 0xff6b6b, gold: 0xffc56b, violet: 0xa99bff, orange: 0xffa24c, teal: 0x4fd1c5, slate: 0x8c9bb4 };

    // ---------- the long image: one picture of four merged pages, used by every page and tile ----------
    // Painted once (an invented layout: hole arrays, lines, pads, blank areas; AX_AREAS in data.js). The
    // holes are drawn twelve to a tile instead of seventy, so they can be seen.
    const HOLE_PITCH = AX.tilePx / 12;   // in image pixels
    const paintImage = (ctx, x0, y0, w, h, cw, ch, holesOnly) => {
      const sx = cw / w;
      const sy = ch / h;
      ctx.fillStyle = '#14171e';
      ctx.fillRect(0, 0, cw, ch);
      const inArea = (x, y) => {
        if (holesOnly) return null;
        for (let k = 0; k < AX_AREAS.length; k++) {
          const a = AX_AREAS[k];
          if (x >= a[1] && x < a[3] && y >= a[2] && y < a[4]) return a[0];
        }
        return null;
      };
      // hole arrays everywhere no other area lies
      const r = Math.max(1, 0.27 * HOLE_PITCH * sx);
      ctx.fillStyle = '#dfe4ee';
      const i0 = Math.floor(x0 / HOLE_PITCH);
      const j0 = Math.floor(y0 / HOLE_PITCH);
      for (let j = j0; j * HOLE_PITCH < y0 + h + HOLE_PITCH; j++) {
        for (let i = i0; i * HOLE_PITCH < x0 + w + HOLE_PITCH; i++) {
          const x = (i + 0.5) * HOLE_PITCH;
          const y = (j + 0.5) * HOLE_PITCH;
          if (inArea(x, y)) continue;
          ctx.beginPath();
          ctx.arc((x - x0) * sx, (y - y0) * sy, r, 0, 2 * Math.PI);
          ctx.fill();
        }
      }
      if (holesOnly) return;
      // lines, pads
      AX_AREAS.forEach((a) => {
        const ax0 = (Math.max(a[1], x0) - x0) * sx;
        const ay0 = (Math.max(a[2], y0) - y0) * sy;
        const ax1 = (Math.min(a[3], x0 + w) - x0) * sx;
        const ay1 = (Math.min(a[4], y0 + h) - y0) * sy;
        if (ax1 <= ax0 || ay1 <= ay0) return;
        ctx.save();
        ctx.beginPath();
        ctx.rect(ax0, ay0, ax1 - ax0, ay1 - ay0);
        ctx.clip();
        ctx.fillStyle = '#cfd5e0';
        if (a[0] === 'lines') {
          const lp = 22;
          for (let x = Math.floor(a[1] / lp) * lp; x < a[3]; x += lp) ctx.fillRect((x - x0) * sx, ay0, Math.max(1, 9 * sx), ay1 - ay0);
        } else if (a[0] === 'pads') {
          for (let y = a[2] + 60; y < a[4]; y += 340) for (let x = a[1] + 60; x < a[3]; x += 300) ctx.fillRect((x - x0) * sx, (y - y0) * sy, 190 * sx, 230 * sy);
        }
        ctx.restore();
      });
    };
    const LONG_TEX = canvasTex(1024, 1552, (ctx, w, h) => paintImage(ctx, 0, 0, AX_LONG.w, AX_LONG.h, w, h));
    // a part of the long image as its own texture (columns c0 … c1, rows r0 … r1 in image pixels)
    const sliceTex = (c0, c1, r0, r1) => {
      const t = LONG_TEX.clone();
      t.repeat.set((c1 - c0) / AX_LONG.w, (r1 - r0) / AX_LONG.h);
      t.offset.set(c0 / AX_LONG.w, 1 - r1 / AX_LONG.h);
      t.needsUpdate = true;
      return t;
    };
    // a tile painted on its own, sharp enough to be shown large
    const tileTex = (c, r) => {
      const b = axTileBox(c, r);
      return canvasTex(256, 256, (ctx, w, h) => paintImage(ctx, b[0], b[1], AX.tilePx, AX.tilePx, w, h));
    };
    const TEX_T = tileTex(AX_T[0], AX_T[1]);
    const TEX_S = tileTex(AX_S[0], AX_S[1]);
    const TEX_REF = canvasTex(260, 388, (ctx, w, h) => paintImage(ctx, 0, 0, AX.pagePx[0], AX.pagePx[1], w, h, true));
    const TEX_REFTILE = canvasTex(256, 256, (ctx, w, h) => paintImage(ctx, 0, 0, AX.tilePx, AX.tilePx, w, h, true));
    const pageMat = (grp, tex) => reg(new T.MeshStandardMaterial({ map: tex, roughness: 0.6, metalness: 0.1 }), grp);
    const lineLoop = (pts, mat, parent) => staticLine(pts, mat, parent, true);

    // =====================================================================
    // 1. the scan station: a mask on its holder, eight stripes, the field of view of stripe 1
    // =====================================================================
    const MSK = group(AT.scan.x, 0, AT.scan.z);
    const mBase = roundBoxGeo(7.4, 0.3, 7.4, 0.2);
    mesh(mBase, finish('scan', 'granite'), 0, 0.15, 0, MSK);
    edges(mBase, lineMat('scan', 0x0b0d10, 0.45), 0, 0.15, 0, MSK, 25);
    [[1, 1], [1, -1], [-1, 1], [-1, -1]].forEach(([sx, sz]) => {
      mesh(strutGeo(V(sx * 3.05, 0.3, sz * 3.05), V(sx * 3.05, 0.95, sz * 3.05), 0.09), finish('scan', 'steel'), 0, 0, 0, MSK);
      mesh(new T.CylinderGeometry(0.2, 0.22, 0.06, 24), finish('scan', 'steel'), sx * 3.05, 0.33, sz * 3.05, MSK);
      mesh(boltsGeo(0.14, 4, 0.05, V(sx * 3.05, 0.36, sz * 3.05)), finish('scan', 'steel'), 0, 0, 0, MSK);
    });
    // the holder: a ceramic frame under the mask's rim, with three locating pins on each side
    mesh(frameGeo(6.7, 6.7, 0.42, 0.14), finish('scan', 'ceramic'), 0, 0.95, 0, MSK);
    [-2, 0, 2].forEach((p) => {
      mesh(new T.CylinderGeometry(0.06, 0.06, 0.14, 12), finish('scan', 'steel'), p, 1.16, -3.12, MSK);
      mesh(new T.CylinderGeometry(0.06, 0.06, 0.14, 12), finish('scan', 'steel'), -3.12, 1.16, p, MSK);
    });
    // the mask: a quartz plate, its patterned face
    const maskGeo = roundBoxGeo(6, 0.25, 6, 0.06);
    mesh(maskGeo, finish('scan', 'quartz'), 0, 1.215, 0, MSK);
    edges(maskGeo, lineMat('scan', 0xbfd8f2, 0.55), 0, 1.215, 0, MSK, 25);
    const MY = 1.345;                    // the mask face
    const TEX_MASK = canvasTex(512, 512, (ctx, w) => {
      ctx.fillStyle = '#1a1e26';
      ctx.fillRect(0, 0, w, w);
      // dies of hole arrays, lines and pads (an invented layout)
      for (let i = 0; i < 4; i++) for (let j = 0; j < 4; j++) {
        const x = 18 + i * 122;
        const y = 18 + j * 122;
        ctx.fillStyle = '#232833';
        ctx.fillRect(x, y, 110, 110);
        const kind = (i * 3 + j * 5) % 4;
        ctx.fillStyle = '#c9d0dc';
        if (kind === 3) { for (let k = 0; k < 12; k++) ctx.fillRect(x + 4 + k * 9, y + 6, 3, 98); }
        else if (kind === 2) { for (let a = 0; a < 3; a++) for (let b = 0; b < 3; b++) ctx.fillRect(x + 10 + a * 34, y + 10 + b * 34, 22, 26); }
        else { for (let a = 0; a < 27; a++) for (let b = 0; b < 27; b++) ctx.fillRect(x + 3 + a * 4, y + 3 + b * 4, 1.6, 1.6); }
      }
    });
    mesh(flatGeo(new T.PlaneGeometry(5.3, 5.3)), pageMat('scan', TEX_MASK), 0, MY + 0.002, 0, MSK);
    // the stripes: eight lanes drawn about 120 times wider than they are; neighbours share a strip
    const LANE_W = 0.62;
    const laneX = (i) => -1.96 + i * 0.56;
    const laneMats = [];
    for (let i = 0; i < 8; i++) {
      const lm = lineMat('scan', COL.teal, 0.85);
      laneMats.push(lm);
      lineLoop(rectPts(laneX(i) - LANE_W / 2, -2.62, laneX(i) + LANE_W / 2, 2.62, MY + 0.012), lm, MSK);
    }
    const shareMat = flat('scan', COL.teal, 0.55);
    for (let i = 0; i < 7; i++) mesh(flatGeo(new T.PlaneGeometry(0.06, 5.24)), shareMat, laneX(i) + 0.28, MY + 0.008, 0, MSK);
    // the scan arrows: one per stripe, down for odd stripes, up for even ones
    const scanArrows = arrowSet(8, flat('scan', COL.teal), 0.06, 0.2, MSK);
    // the field of view: four board lanes inside one frame, and the light column above it
    const FOV = group(laneX(0), MY + 0.02, -2.4, MSK);
    lineLoop(rectPts(-LANE_W / 2, -0.17, LANE_W / 2, 0.17, 0), lineMat('scan', 0xe8fbff, 1), FOV);
    const fovLaneMats = [0.55, 0.3, 0.55, 0.3].map((o) => flat('scan', COL.teal, o));
    fovLaneMats.forEach((fm, b) => mesh(flatGeo(new T.PlaneGeometry(LANE_W / 4 - 0.01, 0.32)), fm, -LANE_W / 2 + LANE_W / 8 + b * LANE_W / 4, 0.004, 0, FOV));
    const fovBeam = beamMat('scan', 0.45);
    mesh(slabGeo(V(0, 0, 0), V(0, 2.6, 0), LANE_W, 0.3, new T.Color(COL.teal), (f) => fadeEnds(f, 0.02, 0.7, 0.8)), fovBeam, 0, 0, 0, FOV);
    // the stored copy of stripe 2: a thin plate that turns over (scan.dir)
    const S2 = group(laneX(1), MY + 1.1, 0, MSK);
    const s2Geo = new T.BoxGeometry(LANE_W, 0.03, 5.24);
    const s2Mat = pageMat('scan', TEX_MASK);
    const s2Plate = mesh(s2Geo, s2Mat, 0, 0, 0, S2);
    edges(s2Geo, lineMat('scan', COL.teal, 0.9), 0, 0, 0, S2);
    const s2Arrow = arrowSet(1, flat('scan', 0xe8fbff), 0.06, 0.2, S2);
    // the CD map that is not built yet: a ghost over the mask
    const TEX_GHOST = canvasTex(256, 256, (ctx, w) => {
      ctx.clearRect(0, 0, w, w);
      for (let i = 0; i < 16; i++) for (let j = 0; j < 16; j++) {
        const v = 0.5 + 0.35 * Math.sin(i * 0.5 + j * 0.3) * Math.cos(j * 0.25);
        ctx.fillStyle = 'rgba(' + Math.round(120 + 90 * v) + ',' + Math.round(110 + 60 * v) + ',255,0.75)';
        ctx.fillRect(i * 16 + 1, j * 16 + 1, 14, 14);
      }
    });
    const ghostMat = reg(new T.MeshBasicMaterial({ map: TEX_GHOST, transparent: true, opacity: 0.85, depthWrite: false, toneMapped: false }), 'ghost');
    mesh(flatGeo(new T.PlaneGeometry(5.2, 5.2)), ghostMat, 0, MY + 0.05, 0, MSK);
    lineLoop(rectPts(-2.7, -2.7, 2.7, 2.7, MY + 0.06), dashMat('ghost', 0xe0dcff, 0.9, 0.12), MSK).computeLineDistances();
    blobShadow('scan', AT.scan.x, 0, AT.scan.z, 4.6);

    // =====================================================================
    // 2. the RAW tray: four board stacks of one segment (1 unit = 1,000 px), names, header.xml
    // =====================================================================
    const PW = AX.pagePx[0] / 1000;      // a board page, 1.376 × 2.048 units
    const PH = AX.pagePx[1] / 1000;
    const trayGeo = (w, d) => roundBoxGeo(w, 0.1, d, 0.1);
    const standTray = (grp, c, w, d, y) => {
      mesh(trayGeo(w, d), finish(grp, 'graphite'), c.x, y, c.z);
      edges(trayGeo(w, d), lineMat(grp, 0x0b0d10, 0.5), c.x, y, c.z, null, 25);
      mesh(frameGeo(w + 0.08, d + 0.08, 0.05, 0.07), finish(grp, 'steel'), c.x, y + 0.05, c.z);
      [[1, 1], [1, -1], [-1, 1], [-1, -1]].forEach(([sx, sz]) => {
        const lx = c.x + sx * (w / 2 - 0.3);
        const lz = c.z + sz * (d / 2 - 0.3);
        mesh(strutGeo(V(lx, 0.04, lz), V(lx, y - 0.05, lz), 0.06), finish(grp, 'steel'), 0, 0, 0);
        mesh(new T.CylinderGeometry(0.14, 0.16, 0.05, 20), finish(grp, 'dark'), lx, 0.025, lz);
      });
      blobShadow(grp, c.x, 0, c.z, w * 0.62, d * 0.75);
    };
    const RY = 0.8;                       // tray height
    standTray('stacks', AT.raw0, 7.4, 3.0, RY);
    const stackX = (b) => AT.raw0.x + (b - 1.5) * 1.74;
    const NSHEET = 14;
    const sheets = inst(new T.BoxGeometry(PW, 0.014, PH), finish('stacks', 'dark'), 4 * NSHEET);
    const sheetEdge = inst(new T.BoxGeometry(PW + 0.004, 0.004, PH + 0.004), flat('stacks', 0x3a4252), 4 * NSHEET);
    const stackTops = [];
    for (let b = 0; b < 4; b++) {
      const tex = sliceTex(b * (AX.pagePx[0] - AX.overlapPx), b * (AX.pagePx[0] - AX.overlapPx) + AX.pagePx[0], 0, AX.pagePx[1]);
      stackTops.push(mesh(flatGeo(new T.PlaneGeometry(PW, PH)), pageMat('stacks', tex), stackX(b), RY + 0.07, AT.raw0.z));
    }
    const SHEET_DY = 0.022;
    // the file names, leaning against the front of each stack
    const fileTiles = [];
    for (let b = 0; b < 4; b++) {
      const m = mesh(new T.PlaneGeometry(1.3, 0.65), basic('stacks', { map: textTex('1_1_' + (b + 1) + '.tiff', 'board ' + (b + 1), '#4FD1C5') }), stackX(b), RY + 0.42, AT.raw0.z + 1.34);
      m.rotation.x = -0.75;
      fileTiles.push(m);
    }
    // header.xml: a card on its stand at the tray's left end
    // the header card stands behind the RAW tray, between boards 1 and 2 (clear of the mask frame)
    const hdr = group(stackX(0) + 1.05, 0, AT.raw0.z - PH / 2 - 0.75);
    mesh(strutGeo(V(0, 0, 0), V(0, 1.1, 0), 0.04), finish('stacks', 'steel'), 0, 0, 0, hdr);
    mesh(new T.CylinderGeometry(0.22, 0.25, 0.05, 20), finish('stacks', 'graphite'), 0, 0.025, 0, hdr);
    const hdrMat = basic('stacks', { map: textTex('header.xml', '픽셀 크기', '#6CC8FF') });
    const hdrCard = mesh(new T.PlaneGeometry(1.2, 0.6), hdrMat, 0, 1.4, 0.02, hdr);
    hdrCard.rotation.x = -0.25;
    mesh(roundBoxGeo(1.26, 0.04, 0.66, 0.04).rotateX(Math.PI / 2 - 0.25), finish('stacks', 'graphite'), 0, 1.4, -0.01, hdr);

    // =====================================================================
    // 3. the merge station: the same page of four boards, joined over the shared columns; disk, GPU
    // =====================================================================
    standTray('merge', AT.merge, 6.6, 2.9, RY);
    const MPAGE = [];                     // the four pages that travel from the stacks to the merge tray
    const joinX = (b) => AT.merge.x - AX.mergedPx / 2000 + PW / 2 + b * (AX.pagePx[0] - AX.overlapPx) / 1000;
    for (let b = 0; b < 4; b++) {
      const gp = group(0, 0, 0);
      const bodyGeo = new T.BoxGeometry(PW, 0.02, PH);
      mesh(bodyGeo, finish('merge', 'dark'), 0, 0, 0, gp);
      edges(bodyGeo, lineMat('merge', 0x55607a, 0.7), 0, 0, 0, gp);
      const tex = sliceTex(b * (AX.pagePx[0] - AX.overlapPx), b * (AX.pagePx[0] - AX.overlapPx) + AX.pagePx[0], 0, AX.pagePx[1]);
      mesh(flatGeo(new T.PlaneGeometry(PW, PH)), pageMat('merge', tex), 0, 0.011 + b * 0.0004, 0, gp);
      MPAGE.push(gp);
    }
    // the shared columns: one band per seam, drawn four times wider; each board's given-up half dims
    const BAND_W = 0.128;
    const bandMat = flat('merge', COL.teal, 0.5);
    const giveMat = flat('merge', 0x05070a, 0.7);
    const seamMat = lineMat('merge', 0xe8fbff, 1);
    const MY2 = RY + 0.11;
    const seamX = AX.seams.map((c) => AT.merge.x - AX.mergedPx / 2000 + c / 1000);
    const MTOP = MY2 + 0.024;             // just above the highest page surface (MY2 + 0.018)
    const bands = [];
    const gives = [];
    seamX.forEach((x) => {
      bands.push(mesh(flatGeo(new T.PlaneGeometry(BAND_W, PH)), bandMat, x, MTOP, AT.merge.z));
      gives.push(mesh(flatGeo(new T.PlaneGeometry(BAND_W / 2, PH)), giveMat, x - BAND_W / 4, MTOP + 0.002, AT.merge.z));
      gives.push(mesh(flatGeo(new T.PlaneGeometry(BAND_W / 2, PH)), giveMat, x + BAND_W / 4, MTOP + 0.002, AT.merge.z));
      staticLine([V(x, MTOP + 0.004, AT.merge.z - PH / 2), V(x, MTOP + 0.004, AT.merge.z + PH / 2)], seamMat);
    });
    // the merged page's outline, when the four have closed up
    const mergedEdge = lineMat('merge', 0xdfe6f2, 0.9);
    lineLoop(rectPts(AT.merge.x - AX.mergedPx / 2000, AT.merge.z - PH / 2, AT.merge.x + AX.mergedPx / 2000, AT.merge.z + PH / 2, MTOP + 0.004), mergedEdge);
    // seam agreement: one bar per page behind the tray (illustrative: two pages without pattern)
    const CORR = [0.97, 0.96, 0.98, 0.95, 0.08, 0.97, 0.96, 0.12, 0.98, 0.97, 0.95, 0.97];
    mesh(roundBoxGeo(3.4, 0.06, 0.5, 0.05), finish('merge', 'graphite'), seamX[0], RY + 0.08, AT.merge.z - 1.75);
    const corrBars = inst(new T.BoxGeometry(0.2, 1, 0.2).translate(0, 0.5, 0), solid('merge', 0xffffff, { roughness: 0.45 }), CORR.length);
    // the disk the TIFFs are read from, the cable, the GPU
    cabinet('merge', 1.5, 1.2, 1.1, { at: AT.disk, finish: 'aluminium', panels: [1, 3], leds: 2, louvres: false });
    const cablePts = [V(AT.disk.x + 0.2, 0.95, AT.disk.z + 0.56), V(AT.disk.x + 0.3, 0.3, AT.disk.z + 1.6), V(AT.gpu.x - 0.1, 0.3, AT.gpu.z - 1.9), V(AT.gpu.x, 0.9, AT.gpu.z - 0.75)];
    mesh(tubeGeo(cablePts, 0.06), finish('merge', 'cable'), 0, 0, 0);
    const cablePath = pathOf(cablePts);
    const blocks = inst(roundBoxGeo(0.22, 0.14, 0.3, 0.04), solid('merge', 0x2a3140, { emissive: COL.teal, emissiveIntensity: 0.35 }), 5);
    const GPU = group(AT.gpu.x, 0, AT.gpu.z);
    mesh(strutGeo(V(0, 0, 0), V(0, 0.8, 0), 0.08), finish('merge', 'steel'), 0, 0, 0, GPU);
    mesh(roundBoxGeo(0.9, 0.05, 0.9, 0.1), finish('merge', 'graphite'), 0, 0.025, 0, GPU);
    const cardGeo = roundBoxGeo(2.0, 0.12, 1.0, 0.06);
    mesh(cardGeo, finish('merge', 'graphite'), 0, 0.88, 0, GPU);
    edges(cardGeo, lineMat('merge', 0x0b0d10, 0.5), 0, 0.88, 0, GPU, 25);
    const fins = inst(new T.BoxGeometry(0.03, 0.16, 0.86), finish('merge', 'copper'), 22, GPU);
    for (let i = 0; i < 22; i++) putInst(fins, i, -0.9 + i * 0.085, 1.02, 0, 1, 0, 1, 1);
    const fanGeo = new T.CylinderGeometry(0.3, 0.3, 0.03, 32);
    const fanBlades = [];
    [-0.5, 0.5].forEach((fx) => {
      mesh(fanGeo, finish('merge', 'dark'), fx, 1.12, 0, GPU);
      mesh(torusGeo(0.31, 0.025, V(fx, 1.13, 0)), finish('merge', 'steel'), 0, 0, 0, GPU);
      const bl = group(fx, 1.14, 0, GPU);
      for (let k = 0; k < 7; k++) {
        const blade = mesh(new T.BoxGeometry(0.24, 0.012, 0.06), finish('merge', 'graphite'), 0.13 * Math.cos(k * 0.9), 0, 0.13 * Math.sin(k * 0.9), bl);
        blade.rotation.y = -k * 0.9;
      }
      fanBlades.push(bl);
    });
    mesh(new T.BoxGeometry(1.4, 0.04, 0.08), finish('merge', 'gold'), 0, 0.8, 0.5, GPU);
    ledDot('merge', COL.mint, 0.92, 0.9, 0.51, GPU, 0.05);
    blobShadow('merge', AT.gpu.x, 0, AT.gpu.z, 1.3);
    blobShadow('merge', AT.disk.x, 0, AT.disk.z, 1.1);
