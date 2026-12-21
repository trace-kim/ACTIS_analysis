"""Runs docs/truth_map_method.py on the examples of docs/truth-map-method.html.

    python docs/truth_map_demo.py                  prints every number the page quotes
    python docs/truth_map_demo.py --figures DIR    also writes the page's figures
    python docs/truth_map_demo.py --figures DIR --language ko    the same with Korean labels

The simulated maps are made here. No measured data is used. Numpy only, and
matplotlib for the figures.
"""

import argparse
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import truth_map_method as tm  # noqa: E402

# The simulated area. A cell is 10 um, a stripe is 11 cells wide.
STRIPE = 11
STRIPES = 30
SIDE = STRIPE * STRIPES
MARGIN = 12
BIN = 10  # cells per side of a 100 um bin
# Where each 90 deg scan really lies against its 0 deg scan, in cells (down, right).
OFFSETS = [(-7, 4), (-7, 5), (-6, 4)]
REACH = 10  # shifts tried in each direction
# The true map: mean, and the SD of its three parts.
MEAN = 100.0
BROAD, MEDIUM, FINE = 1.0, 0.4, 0.25
BROAD_CELLS, MEDIUM_CELLS = 80, 12
NO_PATTERN = (slice(40, 70), slice(230, 290))  # an area of the mask with no value
# The tool.
NOISE = 0.5  # SD of the noise of one cell
SLOPE = 0.8  # stripe constant per unit of the logged value
UNEXPLAINED = 0.2  # SD of the part of a stripe constant the logged value does not explain
SCAN_SD = 0.3  # SD of the part of the logged value that all stripes of one scan share
# Offset of each of the 11 columns of a stripe, the same in every stripe.
ACROSS = np.array([0.15, 0.15, 0.03, -0.10, -0.10, -0.03, 0.05, 0.05, -0.07, -0.20, -0.20])
DRIFT = 0.3  # section 11: a drift of this size from the start to the end of every stripe
WRONG_SHARE = 0.005  # share of cells with a wrong value
WRONG_SIZE = (3.0, 8.0)
EMPTY_SHARE = 0.02  # share of cells with no value


def example_3x3():
    """The 3 x 3 example of the page: every table it shows."""
    T = np.array([[5, 3, 4], [9, 2, 8], [6, 7, 1]], float)
    a = np.array([5.0, -1.0, 4.0])
    b = np.array([-2.0, 2.0, 6.0])
    A = T + a[None, :]
    B = T + b[:, None]
    pair = tm.pair_map(A, B, least=1)
    P = A - np.median(A, axis=0)[None, :]
    Q = B - np.median(B, axis=1)[:, None]
    return SimpleNamespace(
        T=T, a=a, b=b, A=A, B=B, D=A - B, P=P, Q=Q, pair=pair,
        truth=T - np.median(T), from_PQ=tm.pair_map(P, Q, least=1).F,
    )  # fmt: skip


def smooth_field(rng, shape, cells):
    """A random field that varies over about `cells` cells. Mean 0, SD 1."""
    ky = np.fft.fftfreq(shape[0])[:, None]
    kx = np.fft.fftfreq(shape[1])[None, :]
    keep = np.exp(-2 * (np.pi * cells) ** 2 * (kx**2 + ky**2))
    field = np.fft.ifft2(np.fft.fft2(rng.standard_normal(shape)) * keep).real
    return (field - field.mean()) / field.std()


def true_map(rng, parts=1):
    """The true map on a canvas MARGIN cells larger than the 0 deg scan on every side.

    With parts = 2 every cell is split into 2 x 2 parts, for the test in which
    the two scans are half a cell apart. The mean of the parts of a cell then
    has the same three SDs as a cell has with parts = 1.
    """
    shape = (parts * (SIDE + 2 * MARGIN), parts * (SIDE + 2 * MARGIN))
    T = MEAN + BROAD * smooth_field(rng, shape, parts * BROAD_CELLS)
    T += MEDIUM * smooth_field(rng, shape, parts * MEDIUM_CELLS)
    T += parts * FINE * rng.standard_normal(shape)
    T[parts * (MARGIN + NO_PATTERN[0].start) : parts * (MARGIN + NO_PATTERN[0].stop),
      parts * (MARGIN + NO_PATTERN[1].start) : parts * (MARGIN + NO_PATTERN[1].stop)] = np.nan  # fmt: skip
    return T


def tiles(parts_map, down=0, right=0):
    """Mean of every 2 x 2 parts: the true map on tiles that lie (down, right) half cells off."""
    n = SIDE + 2 * MARGIN - 1
    part = parts_map[down : down + 2 * n, right : right + 2 * n]
    return part.reshape(n, 2, n, 2).mean(axis=(1, 3))


def area(T, down=0, right=0):
    """The part of the canvas a scan covers when it lies (down, right) off the 0 deg scan."""
    return T[MARGIN + down : MARGIN + down + SIDE, MARGIN + right : MARGIN + right + SIDE]


def scan(rng, truth, factor=False):
    """One scan of `truth`, given in the scan's own frame: its stripes are the columns.

    Returns the map, the value the tool logged for every stripe, the constant
    the tool added to every column, and where a wrong value was put and by how
    much it is off. With `factor` the tool multiplies by 1 + constant / MEAN
    instead of adding.
    """
    logged = SCAN_SD * rng.standard_normal() + rng.standard_normal(STRIPES)
    stripe = SLOPE * logged + UNEXPLAINED * rng.standard_normal(STRIPES)
    column = np.repeat(stripe, STRIPE) + np.tile(ACROSS, STRIPES)
    noise = NOISE * rng.standard_normal(truth.shape)
    if factor:
        values = truth * (1 + column[None, :] / MEAN) * (1 + noise / MEAN)
    else:
        values = truth + column[None, :] + noise
    wrong = rng.random(truth.shape) < WRONG_SHARE
    size = rng.uniform(*WRONG_SIZE, truth.shape) * rng.choice([-1.0, 1.0], truth.shape)
    values = np.where(wrong, values + size, values)
    values[rng.random(truth.shape) < EMPTY_SHARE] = np.nan
    wrong &= np.isfinite(values)
    return SimpleNamespace(map=values, logged=logged, column=column, wrong=wrong, off=np.where(wrong, size, 0.0))


def scan_90(rng, T, offset, **how):
    """A 90 deg scan: the mask is turned a quarter turn counter-clockwise, then scanned."""
    s = scan(rng, np.rot90(area(T, *offset), 1), **how)
    s.own = s.map  # as the tool recorded it: stripes are columns
    s.map = np.rot90(s.own, -1)  # turned back: stripes are rows, not yet placed
    s.wrong, s.off = np.rot90(s.wrong, -1), np.rot90(s.off, -1)
    return s


def sd(values):
    return float(np.nanstd(values))


def mean(values, axis):
    """Mean that skips empty cells. NaN where every cell is empty."""
    filled = np.isfinite(values)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(filled, values, 0.0).sum(axis=axis) / filled.sum(axis=axis)


def centred(values):
    return values - tm.median(values)


def stripe_medians(E, axis):
    """Median of E over all cells of every stripe. The stripes run along `axis`."""
    E = E if axis == 0 else E.T
    return np.nanmedian(E.reshape(E.shape[0], STRIPES, STRIPE), axis=(0, 2))


def solve_pairs(T, zero, ninety, reach=REACH, full_search=(0,)):
    """Place and solve every pair. Returns one record per pair."""
    out = []
    truth = centred(np.where(np.isfinite(area(T)), area(T), np.nan))
    for p, (A, B) in enumerate(zip(zero, ninety)):
        shift, surface = tm.find_shift(A.map, B.map, reach)
        placed = tm.shifted(B.map, *shift)
        pair = tm.pair_map(A.map, placed)
        error = centred(pair.F - truth)
        binned = centred(tm.bin_map(pair.F, BIN) - tm.bin_map(np.where(np.isfinite(pair.F), truth, np.nan), BIN))
        wrong_B = tm.shifted(B.wrong.astype(float), *shift) == 1
        planted = (A.wrong | wrong_B) & np.isfinite(A.map - placed)
        # By how much the two values of a cell disagree because of the wrong values put in.
        off = np.abs(A.off - np.nan_to_num(tm.shifted(B.off, *shift)))
        kept = planted & np.isfinite(pair.F)
        in_one, in_both = kept & ~(A.wrong & wrong_B), kept & A.wrong & wrong_B
        out.append(SimpleNamespace(
            shift=shift, surface=surface, placed=placed, pair=pair, error=error,
            error_sd=sd(error), error_sd_binned=sd(binned), planted=int(planted.sum()),
            caught=int((planted & ~np.isfinite(pair.F)).sum()),
            kept_one=int(in_one.sum()), kept_one_off=(float(off[in_one].min()), float(off[in_one].max())),
            kept_both=int(in_both.sum()), kept_both_off=[float(v) for v in np.sort(off[in_both])],
            filled=int(np.isfinite(pair.F).sum()),
        ))  # fmt: skip
    return out, truth


def constants_by_round(A, placed, true_a, true_b, rounds=4):
    """Error of the constants after each round, with medians, and with means in one pass."""
    D = tm.drop_short_lines(A - placed)
    a, b = np.zeros(D.shape[1]), np.zeros(D.shape[0])
    rows = []
    for n in range(1, rounds + 1):
        new_a = tm.median(D + b[:, None], axis=0)
        new_b = tm.median(new_a[None, :] - D, axis=1)
        change = max(np.nanmax(np.abs(new_a - a)), np.nanmax(np.abs(new_b - b)))
        a, b = new_a, new_b
        rows.append((n, float(change), sd(centred(a - true_a)), sd(centred(b - true_b))))
    mean_a = mean(D, axis=0)
    mean_b = mean(mean_a[None, :] - D, axis=1)
    return rows, (sd(centred(mean_a - true_a)), sd(centred(mean_b - true_b)))


def placed_constants(scan90, shift):
    """The row constants of a 90 deg scan, moved with the scan to the 0 deg grid."""
    return tm.shifted(scan90.column[:, None], shift[0], 0)[:, 0]


def half_cell(seed):
    """One pair twice: the 90 deg scan off by whole cells, then a further half cell down and right.

    Both cases use the same true map, constants and noise. The true map is made
    in half cells, and a tile is the mean of 2 x 2 of them.
    """
    cases = []
    for extra in (0, 1):
        rng = np.random.default_rng(seed + 300)
        parts = true_map(rng, parts=2)
        A = scan(rng, area(tiles(parts)))
        B = scan(rng, np.rot90(area(tiles(parts, extra, extra), *OFFSETS[0]), 1))
        turned = np.rot90(B.map, -1)
        shift, _ = tm.find_shift(A.map, turned, REACH)
        pair = tm.pair_map(A.map, tm.shifted(turned, *shift))
        truth = centred(area(tiles(parts)))
        binned = tm.bin_map(pair.F, BIN) - tm.bin_map(np.where(np.isfinite(pair.F), truth, np.nan), BIN)
        cases.append(SimpleNamespace(
            shift=shift, sd=pair.sd, error=sd(centred(pair.F - truth)), error_binned=sd(centred(binned)),
        ))  # fmt: skip
    return cases


def run(seed=1):
    rng = np.random.default_rng(seed)
    r = SimpleNamespace(example=example_3x3())
    T = true_map(rng)
    r.T = T
    zero = [scan(rng, area(T)) for _ in OFFSETS]
    ninety = [scan_90(rng, T, offset) for offset in OFFSETS]
    r.zero, r.ninety = zero, ninety

    # Sections 5 to 7: one pair, placed and solved.
    r.pairs, r.truth = solve_pairs(T, zero, ninety)
    first = r.pairs[0]
    r.wrong_turn = tm.find_shift(zero[0].map, np.rot90(ninety[0].own, 1), REACH)
    r.true_a = zero[0].column
    r.true_b = placed_constants(ninety[0], first.shift)
    r.rounds = constants_by_round(zero[0].map, first.placed, r.true_a, r.true_b)

    # Section 8: raw, median-subtracted and median-divided inputs.
    def per_stripe(values, how):
        blocks = values.reshape(SIDE, STRIPES, STRIPE)
        middle = np.repeat(np.nanmedian(blocks, axis=(0, 2)), STRIPE)[None, :]
        return values - middle if how == "subtract" else values / middle

    A, B_own = zero[0].map, ninety[0].own
    turned = lambda own: tm.shifted(np.rot90(own, -1), *first.shift)  # noqa: E731
    subtracted = tm.pair_map(per_stripe(A, "subtract"), turned(per_stripe(B_own, "subtract")))
    r.same_subtracted = float(np.nanmax(np.abs(subtracted.F - first.pair.F)))
    r.same_subtracted_sd = sd(subtracted.F - first.pair.F)
    log_raw = tm.pair_map(np.log(A), np.log(turned(B_own)))
    log_divided = tm.pair_map(np.log(per_stripe(A, "divide")), np.log(turned(per_stripe(B_own, "divide"))))
    r.same_divided = float(np.nanmax(np.abs(log_divided.F - log_raw.F)))
    middle = float(np.nanmedian(area(T)))
    r.models = {}
    rng_f = np.random.default_rng(seed + 100)
    A_f = scan(rng_f, area(T), factor=True)
    B_f = scan_90(rng_f, T, OFFSETS[0], factor=True)
    for name, (a_map, b_map) in {
        "adds": (A, first.placed),
        "multiplies": (A_f.map, tm.shifted(B_f.map, *OFFSETS[0])),
    }.items():
        plain = tm.pair_map(a_map, b_map)
        logs = tm.pair_map(np.log(a_map), np.log(b_map))
        as_cd = middle * (np.exp(logs.F) - 1)
        r.models[name] = SimpleNamespace(
            plain_sd=plain.sd, log_sd=middle * logs.sd,
            plain_error=sd(centred(plain.F - r.truth)), log_error=sd(centred(as_cd - r.truth)),
            between=sd(centred(plain.F - as_cd)),
        )  # fmt: skip

    # Section 9: three pairs.
    maps = [p.pair.F for p in r.pairs]
    r.mean, r.cell_sd, r.repeat = tm.combine(maps)
    r.mean_error = sd(centred(r.mean - r.truth))
    binned = [tm.bin_map(m, BIN) for m in maps]
    r.binned = binned
    r.mean_b, r.cell_sd_b, r.repeat_b = tm.combine(binned)
    r.truth_b = tm.bin_map(np.where(np.isfinite(r.mean), r.truth, np.nan), BIN)
    r.mean_error_b = sd(centred(r.mean_b - centred(r.truth_b)))
    r.raw_repeat = tm.combine([s.map for s in zero])[2]
    r.raw_repeat_b = tm.combine([tm.bin_map(s.map, BIN) for s in zero])[2]
    r.corrected_repeat = tm.combine([p.pair.A1 for p in r.pairs])[2]
    r.corrected_repeat_b = tm.combine([tm.bin_map(p.pair.A1, BIN) for p in r.pairs])[2]
    r.corrected_repeat_90 = tm.combine([p.pair.B1 for p in r.pairs])[2]

    # Section 10: residuals.
    r.residual, r.lines, r.true_lines, stripe = [], [], [], []
    for p, s in zip(r.pairs, zero):
        E = s.map - r.mean
        r.residual.append(E)
        r.lines.append(tm.median(E, axis=0))
        stripe.append(stripe_medians(E, axis=0))
        r.true_lines.append(s.column)
    for p, s in zip(r.pairs, ninety):
        E = s.map - tm.shifted(r.mean, -p.shift[0], -p.shift[1])  # in the scan's own rows
        r.residual.append(tm.shifted(E, *p.shift))  # shown on the 0 deg grid
        r.lines.append(tm.median(E, axis=1))
        stripe.append(stripe_medians(E, axis=1))
        r.true_lines.append(s.column)
    r.line_error = [sd(centred(e - t)) for e, t in zip(r.lines, r.true_lines)]
    r.common = [float(tm.median(e - t)) for e, t in zip(r.lines, r.true_lines)]
    r.stripe = np.array(stripe)
    r.logged = np.array([s.logged for s in zero + ninety])
    r.across = np.nanmedian(
        np.array([e.reshape(STRIPES, STRIPE) - v[:, None] for e, v in zip(r.lines, r.stripe)]), axis=(0, 1)
    )

    def fit(x, y):
        slope, constant = np.polyfit(x.ravel(), y.ravel(), 1)
        return float(slope), float(constant)

    r.slope, r.constant = fit(r.logged, r.stripe)
    r.stripe_sd = sd(r.stripe - r.stripe.mean(axis=1, keepdims=True))
    r.left_one_out = []
    for k in range(len(r.stripe)):
        others = [n for n in range(len(r.stripe)) if n != k]
        slope, constant = fit(r.logged[others], r.stripe[others])
        rest = r.stripe[k] - slope * r.logged[k] - constant
        r.left_one_out.append((slope, sd(r.stripe[k] - r.stripe[k].mean()), float(np.sqrt(np.mean(rest**2)))))

    # A seventh scan, used nowhere above, corrected with the fit alone.
    new = scan(np.random.default_rng(seed + 200), area(T))
    correction = np.repeat(r.slope * new.logged, STRIPE) + np.tile(r.across, STRIPES)
    r.new = new
    r.new_before = centred(new.map - r.truth)
    r.new_after = centred(new.map - correction[None, :] - r.truth)
    new_ok = ~new.wrong
    r.new_sd = (
        sd(tm.bin_map(np.where(new_ok, r.new_before, np.nan), BIN)),
        sd(tm.bin_map(np.where(new_ok, r.new_after, np.nan), BIN)),
    )

    # Section 11: an error with the same shape along every stripe, and the checks.
    rows = np.arange(SIDE)
    r.along = 0.5 * np.sin(2 * np.pi * rows / SIDE)
    r.with_along = tm.pair_map(zero[0].map + r.along[:, None], first.placed)
    r.along_error = centred(r.with_along.F - r.truth)
    r.along_profile = tm.median(r.along_error, axis=1)
    # A drift during every stripe. Odd stripes are scanned downward, even stripes upward.
    odd = (np.arange(SIDE) // STRIPE) % 2 == 0  # columns of the 1st, 3rd, ... stripe
    time = np.where(odd[None, :], rows[:, None], SIDE - 1 - rows[:, None]) / SIDE
    r.drift = tm.pair_map(zero[0].map + DRIFT * time, first.placed)
    r.drift_error = sd(centred(r.drift.F - r.truth))
    r.odd_even = tm.median(r.drift.d[:, odd], axis=1) - tm.median(r.drift.d[:, ~odd], axis=1)
    seen = np.isfinite(r.odd_even)
    r.odd_even_slope = float(np.polyfit(rows[seen], r.odd_even[seen], 1)[0] * SIDE)
    plain = tm.median(first.pair.d[:, odd], axis=1) - tm.median(first.pair.d[:, ~odd], axis=1)
    r.odd_even_plain = float(np.polyfit(rows[seen], plain[seen], 1)[0] * SIDE)

    same_0 = zero[0].map - zero[1].map
    same_90 = r.pairs[0].placed - r.pairs[1].placed
    r.noise = [
        float(tm.robust_sd(same_0 - tm.median(same_0, axis=0)[None, :]) / np.sqrt(2)),
        float(tm.robust_sd(same_90 - tm.median(same_90, axis=1)[:, None]) / np.sqrt(2)),
    ]
    r.expected_d = float(np.hypot(*r.noise))
    d1, d2 = r.pairs[0].pair.d, r.pairs[1].pair.d
    both = np.isfinite(d1) & np.isfinite(d2)
    r.d_correlation = float(np.corrcoef(d1[both], d2[both])[0, 1])

    # Section 7.3: the 90 deg scan a further half cell off.
    r.half_cell = half_cell(seed)
    return r


def table(values, digits=0):
    return "\n".join("    " + "  ".join(f"{v:7.{digits}f}" for v in row) for row in np.atleast_2d(values))


def report(r):
    e = r.example
    print("1. The 3 x 3 example")
    for name in ("T", "A", "B", "D", "P", "Q"):
        print(f"  {name}\n{table(getattr(e, name))}")
    print(f"  true a {e.a}   true b {e.b}")
    print(f"  fitted a {e.pair.a}   fitted b {e.pair.b}   rounds {e.pair.rounds}")
    print(f"  A' = A - a\n{table(e.pair.A1)}\n  B' = B - b\n{table(e.pair.B1)}")
    print(f"  F\n{table(e.pair.F)}\n  T - median(T)\n{table(e.truth)}")
    print(f"  F equals T - median(T): {np.array_equal(e.pair.F, e.truth)}")
    print(f"  F from P and Q equals F from A and B: {np.array_equal(e.from_PQ, e.pair.F)}")

    print(f"\n2. Simulated scans: {SIDE} x {SIDE} cells, {STRIPES} stripes of {STRIPE} cells, noise SD {NOISE}")
    print(f"  SD of the true map {sd(area(r.T)):.3f}")
    for k, s in enumerate(r.zero + r.ninety):
        kind = "0 deg " if k < 3 else "90 deg"
        print(
            f"  scan {k + 1} ({kind}): SD of its line constants {sd(s.column):.3f}, "
            f"cells with a value {int(np.isfinite(s.map).sum())}, with a wrong value {int(s.wrong.sum())}"
        )

    print("\n3. Placing the 90 deg scan (shift in cells: down, right)")
    for k, (p, true) in enumerate(zip(r.pairs, OFFSETS)):
        flat = np.sort(p.surface[np.isfinite(p.surface)])
        print(f"  pair {k + 1}: found {p.shift}, true {true}, smallest SD {flat[0]:.4f}, next {flat[1]:.4f}, largest {flat[-1]:.4f}")
    s = r.pairs[0].surface
    c = REACH
    y, x = r.pairs[0].shift
    print("  pair 1, SD around the smallest (rows: down -1, 0, +1; columns: right -1, 0, +1)")
    print(table(s[c + y - 1 : c + y + 2, c + x - 1 : c + x + 2], 4))
    (wy, wx), wrong = r.wrong_turn
    print(f"  pair 1 turned the wrong way: smallest SD {np.nanmin(wrong):.4f} at {(wy, wx)}, largest {np.nanmax(wrong):.4f}")

    print("\n4. Constants of pair 1 after each round (SD of fitted minus true, median removed)")
    for n, change, ea, eb in r.rounds[0]:
        print(f"  round {n}: largest change {change:.4f}, error of a {ea:.4f}, error of b {eb:.4f}")
    print(f"  means instead of medians, one pass: error of a {r.rounds[1][0]:.4f}, error of b {r.rounds[1][1]:.4f}")

    print("\n5. Pair maps")
    for k, p in enumerate(r.pairs):
        print(
            f"  pair {k + 1}: rounds {p.pair.rounds}, limit for a wrong value {p.pair.limit:.4f}, "
            f"cells left out {p.pair.left_out} (cells with a wrong value {p.planted}, of these left out {p.caught})"
        )
        print(
            f"          cells with a wrong value that stayed: {p.kept_one} wrong in one scan, off by "
            f"{p.kept_one_off[0]:.2f} to {p.kept_one_off[1]:.2f}; {p.kept_both} wrong in both scans, "
            f"the two differ by {', '.join(f'{v:.2f}' for v in p.kept_both_off)}"
        )
        print(f"          SD of d after that {p.pair.sd:.4f}, cells in F {p.filled}")
        print(f"          SD of F minus truth: {p.error_sd:.4f} per cell, {p.error_sd_binned:.4f} per 100 um bin")
    print(f"  expected per cell, noise / sqrt(2): {NOISE / np.sqrt(2):.4f}")

    print("\n6. Raw, median-subtracted and median-divided inputs (pair 1)")
    print(
        f"  F from raw and from median-subtracted maps: largest difference {r.same_subtracted:.4f}, "
        f"SD of the difference {r.same_subtracted_sd:.4f}"
    )
    print(f"  largest difference between log F from raw and from median-divided maps: {r.same_divided:.2e}")
    for name, m in r.models.items():
        print(
            f"  tool {name}: SD of d {m.plain_sd:.4f} (plain) {m.log_sd:.4f} (log); error of F "
            f"{m.plain_error:.4f} (plain) {m.log_error:.4f} (log); SD between the two maps {m.between:.4f}"
        )

    print("\n7. Three pairs")
    print(f"  repeatability of a pair map: {r.repeat:.4f} per cell, {r.repeat_b:.4f} per 100 um bin")
    print(f"  SD of the mean map minus truth: {r.mean_error:.4f} per cell, {r.mean_error_b:.4f} per 100 um bin")
    print(f"  repeatability / sqrt(3): {r.repeat / np.sqrt(3):.4f} per cell, {r.repeat_b / np.sqrt(3):.4f} per 100 um bin")
    print(f"  repeatability of a raw 0 deg scan: {r.raw_repeat:.4f} per cell, {r.raw_repeat_b:.4f} per 100 um bin")
    print(f"  repeatability of a corrected 0 deg scan A': {r.corrected_repeat:.4f} per cell, {r.corrected_repeat_b:.4f} per 100 um bin")
    print(f"  repeatability of a corrected 90 deg scan B': {r.corrected_repeat_90:.4f} per cell")

    print("\n8. Residual maps")
    for k, (err, level) in enumerate(zip(r.line_error, r.common)):
        print(f"  scan {k + 1}: line medians of the residual minus true constants: SD {err:.4f}, median {level:.3f}")
    print(f"  offsets across a stripe, fitted: {np.round(r.across - r.across.mean(), 3)}")
    print(f"  offsets across a stripe, true:   {np.round(ACROSS - ACROSS.mean(), 3)}")
    print(f"  fit of stripe value on logged value, all six scans: slope {r.slope:.4f} (true {SLOPE}), constant {r.constant:.3f}")
    print(f"  SD of the stripe values within a scan: {r.stripe_sd:.4f}")
    for k, (slope, before, after) in enumerate(r.left_one_out):
        print(f"  scan {k + 1} left out: slope from the other five {slope:.4f}, SD of its stripe values {before:.4f}, after the fit {after:.4f}")
    print(f"  a seventh 0 deg scan, per 100 um bin: SD of scan minus truth {r.new_sd[0]:.4f}, after the correction {r.new_sd[1]:.4f}")

    print("\n9. An error with the same shape along every stripe of the 0 deg scan (amplitude 0.5)")
    p = r.pairs[0]
    print(f"  SD of d: {p.pair.sd:.4f} without it, {r.with_along.sd:.4f} with it; cells left out {p.pair.left_out} and {r.with_along.left_out}")
    print(f"  SD of F minus truth: {p.error_sd:.4f} without it, {sd(r.along_error):.4f} with it")
    print(f"  SD of (row medians of the error minus the added error): {sd(centred(r.along_profile - r.along)):.4f}")

    print(f"\n10. A drift of {DRIFT} from the start to the end of every 0 deg stripe (odd stripes down, even up)")
    print(f"  SD of d {r.drift.sd:.4f}, SD of F minus truth {r.drift_error:.4f}")
    print(
        f"  row medians of d, odd stripes minus even stripes: change from first to last row "
        f"{r.odd_even_slope:.3f} (expected {2 * DRIFT:.3f}); without the drift {r.odd_even_plain:.3f}"
    )

    print("\n11. Checks")
    print(f"  noise of one scan from two scans of the same angle: {r.noise[0]:.4f} (0 deg), {r.noise[1]:.4f} (90 deg)")
    print(f"  expected SD of d: {r.expected_d:.4f}; found: {', '.join(f'{p.pair.sd:.4f}' for p in r.pairs)}")
    print(f"  correlation of d between pair 1 and pair 2: {r.d_correlation:.4f}")

    print("\n12. The 90 deg scan a further half cell off, down and right (true map made in half cells)")
    for name, c in zip(("whole cells only  ", "half a cell further"), r.half_cell):
        print(
            f"  {name}: shift found {c.shift}, SD of d {c.sd:.4f}, SD of F minus truth "
            f"{c.error:.4f} per cell, {c.error_binned:.4f} per 100 um bin"
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--figures", metavar="DIR", help="also write the figures of the page into DIR")
    parser.add_argument("--language", choices=["en", "ko"], default="en", help="language of the figure labels")
    args = parser.parse_args()
    results = run()
    report(results)
    if args.figures:
        import truth_map_figures

        truth_map_figures.write(results, Path(args.figures), args.language)


if __name__ == "__main__":
    main()
