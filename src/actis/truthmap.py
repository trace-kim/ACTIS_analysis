"""CD fluctuation map from pairs of a 0° scan and a 90° scan of the same area.

Every scan has one unknown offset per stripe. In a 0° scan the stripes run
down the columns of the map, so

    A(r, c) = T(r, c) + a(c) + noise

and in a 90° scan, turned back onto the 0° scan, they run along the rows:

    B(r, c) = T(r, c) + b(r) + noise

T, the map without the offsets, cancels in D = A - B = a(c) - b(r). Column
medians of D give a, row medians of a(c) - D give b, and (A - a + B - b) / 2
is T up to one constant, which no pair can determine; the map is given with
median 0. docs/truth-map-intro-ko.html explains every step.

Input: one .npz per scan, made from the results of actis.stripes on the
workstation (docs/truth-map-handoff.md says how). It holds the scan's tile
values on a grid of cells in the scan's own frame, stripes running down the
columns, and the size of a cell:

    values_<method>   float array (rows, columns), NaN where a cell has no value
    cell_um           [along the stripe, across it]: the size of one cell in um
    stripe            optional, int array (columns,): the stripe of every column

Each pair is solved alone. The pair's map lies on the grid of its 0° scan; the
maps of the other pairs are placed onto the grid of the first pair's 0° scan
and averaged there. Every scan is then compared with that mean map, which gives
its offsets line by line, for fitting against the equipment's own records.

Output, in the folder given (maps as float32, NaN where empty):

    summary.json      turn and offset of every pair, the search records, warnings,
                      and per method the SD of d per pair and the repeatability
    offsets.csv       every scan's offset per line (column of a 0° scan, row of a
                      turned 90° scan) against the mean map, with its stripe
    alignment.npz     per search: the correlation at every shift (<name>_correlation)
    alignment.png     and the score around the best (<name>_surface)
    <method>/pair<k>.npz   every stage of pair k on its 0° grid: A, A_median_subtracted
                      (A minus every stripe's median, for comparison), B (the 90°
                      scan turned and placed), D = A - B, a, b, A1 = A - a, B1 = B - b,
                      d = A1 - B1, left_out (the cells the cut left out), F
    <method>/pair<k>.png   the same as pictures
    <method>/maps.npz the pair maps on the first pair's grid, their mean and per-cell
    <method>/maps.png SD, and the same in blocks of --bin-um
    <method>/residuals.npz  every raw scan minus the mean map, on the first pair's grid
    <method>/residuals.png
"""

import argparse
import csv
import json
import math
import sys
import time
import warnings
from dataclasses import dataclass
from pathlib import Path

import numpy as np

# A cell is left out when its two corrected values differ by more than CUT
# robust SDs from their median difference.
CUT = 4.0
# The constants are refitted until none changes by more than TOLERANCE x the
# robust SD of the difference of the corrected maps, or for MAX_ROUNDS.
TOLERANCE = 1e-3
MAX_ROUNDS = 30
# A column or row holding fewer cells than this gets no constant.
MIN_CELLS = 20
# Rounds of the constant fit for every shift a search tries.
SEARCH_ROUNDS = 3
# Ways a 90° scan can lie back on its 0° scan: the numpy.rot90 count, and whether the scan
# is first mirrored along its stripes (its rows reversed). Two scans built the same way
# need no mirror; "auto" tries all four and keeps the best.
TURNS = {"ccw": (1, False), "cw": (-1, False), "ccw-mirrored": (1, True), "cw-mirrored": (-1, True)}
# Default shift search: this far in um from the start, in each direction.
REACH_UM = 500.0
# The correlated differences are clipped at this many robust SDs, so stripe edges and wrong
# cells do not rule the correlation, and the best shift is refined this many cells around.
CLIP = 3.0
REFINE_STEPS = 2
# A correlation peak fewer robust SDs than this above the other shifts gets a warning.
# On simulated maps the right turn gave 6 to 7, the wrong one 3 to 4.
WEAK_Z = 5.0
BIN_UM = 100.0
# The shift search looks at a central window of a map of more cells than this.
SEARCH_CELLS = 2_000_000


# --- Statistics that skip empty cells ---------------------------------------------------------


def nanmedian(values, axis=None):
    """Median that skips NaN, by sorting. NaN where a line has no value."""
    values = np.asarray(values, dtype=np.float64)
    if axis is None:
        values, axis = values.ravel(), 0
    ordered = np.sort(values, axis=axis)  # NaN sort to the end
    count = np.isfinite(values).sum(axis=axis)
    low = np.clip((count - 1) // 2, 0, None)
    high = np.clip(count // 2, 0, None)
    low_v = np.take_along_axis(ordered, np.expand_dims(low, axis), axis=axis)
    high_v = np.take_along_axis(ordered, np.expand_dims(high, axis), axis=axis)
    middle = np.squeeze((low_v + high_v) / 2, axis=axis)
    return np.where(count > 0, middle, np.nan)


def robust_sd(values):
    """1.4826 x the median distance from the median: the SD for normal values."""
    v = np.asarray(values, dtype=np.float64)
    v = v[np.isfinite(v)]
    if not v.size:
        return math.nan
    return float(1.4826 * np.median(np.abs(v - np.median(v))))


# --- One pair ---------------------------------------------------------------------------------


def drop_short_lines(D, least=MIN_CELLS):
    """D with every column and row that holds fewer than `least` cells emptied."""
    D = D.copy()
    while True:
        filled = np.isfinite(D)
        in_column, in_row = filled.sum(axis=0), filled.sum(axis=1)
        columns = (in_column > 0) & (in_column < least)
        rows = (in_row > 0) & (in_row < least)
        if not columns.any() and not rows.any():
            return D
        D[:, columns] = np.nan
        D[rows, :] = np.nan


def line_constants(D, max_rounds=MAX_ROUNDS, tolerance=TOLERANCE):
    """The constants a (per column) and b (per row) with D = a[c] - b[r] + noise.

    Returns a, b and the rounds used. The first round is the column medians of
    D and the row medians of a - D; later rounds take the column medians of
    D + b, which hold no row constant, so missing cells shift no column. a and
    b share one undetermined constant.
    """
    a, b = np.zeros(D.shape[1]), np.zeros(D.shape[0])
    rounds = 0
    for rounds in range(1, max_rounds + 1):
        new_a = nanmedian(D + b[:, None], axis=0)
        new_b = nanmedian(new_a[None, :] - D, axis=1)
        change = max(_nanmax(np.abs(new_a - a)), _nanmax(np.abs(new_b - b)))
        a, b = new_a, new_b
        if change <= tolerance * robust_sd(D - a[None, :] + b[:, None]):
            break
    return a, b, rounds


def _nanmax(values):
    finite = values[np.isfinite(values)]
    return float(finite.max()) if finite.size else 0.0


@dataclass
class Pair:
    """The map of one pair and what it was made from, all on the 0° grid."""

    F: np.ndarray  # the map, median 0
    D: np.ndarray  # A - B on every cell both hold
    a: np.ndarray  # constant of every column of the 0° scan
    b: np.ndarray  # constant of every row of the 90° scan
    A1: np.ndarray  # 0° scan minus its constants, on the cells used
    B1: np.ndarray  # 90° scan minus its constants, on the cells used
    sd: float  # robust SD of A1 - B1
    limit: float  # a cell was left out beyond this distance of A1 - B1 from its median
    wrong: np.ndarray  # the cells left out by that limit
    cells: int  # cells in F
    rounds: int

    @property
    def left_out(self):
        return int(self.wrong.sum())

    @property
    def d(self):
        return self.A1 - self.B1


def pair_map(A, B, cut=CUT, least=MIN_CELLS):
    """The map of a 0° scan A and a 90° scan B lying on the same grid."""
    both = A - B
    D = drop_short_lines(both, least)
    if not np.isfinite(D).any():
        raise ValueError("The two scans share no column or row with enough cells")
    a, b, _ = line_constants(D)
    d = D - a[None, :] + b[:, None]
    middle = float(nanmedian(d))
    limit = cut * robust_sd(d)
    wrong = np.abs(d - middle) > limit
    D = drop_short_lines(np.where(wrong, np.nan, D), least)
    a, b, rounds = line_constants(D)
    used = np.isfinite(D)
    A1 = np.where(used, A - a[None, :], np.nan)
    B1 = np.where(used, B - b[:, None], np.nan)
    F = (A1 + B1) / 2
    return Pair(
        F=F - nanmedian(F),
        D=both,
        a=a,
        b=b,
        A1=A1,
        B1=B1,
        sd=robust_sd(A1 - B1),
        limit=limit,
        wrong=wrong,
        cells=int(used.sum()),
        rounds=rounds,
    )


# --- Placing one map onto another's grid ------------------------------------------------------


@dataclass
class Scan:
    """One scan: its maps, the size of a cell, and the stripe of every column."""

    name: str
    values: dict  # method -> (rows, columns), stripes down the columns
    cell_um: tuple  # (along the stripe, across it)
    stripe: np.ndarray = None  # (columns,) or None

    @classmethod
    def load(cls, path, name=None):
        path = Path(path)
        with np.load(path) as data:
            values = {
                key[len("values_") :]: np.asarray(data[key], dtype=np.float64)
                for key in data.files
                if key.startswith("values_")
            }
            if not values and "values" in data.files:
                values = {"values": np.asarray(data["values"], dtype=np.float64)}
            if not values:
                raise ValueError(f"{path} holds no values_<method> array")
            if "cell_um" not in data.files:
                raise ValueError(f"{path} holds no cell_um")
            cell = tuple(float(v) for v in np.ravel(data["cell_um"]))
            stripe = np.asarray(data["stripe"], dtype=np.int64) if "stripe" in data.files else None
        shapes = {v.shape for v in values.values()}
        if len(shapes) != 1 or len(next(iter(shapes))) != 2:
            raise ValueError(f"The values of {path} are not 2-D arrays of one shape: {sorted(shapes)}")
        if len(cell) != 2 or min(cell) <= 0:
            raise ValueError(f"cell_um of {path} is not two positive sizes: {cell}")
        columns = next(iter(shapes))[1]
        if stripe is not None and stripe.shape != (columns,):
            raise ValueError(f"stripe of {path} has {stripe.size} entries for {columns} columns")
        return cls(name or path.stem, values, cell, stripe)

    def methods(self):
        return list(self.values)




def turned(values, cell_um, turn):
    """A map turned by `turn` quarter turns, its cell size, and its own line of every row and column.

    The lines are the scan's own columns, the stripes' direction: after a
    quarter turn they are rows. Returns (values, cell, line_of_row,
    line_of_column), with -1 where an index is not a line.
    """
    columns = values.shape[1]
    out = np.rot90(values, turn)
    lines = np.arange(columns)
    if turn % 2 == 0:
        cell = tuple(cell_um)
        line_of_column = lines if turn % 4 == 0 else lines[::-1]
        line_of_row = np.full(out.shape[0], -1)
    else:
        cell = (cell_um[1], cell_um[0])
        # rot90 by +1 puts the last column on the first row; by -1 the first.
        line_of_row = lines[::-1] if turn % 4 == 1 else lines
        line_of_column = np.full(out.shape[1], -1)
    return out, cell, line_of_row, line_of_column


def oriented(values, cell_um, turn):
    """A scan as it lies on a 0° grid: unchanged for turn None, else as TURNS[turn] says.

    Returns what turned() returns. Mirroring reverses the rows only, so the
    scan's lines (its columns) stay the same.
    """
    if turn is None:
        return turned(values, cell_um, 0)
    count, mirrored = TURNS[turn]
    return turned(values[::-1] if mirrored else values, cell_um, count)


def sample_indices(count, cell, offset, own_count, own_cell):
    """For every grid line, the index of the map line under its centre, or -1."""
    centres = (np.arange(count) + 0.5) * cell - offset
    index = np.floor(centres / own_cell).astype(np.int64)
    return np.where((index >= 0) & (index < own_count), index, -1)


def middle_offset(count, cell, offset, own_count, own_cell):
    """The middle of the range of offsets that place a map's lines as `offset` does.

    Every offset in that range gives the same grid (nearest cell), so the
    middle is the best guess of where the map really lies.
    """
    centres = (np.arange(count) + 0.5) * cell
    index = np.floor((centres - offset) / own_cell)
    inside = (index >= 0) & (index < own_count)
    if not inside.any():
        return offset
    low = np.max(centres[inside] - (index[inside] + 1) * own_cell)
    high = np.min(centres[inside] - index[inside] * own_cell)
    return float((low + high) / 2)


def on_grid(values, cell_um, offset_um, shape, grid_cell_um):
    """`values` (already turned) laid on a grid of `shape` cells of `grid_cell_um`.

    Every grid cell takes the value of the map cell under its centre (nearest
    cell, no mixing), NaN where the map does not reach. Returns the grid and
    the map row and column of every grid row and column (-1 outside).
    """
    rows = sample_indices(shape[0], grid_cell_um[0], offset_um[0], values.shape[0], cell_um[0])
    columns = sample_indices(shape[1], grid_cell_um[1], offset_um[1], values.shape[1], cell_um[1])
    out = np.full(shape, np.nan)
    r, c = rows >= 0, columns >= 0
    if r.any() and c.any():
        out[np.ix_(r, c)] = values[np.ix_(rows[r], columns[c])]
    return out, rows, columns


def block_mean(values, size):
    """Mean of every size x size block of cells, skipping NaN; NaN for an empty block."""
    if size <= 1:
        return values
    rows, columns = (-(-n // size) for n in values.shape)
    padded = np.full((rows * size, columns * size), np.nan)
    padded[: values.shape[0], : values.shape[1]] = values
    blocks = padded.reshape(rows, size, columns, size)
    filled = np.isfinite(blocks)
    with np.errstate(invalid="ignore", divide="ignore"):
        mean = np.where(filled, blocks, 0).sum(axis=(1, 3)) / filled.sum(axis=(1, 3))
    return mean


def _pair_score(A, B, least):
    """Robust SD of A - B after fitting a column and a row constant: small where B lies right."""
    D = drop_short_lines(A - B, least)
    if np.isfinite(D).sum() < 4 * least:
        return math.nan
    a, b, _ = line_constants(D, max_rounds=SEARCH_ROUNDS, tolerance=0)
    return robust_sd(D - a[None, :] + b[:, None])


def _map_score(A, B, least):
    """Robust SD of A - B: small where B lies right, for maps without stripe constants."""
    D = A - B
    if np.isfinite(D).sum() < 4 * least:
        return math.nan
    return robust_sd(D)


def _search(A, cell_a, B, cell_b, start_um, steps, step_um, score, least):
    """Score every shift start + (i, j) x step for |i|, |j| <= steps. Returns the best and the surface."""
    surface = np.full((2 * steps + 1, 2 * steps + 1), np.nan)
    for i in range(-steps, steps + 1):
        for j in range(-steps, steps + 1):
            offset = (start_um[0] + i * step_um[0], start_um[1] + j * step_um[1])
            placed, _, _ = on_grid(B, cell_b, offset, A.shape, cell_a)
            surface[i + steps, j + steps] = score(A, placed, least)
    if not np.isfinite(surface).any():
        raise ValueError("No shift in the search range leaves the two maps enough common cells")
    i, j = np.unravel_index(np.nanargmin(surface), surface.shape)
    best = (start_um[0] + (i - steps) * step_um[0], start_um[1] + (j - steps) * step_um[1])
    return best, surface


def _slopes(values):
    """Differences to the next cell down and to the next cell right, clipped, 0 where missing.

    Along a stripe the difference holds no stripe constant; across stripes it
    jumps at every stripe edge. Clipping at CLIP robust SDs keeps those jumps,
    and wrong cells, from ruling a correlation.
    """
    out = []
    for axis in (0, 1):
        step = np.diff(values, axis=axis, append=np.nan)
        reach = CLIP * robust_sd(step)
        if not math.isfinite(reach) or reach == 0:
            reach = 1.0
        step = np.clip(step - nanmedian(step), -reach, reach)
        out.append(np.where(np.isfinite(step), step, 0.0))
    return out


def correlate(A, B, reach):
    """Correlation of the cell-to-cell differences of A and B for every shift of B up to `reach` cells.

    A and B lie on one grid. Entry [i + reach, j + reach] belongs to B moved
    i cells down and j right, and is the mean product over the cells both
    hold, divided by the RMS of each map's differences, so 1 is a perfect match.
    """
    shape = [2 * n for n in A.shape]
    total = np.zeros((2 * reach + 1, 2 * reach + 1))
    for a, b in zip(_slopes(A), _slopes(B)):
        has_a, has_b = (a != 0).astype(float), (b != 0).astype(float)
        fa, fb = np.fft.rfft2(a, shape), np.fft.rfft2(b, shape)
        product = np.fft.irfft2(fa * np.conj(fb), shape)
        count = np.fft.irfft2(np.fft.rfft2(has_a, shape) * np.conj(np.fft.rfft2(has_b, shape)), shape)
        rows = np.arange(-reach, reach + 1) % shape[0]
        columns = np.arange(-reach, reach + 1) % shape[1]
        # product[s] sums a(x) b(x - s): B moved by +s.
        product, count = product[np.ix_(rows, columns)], np.round(count[np.ix_(rows, columns)])
        scale = np.sqrt(np.mean(a[a != 0] ** 2) * np.mean(b[b != 0] ** 2)) if has_a.any() and has_b.any() else 1.0
        with np.errstate(invalid="ignore", divide="ignore"):
            total += np.where(count > 0, product / np.maximum(count, 1) / scale, 0.0)
    return total / 2


def find_offset(A, cell_a, B, cell_b, reach_um=REACH_UM, start_um=None, kind="pair", least=MIN_CELLS,
                refine=REFINE_STEPS):
    """Where map B (already turned) lies on the grid of A.

    B is laid on A's grid, widened by the reach on every side, at `start_um`
    (default: the two maps' centres together). The cell-to-cell differences
    along both axes of the two maps are correlated for every whole-cell
    shift within the reach (correlate), and the best is refined cell by cell
    within `refine` cells by the score the method itself uses: the robust SD
    of A - B after fitting a column and a row constant (`kind` "pair": a 0°
    and a 90° scan), or of A - B as it is ("map": maps without stripe
    constants). Returns the offset in um and a record of the search.
    """
    score = _pair_score if kind == "pair" else _map_score
    if start_um is None:
        start_um = tuple((A.shape[k] * cell_a[k] - B.shape[k] * cell_b[k]) / 2 for k in range(2))
    if A.size > SEARCH_CELLS:
        # One offset holds for the whole map, so a central window finds it.
        tall = min(A.shape[0], max(1, round(math.sqrt(SEARCH_CELLS * A.shape[0] / A.shape[1]))))
        wide = min(A.shape[1], SEARCH_CELLS // tall)
        r0, c0 = (A.shape[0] - tall) // 2, (A.shape[1] - wide) // 2
        corner = (r0 * cell_a[0], c0 * cell_a[1])
        found, record = find_offset(
            A[r0 : r0 + tall, c0 : c0 + wide], cell_a, B, cell_b, reach_um,
            (start_um[0] - corner[0], start_um[1] - corner[1]), kind, least, refine,
        )
        found = (found[0] + corner[0], found[1] + corner[1])
        for key in ("start_um", "correlation_offset_um", "offset_um", "surface_start_um"):
            record[key] = [record[key][0] + corner[0], record[key][1] + corner[1]]
        record["window"] = {"rows": [r0, r0 + tall], "columns": [c0, c0 + wide]}
        return found, record
    reach = max(1, math.ceil(reach_um / min(cell_a)))
    wide = np.full((A.shape[0] + 2 * reach, A.shape[1] + 2 * reach), np.nan)
    wide[reach:-reach, reach:-reach] = A
    lift = (start_um[0] + reach * cell_a[0], start_um[1] + reach * cell_a[1])
    placed, _, _ = on_grid(B, cell_b, lift, wide.shape, cell_a)
    if not np.isfinite(placed).any():
        raise ValueError("The second map does not reach the first within the search range")
    surface = correlate(wide, placed, reach)
    i, j = np.unravel_index(np.argmax(surface), surface.shape)
    peak = float(surface[i, j])
    # How far the peak stands out: against the correlations of shifts at least 3 cells from it.
    far = np.ones(surface.shape, bool)
    far[max(0, i - 2) : i + 3, max(0, j - 2) : j + 3] = False
    others = surface[far]
    rest = float(np.median(others)) if others.size else 0.0
    spread = robust_sd(others) if others.size > 2 else math.nan
    found = (start_um[0] + (i - reach) * cell_a[0], start_um[1] + (j - reach) * cell_a[1])
    record = {
        "start_um": list(start_um), "reach_um": reach_um, "correlation_offset_um": list(found),
        "correlation_peak": peak, "correlation_next": float(others.max()) if others.size else None,
        "correlation_z": (peak - rest) / spread if spread and math.isfinite(spread) else None,
        "correlation_on_edge": bool({i, j} & {0, 2 * reach}),
    }
    level_start = found
    found, fine = _search(A, cell_a, B, cell_b, found, refine, cell_a, score, least)
    found = tuple(middle_offset(A.shape[k], cell_a[k], found[k], B.shape[k], cell_b[k]) for k in range(2))
    ordered = np.sort(fine[np.isfinite(fine)])
    where = np.unravel_index(np.nanargmin(fine), fine.shape)
    record.update(
        offset_um=list(found),
        best_score=float(ordered[0]),
        next_score=float(ordered[1]) if ordered.size > 1 else None,
        median_score=float(np.median(ordered)),
        # The refinement moving to its edge means the correlation pointed off the best shift.
        on_edge=bool(set(where) & {0, 2 * refine}) or record["correlation_on_edge"],
        # Not for JSON: the correlation for every shift, and the score around the best.
        correlation=surface,
        surface=fine,
        surface_start_um=list(level_start),
        surface_step_um=list(cell_a),
    )
    return found, record


def local_offsets(A, cell_a, B, cell_b, offset_um, blocks=2, steps=3, least=MIN_CELLS):
    """The best offset in each of blocks x blocks parts of A, within `steps` cells of `offset_um`.

    If the scans' scales or angles differ, the parts disagree: the offset found
    changes across the map. Returns one entry per part with its offset from
    `offset_um` in cells.
    """
    placed, _, _ = on_grid(B, cell_b, offset_um, A.shape, cell_a)
    filled = np.isfinite(A) & np.isfinite(placed)
    if not filled.any():
        return []
    rows = np.flatnonzero(filled.any(axis=1))
    columns = np.flatnonzero(filled.any(axis=0))
    row_edges = np.linspace(rows[0], rows[-1] + 1, blocks + 1).astype(int)
    column_edges = np.linspace(columns[0], columns[-1] + 1, blocks + 1).astype(int)
    out = []
    for i in range(blocks):
        for j in range(blocks):
            r0, r1 = row_edges[i], row_edges[i + 1]
            c0, c1 = column_edges[j], column_edges[j + 1]
            # The part alone, with B's offset taken from the part's own corner.
            here = (offset_um[0] - r0 * cell_a[0], offset_um[1] - c0 * cell_a[1])
            try:
                found, record = find_offset(A[r0:r1, c0:c1], cell_a, B, cell_b, steps * min(cell_a),
                                            start_um=here, least=least, refine=1)
            except ValueError:
                out.append({"rows": [int(r0), int(r1)], "columns": [int(c0), int(c1)], "shift_cells": None})
                continue
            out.append(
                {
                    "rows": [int(r0), int(r1)],
                    "columns": [int(c0), int(c1)],
                    "shift_cells": [round((found[k] - here[k]) / cell_a[k]) for k in range(2)],
                    "score": record["best_score"],
                }
            )
    return out


# --- Three pairs ------------------------------------------------------------------------------


def combine(maps):
    """Mean map, per-cell SD and repeatability of maps on one grid.

    Only cells every map holds are used, and each map's median over them is
    set to 0 first, since the constant of a pair map is not determined. The
    repeatability is the root mean square of the per-cell SD.
    """
    stack = np.array(maps, dtype=np.float64)
    common = np.isfinite(stack).all(axis=0)
    stack = np.where(common, stack, np.nan)
    stack = stack - np.array([nanmedian(m) for m in stack])[:, None, None]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # empty cells
        mean = np.nanmean(stack, axis=0)
        if len(maps) > 1 and common.any():
            sd = np.nanstd(stack, axis=0, ddof=1)
            repeat = float(np.sqrt(np.nanmean(sd**2)))
        else:
            sd, repeat = np.full(stack.shape[1:], np.nan), math.nan
    return mean, sd, repeat


def line_offsets(scan_on_grid, mean, line_of_index, axis):
    """Median of (scan - mean map) over the cells of every own line of the scan.

    `axis` 0: the lines are the grid's columns (a 0° scan); 1: its rows (a
    turned 90° scan). `line_of_index` gives the scan's own line of every grid
    column or row, -1 where none. Returns {line: (offset, cells)}.
    """
    E = scan_on_grid - mean
    out = {}
    lines = np.asarray(line_of_index)
    for line in np.unique(lines[lines >= 0]):
        part = E[:, lines == line] if axis == 0 else E[lines == line, :]
        cells = int(np.isfinite(part).sum())
        if cells:
            out[int(line)] = (float(nanmedian(part)), cells)
    return out


# --- The command ------------------------------------------------------------------------------


def stripe_median_subtracted(values, stripe):
    """A 0° scan minus the median of every stripe (every column without stripe numbers): for comparison."""
    out = np.full(values.shape, np.nan)
    groups = stripe if stripe is not None else np.arange(values.shape[1])
    for number in np.unique(groups):
        columns = groups == number
        out[:, columns] = values[:, columns] - nanmedian(values[:, columns])
    return out


def solve(pairs, output, methods=None, turn="auto", reach_um=REACH_UM, bin_um=BIN_UM,
          align_method=None, least=MIN_CELLS, figures=True, say=print):
    """Solve every pair, combine the pair maps and write the results into `output`.

    `pairs` is a list of (0° Scan, 90° Scan). Every intermediate map is kept,
    see the module's README section. Returns the summary also written to
    summary.json.
    """
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    shared = set(pairs[0][0].methods())
    for zero, ninety in pairs:
        shared &= set(zero.methods()) & set(ninety.methods())
    order = [m for m in pairs[0][0].methods() if m in shared]
    methods = order if not methods else [m for m in methods if m in shared]
    if not methods:
        raise ValueError(f"No method is in every scan. Shared: {sorted(shared) or 'none'}")
    align = align_method or methods[0]
    if align not in shared:
        raise ValueError(f"Method {align} for the alignment is not in every scan")
    say(f"{len(pairs)} pairs, methods: {', '.join(methods)}; aligning with {align}")
    surfaces = {}  # alignment.npz

    # 1. Place every 90° scan on its 0° scan: the turn and the offset.
    summary = {"methods": methods, "align_method": align, "pairs": []}
    placements = []
    for k, (zero, ninety) in enumerate(pairs, 1):
        A = zero.values[align]
        tried = {}
        for name in (list(TURNS) if turn == "auto" else [turn]):
            values, cell, _, _ = oriented(ninety.values[align], ninety.cell_um, name)
            try:
                offset, record = find_offset(A, zero.cell_um, values, cell, reach_um, least=least)
            except ValueError as error:
                record, offset = {"error": str(error)}, None
            else:
                _keep_surface(surfaces, f"pair{k}_{name}", record)
            tried[name] = (offset, record)
            say(f"pair {k} ({zero.name} + {ninety.name}), turn {name}: "
                + (f"offset {offset[0]:.1f}, {offset[1]:.1f} um, robust SD of d "
                   f"{record['best_score']:.4g} (median over the shifts tried "
                   f"{record['median_score']:.4g})" if offset else record["error"]))
        usable = {n: v for n, v in tried.items() if v[0] is not None}
        if not usable:
            raise ValueError(f"Pair {k}: the 90° scan fits its 0° scan at no turn and shift")
        name = min(usable, key=lambda n: usable[n][1]["best_score"])
        offset, record = usable[name]
        values, cell, _, _ = oriented(ninety.values[align], ninety.cell_um, name)
        local = local_offsets(A, zero.cell_um, values, cell, offset, least=least)
        warnings_ = []
        if record["on_edge"]:
            warnings_.append("the best shift is on the edge of the fine search: widen --reach-um")
        z = record.get("correlation_z")
        if z is not None and z < WEAK_Z:
            warnings_.append(f"the correlation peak stands only {z:.1f} robust SDs above the other shifts")
        if record["best_score"] > 0.8 * record["median_score"]:
            warnings_.append("no clear best shift: the map may hold little structure at the scale of a "
                             "cell, or the turn or the cell sizes are wrong")
        shifts = np.array([p["shift_cells"] for p in local if p.get("shift_cells") is not None])
        if len(shifts) and np.ptp(shifts, axis=0).max() > 1:
            warnings_.append("parts of the map fit best at different shifts: scales or angles differ")
        for line in warnings_:
            say(f"pair {k}: WARNING {line}")
        if TURNS[name][1]:
            warnings_.append("the 90° scan fits best mirrored: its map is built with rows in the other "
                             "order than the 0° scan's")
            say(f"pair {k}: WARNING {warnings_[-1]}")
        placements.append((name, offset))
        summary["pairs"].append({
            "pair": k, "zero": zero.name, "ninety": ninety.name, "turn": name,
            "offset_um": list(offset), "search": {n: v[1] for n, v in tried.items()},
            "local_shifts": local, "warnings": warnings_,
        })

    # 2. Place the 0° grid of every later pair on the first pair's grid, with its map.
    reference = pairs[0][0]
    grid_shape, grid_cell = reference.values[align].shape, reference.cell_um
    to_reference = [(0.0, 0.0)]
    first = None
    for k, (zero, ninety) in enumerate(pairs, 1):
        F = _solve_pair(zero, ninety, align, placements[k - 1], least)[0].F
        if k == 1:
            first = F
            continue
        found, record = find_offset(first, grid_cell, F, zero.cell_um, reach_um, kind="map", least=least)
        _keep_surface(surfaces, f"pair{k}_to_pair1", record)
        to_reference.append(found)
        summary["pairs"][k - 1]["to_first_pair"] = record
        say(f"pair {k}: its 0° grid lies {found[0]:.1f}, {found[1]:.1f} um from pair 1's")
    np.savez_compressed(output / "alignment.npz", **surfaces)

    # 3. Every method: pair maps, the mean map, every scan against the mean map.
    rows_out = []
    summary["results"] = {}
    for method in methods:
        folder = output / method
        folder.mkdir(exist_ok=True)
        maps, results = [], {"pairs": []}
        for k, (zero, ninety) in enumerate(pairs, 1):
            pair, A, B = _solve_pair(zero, ninety, method, placements[k - 1], least)
            t, offset = placements[k - 1]
            stages = {
                "A": A, "A_median_subtracted": stripe_median_subtracted(A, zero.stripe), "B": B,
                "D": pair.D, "A1": pair.A1, "B1": pair.B1, "d": pair.d, "F": pair.F,
            }
            np.savez_compressed(
                folder / f"pair{k}.npz", **{n: v.astype(np.float32) for n, v in stages.items()},
                a=pair.a, b=pair.b, left_out=pair.wrong, turn=t, offset_um=np.asarray(offset),
                cell_um=np.asarray(zero.cell_um), limit=pair.limit,
            )
            if figures:
                _pair_figure(folder / f"pair{k}.png", stages, pair, f"{method}, pair {k}: {zero.name} + {ninety.name}")
            F_ref, _, _ = on_grid(pair.F, zero.cell_um, to_reference[k - 1], grid_shape, grid_cell)
            maps.append(F_ref)
            results["pairs"].append({
                "pair": k, "cells": pair.cells, "left_out": pair.left_out, "limit": pair.limit,
                "sd_d": pair.sd, "rounds": pair.rounds, "sd_F": robust_sd(pair.F),
            })
            say(f"{method}, pair {k}: {pair.cells} cells, robust SD of d {pair.sd:.4g}, "
                f"{pair.left_out} cells left out")
        mean, cell_sd, repeat = combine(maps)
        block = max(1, round(bin_um / min(grid_cell)))
        mean_b, sd_b, repeat_b = combine([block_mean(m, block) for m in maps])
        np.savez_compressed(
            folder / "maps.npz", pair_maps=np.array(maps, dtype=np.float32), mean=mean.astype(np.float32),
            cell_sd=cell_sd.astype(np.float32), mean_binned=mean_b.astype(np.float32),
            sd_binned=sd_b.astype(np.float32), cell_um=np.asarray(grid_cell), bin_cells=block,
        )
        results.update(repeatability=repeat, repeatability_binned=repeat_b, bin_cells=block,
                       sd_mean_map=robust_sd(mean), cells_in_mean=int(np.isfinite(mean).sum()))
        say(f"{method}: repeatability of a pair map {repeat:.4g} per cell, {repeat_b:.4g} per "
            f"{block} x {block} cells; the mean of {len(maps)} maps has {repeat / math.sqrt(len(maps)):.4g} per cell")

        # Every raw scan against the mean map, on the first pair's grid, and its offsets line by line.
        residuals = {}
        for k, (zero, ninety) in enumerate(pairs, 1):
            t, offset = placements[k - 1]
            corner = to_reference[k - 1]
            for scan, turn_name, where, angle in (
                (zero, None, corner, "0"),
                (ninety, t, (corner[0] + offset[0], corner[1] + offset[1]), "90"),
            ):
                values, cell, line_of_row, line_of_column = oriented(scan.values[method], scan.cell_um, turn_name)
                on_ref, rows_idx, cols_idx = on_grid(values, cell, where, grid_shape, grid_cell)
                if angle == "0":
                    lines = np.where(cols_idx >= 0, line_of_column[np.clip(cols_idx, 0, None)], -1)
                else:
                    lines = np.where(rows_idx >= 0, line_of_row[np.clip(rows_idx, 0, None)], -1)
                residuals[f"pair{k}_{angle}"] = (on_ref - mean).astype(np.float32)
                found = line_offsets(on_ref, mean, lines, 0 if angle == "0" else 1)
                for line, (value, cells) in sorted(found.items()):
                    stripe = int(scan.stripe[line]) if scan.stripe is not None else ""
                    rows_out.append([method, k, scan.name, angle, line, stripe, f"{value:.6g}", cells])
        np.savez_compressed(folder / "residuals.npz", **residuals, cell_um=np.asarray(grid_cell))
        summary["results"][method] = results
        if figures:
            _maps_figure(folder, maps, mean, cell_sd, block, method)
            _residual_figure(folder / "residuals.png", residuals, method)

    with open(output / "offsets.csv", "w", newline="", encoding="utf-8") as out:
        writer = csv.writer(out)
        writer.writerow(["method", "pair", "scan", "angle", "line", "stripe", "offset", "cells"])
        writer.writerows(rows_out)
    summary["seconds"] = time.perf_counter() - started
    (output / "summary.json").write_text(json.dumps(_plain(summary), indent=2), encoding="utf-8")
    if figures:
        _alignment_figure(output / "alignment.png", surfaces)
    say(f"Wrote {output} in {summary['seconds']:.0f} s")
    return summary


def _solve_pair(zero, ninety, method, placement, least):
    """The pair map of one method, with the 0° scan and the 90° scan placed on its grid."""
    name, offset = placement
    values, cell, _, _ = oriented(ninety.values[method], ninety.cell_um, name)
    A = zero.values[method]
    B, _, _ = on_grid(values, cell, offset, A.shape, zero.cell_um)
    return pair_map(A, B, least=least), A, B


def _keep_surface(store, name, record):
    """Move the search surface out of `record` (which goes to JSON) into `store`."""
    store[f"{name}_correlation"] = record.pop("correlation")
    store[f"{name}_surface"] = record.pop("surface")
    store[f"{name}_start_um"] = np.asarray(record.pop("surface_start_um"))
    store[f"{name}_step_um"] = np.asarray(record.pop("surface_step_um"))


def _plain(value):
    """JSON-safe: tuples to lists, numpy values to Python, NaN to None."""
    if isinstance(value, dict):
        return {str(k): _plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(v) for v in value]
    if isinstance(value, np.ndarray):
        return _plain(value.tolist())
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


# --- Pictures ---------------------------------------------------------------------------------


def _pyplot():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap

    diverging = LinearSegmentedColormap.from_list(
        "blue-red", ["#0f4a96", "#6aabf1", "#efefef", "#f08a8a", "#a8201f"]).with_extremes(bad="#ffffff")
    return plt, diverging


def _spread(values, share=99):
    """Median and the `share` percentile of the distance from it: a colour range that ignores a few outliers."""
    finite = values[np.isfinite(values)]
    if not finite.size:
        return 0.0, 1.0
    middle = float(np.median(finite))
    reach = float(np.percentile(np.abs(finite - middle), share))
    return middle, reach or 1.0


def _show(ax, plt, cmap, values, title, centre=None, reach=None):
    middle, spread = _spread(values)
    centre = middle if centre is None else centre
    reach = spread if reach is None else reach
    image = ax.imshow(values, cmap=cmap, vmin=centre - reach, vmax=centre + reach, interpolation="nearest")
    ax.set_title(title, fontsize=9)
    ax.set_xticks([])
    ax.set_yticks([])
    _colorbar(plt, ax, image)


def _colorbar(plt, ax, image):
    """A colour bar as tall as the map beside it."""
    from mpl_toolkits.axes_grid1 import make_axes_locatable

    bar = make_axes_locatable(ax).append_axes("right", size="5%", pad=0.05)
    plt.colorbar(image, cax=bar).ax.tick_params(labelsize=7)


def _panel_size(shape):
    """Inches of one map panel: about 3.2 wide, its height following the map."""
    tall = 3.2 * shape[0] / max(shape[1], 1)
    return 3.2, min(max(tall, 1.6), 9.0)


def _pair_figure(path, stages, pair, title):
    plt, cmap = _pyplot()
    width, height = _panel_size(stages["A"].shape)
    fig, axes = plt.subplots(2, 5, figsize=(5 * width + 0.5, 2 * height + 1.2), dpi=110)
    # Each map around its own median; A1, B1 and F on one scale so they compare directly.
    _, common = _spread(pair.F)
    panels = [
        ("A: 0° scan", stages["A"], None, None),
        ("A minus stripe medians", stages["A_median_subtracted"], None, None),
        ("B: 90° scan, turned and placed", stages["B"], None, None),
        ("D = A - B", stages["D"], None, None),
        None,
        ("A' = A - a(c)", stages["A1"], None, common),
        ("B' = B - b(r)", stages["B1"], None, common),
        (f"d = A' - B' (black: {pair.left_out} left out)", stages["d"], 0.0, pair.limit),
        ("F = (A' + B') / 2 - median", stages["F"], 0.0, common),
        None,
    ]
    for ax, panel in zip(axes.ravel(), panels):
        if panel is None:
            continue
        name, values, centre, reach = panel
        _show(ax, plt, cmap, values, name, centre, reach)
    left = np.ma.masked_where(~pair.wrong, np.ones(pair.wrong.shape))
    axes[1, 2].imshow(left, cmap="gray_r", vmin=0, vmax=1, interpolation="nearest")
    profile = axes[0, 4]
    profile.plot(pair.a - np.nanmedian(pair.a), lw=1, color="#2370cd", label="a(c), per column")
    profile.plot(pair.b - np.nanmedian(pair.b), lw=1, color="#c43a3b", label="b(r), per row")
    profile.set_title("fitted constants, median 0", fontsize=9)
    profile.set_xlabel("column or row", fontsize=8)
    profile.tick_params(labelsize=7)
    profile.legend(fontsize=7, frameon=False)
    axes[1, 4].axis("off")
    axes[1, 4].text(0, 0.9, f"robust SD of d: {pair.sd:.4g}\nleft out beyond {pair.limit:.4g}\n"
                    f"cells in F: {pair.cells}\nrounds of the fit: {pair.rounds}",
                    fontsize=8, va="top", transform=axes[1, 4].transAxes)
    fig.suptitle(title, fontsize=10)
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def _maps_figure(folder, maps, mean, cell_sd, block, method):
    plt, cmap = _pyplot()
    shown = [block_mean(m, block) for m in maps] + [block_mean(mean, block)]
    titles = [f"pair {k}" for k in range(1, len(maps) + 1)] + ["mean"]
    _, reach = _spread(np.concatenate([s.ravel() for s in shown]))
    width, height = _panel_size(shown[0].shape)
    fig, axes = plt.subplots(1, len(shown) + 1, figsize=((len(shown) + 1) * width + 0.5, height + 1), dpi=110)
    for ax, title, values in zip(axes, titles, shown):
        _show(ax, plt, cmap, values, f"{title}, {block} x {block} cells", 0.0, reach)
    sd = block_mean(cell_sd, block)
    image = axes[-1].imshow(sd, cmap="Blues", interpolation="nearest")
    axes[-1].set_title("SD of the pair maps per cell, block mean", fontsize=9)
    axes[-1].set_xticks([])
    axes[-1].set_yticks([])
    _colorbar(plt, axes[-1], image)
    fig.suptitle(f"{method}: pair maps on the grid of pair 1, median 0", fontsize=10)
    fig.savefig(folder / "maps.png", bbox_inches="tight")
    plt.close(fig)


def _residual_figure(path, residuals, method):
    plt, cmap = _pyplot()
    names = list(residuals)
    shown = [residuals[n] for n in names]
    _, reach = _spread(np.concatenate([s.ravel() for s in shown]))
    width, height = _panel_size(shown[0].shape)
    columns = 2
    rows = -(-len(names) // columns) if len(names) > 2 else 1
    fig, axes = plt.subplots(columns, rows, figsize=(rows * width + 0.5, columns * height + 1), dpi=110,
                             squeeze=False)
    for ax in axes.ravel():
        ax.axis("off")
    for k, (name, values) in enumerate(zip(names, shown)):
        ax = axes[k % columns, k // columns]
        ax.axis("on")
        centre = float(np.nanmedian(values)) if np.isfinite(values).any() else 0.0
        _show(ax, plt, cmap, values, f"{name.replace('_', ', ')}°: scan - mean map", centre, reach)
    fig.suptitle(f"{method}: every raw scan minus the mean map, on the grid of pair 1", fontsize=10)
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def _alignment_figure(path, surfaces):
    plt, _ = _pyplot()
    names = [n[: -len("_correlation")] for n in surfaces if n.endswith("_correlation")]
    if not names:
        return
    columns = min(4, len(names))
    rows = -(-len(names) // columns)
    fig, axes = plt.subplots(rows, columns, figsize=(3.2 * columns + 0.5, 3.0 * rows + 0.6), dpi=110,
                             squeeze=False)
    for ax in axes.ravel()[len(names):]:
        ax.axis("off")
    for ax, name in zip(axes.ravel(), names):
        surface = surfaces[f"{name}_correlation"]
        reach = (surface.shape[0] - 1) // 2
        image = ax.imshow(surface, cmap="viridis", extent=(-reach - 0.5, reach + 0.5, reach + 0.5, -reach - 0.5))
        i, j = np.unravel_index(np.argmax(surface), surface.shape)
        ax.plot(j - reach, i - reach, "+", color="white", ms=10)
        ax.set_title(name.replace("_", " "), fontsize=8)
        ax.set_xlabel("cells right of the start", fontsize=7)
        ax.set_ylabel("cells down", fontsize=7)
        ax.tick_params(labelsize=6)
        _colorbar(plt, ax, image)
    fig.suptitle("Correlation of the cell-to-cell differences at every shift (+: highest)", fontsize=9)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument(
        "--pair", nargs=2, action="append", required=True, metavar=("ZERO", "NINETY"),
        help="A 0 deg scan map and the 90 deg scan map it is solved with (.npz). "
             "Give --pair once per pair; the first pair's grid holds the mean map",
    )
    parser.add_argument("--output", type=Path, required=True, help="Folder for the results, made if missing; files of an earlier run in it are replaced")
    parser.add_argument("--method", action="append", help="Only this method (repeat for more). Default: every method all scans hold")
    parser.add_argument("--align-method", help="Method used to place the scans. Default: the first method")
    parser.add_argument("--turn", choices=["auto", *TURNS], default="auto",
                        help="How the 90 deg map lies on the 0 deg map: numpy.rot90 by +1 (ccw) or -1 (cw), "
                             "after reversing its rows for -mirrored; auto (the default) tries all four "
                             "and keeps the best")
    parser.add_argument("--reach-um", type=float, default=REACH_UM,
                        help=f"How far, in um, a scan may lie from where the maps' centres meet (default: {REACH_UM:g})")
    parser.add_argument("--bin-um", type=float, default=BIN_UM,
                        help=f"Block size for the binned repeatability and the pictures, in um (default: {BIN_UM:g})")
    parser.add_argument("--min-cells", type=int, default=MIN_CELLS,
                        help=f"A column or row with fewer cells gets no constant (default: {MIN_CELLS})")
    parser.add_argument("--no-figures", action="store_true", help="Write no PNG pictures")
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)
    try:
        pairs = [(Scan.load(z), Scan.load(n)) for z, n in args.pair]
        solve(pairs, args.output, methods=args.method, turn=args.turn, reach_um=args.reach_um,
              bin_um=args.bin_um, align_method=args.align_method, least=args.min_cells,
              figures=not args.no_figures)
    except (OSError, ValueError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
