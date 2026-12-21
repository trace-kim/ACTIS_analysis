"""Fluctuation map from one 0 deg scan and one 90 deg scan of the same area.

Every map is a 2-D array on one grid of square cells, NaN where a cell has no
value. The columns of the grid run along the stripes of the 0 deg scan and the
rows along the stripes of the 90 deg scan. The model is

    A[r, c] = T[r, c] + a[c] + noise     0 deg scan
    B[r, c] = T[r, c] + b[r] + noise     90 deg scan, turned back and placed

T is the true map, a[c] an unknown constant of column c and b[r] an unknown
constant of row r. Numpy only. docs/truth-map-method.html explains every step,
and docs/truth_map_demo.py runs this file on the examples of that page.
"""

import warnings
from types import SimpleNamespace

import numpy as np

CUT = 4.0  # a cell is left out when its two corrected values differ by more than CUT x SD
TOLERANCE = 1e-3  # stop when no constant changed by more than TOLERANCE x SD in a round
MAX_ROUNDS = 20
MIN_CELLS = 20  # a column or row with fewer cells than this is left out


def robust_sd(values):
    """1.4826 x the median distance from the median. Equals the SD for normal values."""
    v = values[np.isfinite(values)]
    return 1.4826 * np.median(np.abs(v - np.median(v)))


def median(values, axis=None):
    """Median that skips empty cells. NaN where every cell is empty."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return np.nanmedian(values, axis=axis)


def drop_short_lines(D, least=MIN_CELLS):
    """Empty every column and row of D that holds fewer than `least` cells."""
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


def line_constants(D, max_rounds=MAX_ROUNDS):
    """The constants a (one per column) and b (one per row) with D = a[c] - b[r] + noise.

    Returns a, b and the number of rounds. a and b share one undetermined
    constant: a + k and b + k fit D equally well for any k.
    """
    a, b = np.zeros(D.shape[1]), np.zeros(D.shape[0])
    for rounds in range(1, max_rounds + 1):
        new_a = median(D + b[:, None], axis=0)
        new_b = median(new_a[None, :] - D, axis=1)
        change = max(np.nanmax(np.abs(new_a - a)), np.nanmax(np.abs(new_b - b)))
        a, b = new_a, new_b
        if change <= TOLERANCE * robust_sd(D - a[None, :] + b[:, None]):
            break
    return a, b, rounds


def pair_map(A, B, cut=CUT, least=MIN_CELLS):
    """The fluctuation map of one pair: a 0 deg scan A and a 90 deg scan B.

    Returns F (the map, median 0), a, b, the corrected maps A1 and B1, their
    difference d with its robust SD, the limit beyond which a cell was left
    out, and the number of cells left out.
    """
    D = drop_short_lines(A - B, least)
    a, b, _ = line_constants(D)
    d = D - a[None, :] + b[:, None]
    limit = cut * robust_sd(d)
    wrong = np.abs(d - median(d)) > limit
    D = drop_short_lines(np.where(wrong, np.nan, D), least)
    a, b, rounds = line_constants(D)
    used = np.isfinite(D)
    A1 = np.where(used, A - a[None, :], np.nan)
    B1 = np.where(used, B - b[:, None], np.nan)
    F = (A1 + B1) / 2
    return SimpleNamespace(
        F=F - median(F),
        a=a,
        b=b,
        A1=A1,
        B1=B1,
        d=A1 - B1,
        sd=robust_sd(A1 - B1),
        limit=limit,
        left_out=int(wrong.sum()),
        rounds=rounds,
    )


def shifted(X, down, right):
    """X moved `down` rows and `right` columns. Cells that move in are empty."""
    out = np.full(X.shape, np.nan)
    rows, columns = X.shape
    r0, r1 = max(down, 0), min(rows + down, rows)
    c0, c1 = max(right, 0), min(columns + right, columns)
    if r0 < r1 and c0 < c1:
        out[r0:r1, c0:c1] = X[r0 - down : r1 - down, c0 - right : c1 - right]
    return out


def find_shift(A, B, reach, least=MIN_CELLS):
    """The shift of B, in whole cells, at which A and B agree best.

    For every shift of up to `reach` cells in each direction, the constants are
    fitted and the robust SD of the difference of the corrected maps is taken.
    Returns the (down, right) shift with the smallest SD and the SD of every
    shift, indexed [down + reach, right + reach].
    """
    sd = np.full((2 * reach + 1, 2 * reach + 1), np.nan)
    for down in range(-reach, reach + 1):
        for right in range(-reach, reach + 1):
            D = drop_short_lines(A - shifted(B, down, right), least)
            if np.isfinite(D).any():
                a, b, _ = line_constants(D, max_rounds=3)
                sd[down + reach, right + reach] = robust_sd(D - a[None, :] + b[:, None])
    down, right = np.unravel_index(np.nanargmin(sd), sd.shape)
    return (int(down) - reach, int(right) - reach), sd


def combine(maps):
    """Mean map, per-cell SD and repeatability of several pair maps.

    Only cells that every map holds are used. Each map's median over those
    cells is set to 0 first, because the constant of a pair map is not
    determined. The repeatability is the root mean square of the per-cell SD.
    """
    stack = np.array(maps, dtype=float)
    common = np.isfinite(stack).all(axis=0)
    stack = np.where(common, stack, np.nan)
    stack = stack - np.array([median(m) for m in stack])[:, None, None]
    mean = stack.mean(axis=0)
    sd = stack.std(axis=0, ddof=1)
    return mean, sd, float(np.sqrt(np.nanmean(sd**2)))


def bin_map(X, size, least=0.8):
    """Mean of every block of size x size cells; empty if under `least` of it is filled."""
    rows, columns = (n // size for n in X.shape)
    blocks = X[: rows * size, : columns * size].reshape(rows, size, columns, size)
    blocks = blocks.transpose(0, 2, 1, 3).reshape(rows, columns, size * size)
    filled = np.isfinite(blocks)
    count = filled.sum(axis=-1)
    with np.errstate(invalid="ignore", divide="ignore"):
        mean = np.where(filled, blocks, 0).sum(axis=-1) / count
    return np.where(count >= least * size * size, mean, np.nan)
