"""Registration error map: where every hole lies against the design grid.

Reads what actis.stripes wrote: stripes.json, one .npz per segment and, for
contour, flux and model, one .npy per segment with the centre of every hole.
Harmonic gives one lattice position per tile instead of one per hole.

The design of a hole array is a regular grid. Hole (i, j) belongs at

    G(i, j) = O + i a + j b

where a and b are the two steps of the array. Their directions and the array
type (square, rectangular, staggered) come from the reference image. Their
lengths are the pitch measured on the reference, rounded to whole nm, or
given with --pitch-nm. A hole measured at P has the error

    E = P - G(i, j)    with (i, j) the grid point nearest to P.

Positions P are in nm. With a placement file, every page is put where the
stage says it was, and all segments share one map. Without one, every segment
is mapped on its own, page after page by pixel rows.

Nearest grid point means an error is first known only to within half a step.
An error that grows past that across the map (the mask turned slightly on the
stage, a scale error) is followed from tile to neighbouring tile, where it
changes far less than half a step, and the whole steps are put back.

O is chosen so that the median tile error is zero, or so that the tile at
--origin-um has none. A straight-line fit of the tile errors against position
then gives the translation, the x and y scale, the rotation and the
orthogonality. The map is written twice: raw (only O chosen) and without
those six terms. For each stripe the errors are also averaged along every row
of holes, which gives the y error (and the x error) of each row.

Output, in the folder given (one subfolder per method and map):

- registration.json: the design grid, the placement checks and, per method
  and map, the origin, the six terms and summary numbers.
- tiles.npz: per tile, its place, holes, mean raw error and error without the
  six terms (nm), and the spread of its holes.
- rows.npz: per stripe and row of holes, the mean errors and how many holes.
- pixel.npz: the mean error against where a hole lies within its pixel.
- map.png, rows.png, pixel.png: pictures of the same.
"""

import argparse
import csv
import json
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import (
    breadth_first_order,
    connected_components,
    minimum_spanning_tree,
)
from scipy.spatial import cKDTree

from .files import native
from .stripes import FORMAT, HOLE_METHODS, MANIFEST

METHODS = (*HOLE_METHODS, "harmonic")
PLACEMENT_COLUMNS = (
    "stripe",
    "vertical",
    "page",
    "x_um",
    "y_um",
    "column_sign",
    "row_sign",
)
# Hole places read from a hole file at a time.
CHUNK_SLOTS = 2**22
# A hole farther than this many standard deviations from its tile's mean, in
# x or y, is left out of the tile's value and of the row averages.
OUTLIER_SD = 5.0
# A tile's straight-line fit residual beyond this many robust SDs is left
# out of the next round of the fit.
FIT_SD = 4.0
# Where a hole lies within its pixel, in this many bins.
PIXEL_BINS = 20
# A rounded pitch farther than this from the measured one, in nm, is warned of.
ROUNDING_WARN_NM = 0.25
NPZ_KEYS = (
    "stripe",
    "vertical",
    "tile_size",
    "tile_x0",
    "page_rows",
    "pixel_um",
    "page_index",
    "tile_reference",
    "tile_shift_px",
    "tile_harmonic_px",
    "reference_seeds_px",
    "reference_anchor_px",
    "reference_basis_px",
    "hole_unit_px",
    "hole_none",
)


# ---------------------------------------------------------------------------
# Placement of pages


class Placement:
    """Where every page lies, from a CSV that the header reader writes.

    One line per page with the columns stripe, vertical, page, x_um, y_um,
    column_sign, row_sign. `page` is the zero-based page of the segment's
    TIFFs. (x_um, y_um) is where the centre of pixel (row 0, column 0) of
    board 1 of that page lies. column_sign is +1 if a later column lies at a
    larger x, -1 if at a smaller one; row_sign the same for a later row and y.
    """

    def __init__(self, path):
        self.path = Path(path)
        self.table = {}
        with self.path.open(newline="", encoding="utf-8-sig") as file:
            reader = csv.DictReader(file)
            missing = [
                c for c in PLACEMENT_COLUMNS if c not in (reader.fieldnames or [])
            ]
            if missing:
                raise ValueError(f"{self.path} has no column {', '.join(missing)}")
            for line, row in enumerate(reader, 2):
                try:
                    key = int(row["stripe"]), int(row["vertical"])
                    page = int(row["page"])
                    value = (
                        float(row["x_um"]),
                        float(row["y_um"]),
                        int(row["column_sign"]),
                        int(row["row_sign"]),
                    )
                except (TypeError, ValueError):
                    raise ValueError(
                        f"{self.path}, line {line}: not a number"
                    ) from None
                if not all(np.isfinite(value[:2])) or {value[2], value[3]} - {1, -1}:
                    raise ValueError(
                        f"{self.path}, line {line}: positions must be finite and "
                        "the signs +1 or -1"
                    )
                pages = self.table.setdefault(key, {})
                if page in pages:
                    raise ValueError(
                        f"{self.path}, line {line}: page {page} of {key[0]}_{key[1]} "
                        "is given twice"
                    )
                pages[page] = value

    def pages(self, stripe, vertical, pages):
        """(origin in nm, signs) for the given pages of one segment."""
        table = self.table.get((stripe, vertical))
        if table is None:
            raise ValueError(f"{self.path} has no page of segment {stripe}_{vertical}")
        missing = [int(p) for p in pages if int(p) not in table]
        if missing:
            shown = ", ".join(map(str, missing[:5])) + (
                " ..." if len(missing) > 5 else ""
            )
            raise ValueError(
                f"{self.path} lacks {len(missing)} pages of segment "
                f"{stripe}_{vertical}: {shown}"
            )
        values = np.asarray([table[int(p)] for p in pages], dtype=np.float64)
        return values[:, :2] * 1000.0, values[:, 2:]


# ---------------------------------------------------------------------------
# Segments and the positions of their holes


@dataclass
class Segment:
    name: str
    data: dict
    holes: dict  # method -> path of its hole file
    origin_nm: np.ndarray  # (page, 2): where pixel (0, 0) of each page lies
    signs: np.ndarray  # (page, 2): column sign, row sign

    @property
    def stripe(self):
        return int(self.data["stripe"])

    @property
    def tile(self):
        return int(self.data["tile_size"])

    @property
    def grid(self):
        return self.data["tile_shift_px"].shape[:2]

    @property
    def pixel_nm(self):
        return np.asarray(self.data["pixel_um"], dtype=np.float64) * 1000.0


def load_segments(folder, placement=None):
    """The complete segments of a stripe run, and the names of those left out."""
    folder = Path(folder)
    path = folder / MANIFEST
    if not path.is_file():
        raise ValueError(f"No {MANIFEST} in {folder}: not the output of actis.stripes")
    manifest = json.loads(path.read_text(encoding="utf-8"))
    if manifest.get("format") != FORMAT:
        raise ValueError(
            f"{folder} holds the format {manifest.get('format')}; positions need "
            f"{FORMAT}. Measure the scan again with this version"
        )
    segments, left_out = [], []
    for entry in manifest.get("segments", []):
        name = f"{entry['stripe']}_{entry['vertical']}"
        if entry.get("status") != "complete":
            left_out.append(name)
            continue
        with np.load(folder / entry["result"]) as npz:
            data = {key: npz[key] for key in NPZ_KEYS if key in npz.files}
        pages = data["page_index"]
        if placement is None:
            rows, pixel = int(data["page_rows"]), data["pixel_um"][1] * 1000.0
            origin = np.column_stack(
                (np.zeros(len(pages)), np.arange(len(pages)) * rows * pixel)
            )
            signs = np.ones((len(pages), 2))
        else:
            origin, signs = placement.pages(entry["stripe"], entry["vertical"], pages)
        holes = {m: folder / f for m, f in entry.get("holes", {}).items()}
        segments.append(Segment(name, data, holes, origin, signs))
    if not segments:
        raise ValueError(f"No complete segment in {folder}")
    return manifest, segments, left_out


def _strip_points(seg, method, first, last, holes):
    """The holes of tile rows [first, last): tile index and strip position (column, row)."""
    d, tile = seg.data, seg.tile
    columns = seg.grid[1]
    ref = d["tile_reference"][first:last]
    shift = d["tile_shift_px"][first:last]
    if method == "harmonic":
        lattice = d["tile_harmonic_px"][first:last]
        r, c = np.nonzero(np.isfinite(lattice).all(axis=-1) & (ref >= 0))
        k = ref[r, c].astype(np.int64)
        base = d["reference_anchor_px"][k] + shift[r, c]
        basis = d["reference_basis_px"][k]
        # The lattice point nearest the tile's centre stands for the tile.
        steps = np.rint(
            np.einsum("ni,nij->nj", (tile - 1) / 2 - base, np.linalg.inv(basis))
        )
        point = base + np.einsum("ni,nij->nj", steps, basis) + lattice[r, c]
    else:
        block = np.asarray(holes[first:last])
        r, c, s = np.nonzero((block != int(d["hole_none"])).all(axis=-1))
        k = ref[r, c].astype(np.int64)
        point = (
            d["reference_seeds_px"][k, s]
            + shift[r, c]
            + block[r, c, s] * float(d["hole_unit_px"])
        )
    rows = first + r
    x = d["tile_x0"] + c * tile + point[:, 0]
    y = rows * tile + point[:, 1]
    return rows * columns + c, x, y


def _to_mask(seg, x, y):
    """Strip positions (column, row) to nm on the map, and the signs of each page."""
    rows = int(seg.data["page_rows"])
    page = np.clip(np.floor((y + 0.5) / rows).astype(np.int64), 0, len(seg.signs) - 1)
    signs = seg.signs[page]
    pixel = seg.pixel_nm
    offset = np.column_stack((x * pixel[0], (y - page * rows) * pixel[1]))
    return seg.origin_nm[page] + signs * offset, signs


def _chunks(seg, method):
    """Yield (tile, strip x, strip y, position nm, signs) for runs of tile rows."""
    rows, columns = seg.grid
    holes = None
    step = rows
    if method != "harmonic":
        holes = np.load(seg.holes[method], mmap_mode="r")
        if holes.shape[:2] != (rows, columns):
            raise ValueError(
                f"{seg.holes[method].name} holds {holes.shape[:2]} tiles, "
                f"the segment {seg.grid}"
            )
        step = max(1, CHUNK_SLOTS // max(1, columns * holes.shape[2]))
    try:
        for first in range(0, rows, step):
            tile, x, y = _strip_points(
                seg, method, first, min(rows, first + step), holes
            )
            if len(tile):
                yield (tile, x, y, *_to_mask(seg, x, y))
    finally:
        del holes


# ---------------------------------------------------------------------------
# The design grid


@dataclass
class Grid:
    steps: np.ndarray  # rows a and b, in nm
    measured: np.ndarray  # the reference's steps in nm
    lattice: str
    warnings: list

    def __post_init__(self):
        self.inverse = np.linalg.inv(self.steps)

    def wrap(self, v):
        """`v` less the nearest grid step combination: the part within half a step."""
        return v - np.rint(v @ self.inverse) @ self.steps


def design_grid(basis_px, lattice, pixel_nm, signs, pitch_nm=None):
    """The design steps from the reference's steps, in nm on the map.

    `basis_px` holds the reference's two steps (x, y) in pixels, `signs` the
    column and row sign of a page. The step along x becomes (P, 0) and the
    other (0, P_y) for a square or rectangular array, (P/2, P_y) for a
    staggered one, with P and P_y rounded to whole nm or taken from
    `pitch_nm` (x, y). An oblique array keeps the measured steps.
    """
    measured = np.asarray(basis_px, dtype=np.float64) * (np.asarray(signs) * pixel_nm)
    warnings = []
    a, b = measured
    if abs(a[1]) > abs(a[0]):
        a, b = b, a
    turned = np.degrees(np.arctan2(a[1], a[0]))
    turned = (turned + 90) % 180 - 90
    if lattice not in ("square", "rectangular", "staggered") or abs(turned) > 1.0:
        if pitch_nm is not None:
            raise ValueError(
                f"--pitch-nm needs a square, rectangular or staggered array along "
                f"the axes; this one is {lattice}, turned {turned:.2f} degrees"
            )
        warnings.append(
            f"The array is {lattice} and turned {turned:.2f} degrees from x, so its "
            "measured steps are used as the design, not rounded"
        )
        return Grid(measured.copy(), measured, lattice, warnings)
    along_x = abs(a[0])
    along_y = abs(b[1])
    if pitch_nm is not None:
        px, py = pitch_nm
    elif lattice == "square":
        px = py = float(np.rint((along_x + along_y) / 2))
        if abs(px - (along_x + along_y) / 2) > ROUNDING_WARN_NM:
            warnings.append(
                f"The measured pitch {(along_x + along_y) / 2:.3f} nm is "
                f"{abs(px - (along_x + along_y) / 2):.3f} nm from {px:g} nm. Check "
                "the pixel size, or give --pitch-nm"
            )
    else:
        px, py = float(np.rint(along_x)), float(np.rint(along_y))
        for value, rounded in ((along_x, px), (along_y, py)):
            if abs(value - rounded) > ROUNDING_WARN_NM:
                warnings.append(
                    f"The measured step {value:.3f} nm is {abs(value - rounded):.3f} "
                    f"nm from {rounded:g} nm. Check the pixel size, or give --pitch-nm"
                )
    across = px / 2 * np.sign(b[0]) if lattice == "staggered" else 0.0
    steps = np.array([[px, 0.0], [across, py * (np.sign(b[1]) or 1)]])
    return Grid(steps, measured, lattice, warnings)


# ---------------------------------------------------------------------------
# Per tile, following errors across the map, and the straight-line terms


def _tile_values(tile, position, grid):
    """Per tile of one run of holes: the tile ids and their statistics.

    A tile's reference is the mean of its holes' places within a grid cell,
    taken as angles so that a tile at the cell's edge does not split. Every
    hole's error is then taken within half a step of that reference.
    """
    tiles, local = np.unique(tile, return_inverse=True)
    count = np.bincount(local).astype(np.float64)
    angle = 2 * np.pi * (position @ grid.inverse)
    phase = np.column_stack(
        [
            np.arctan2(
                np.bincount(local, np.sin(angle[:, k]), len(tiles)),
                np.bincount(local, np.cos(angle[:, k]), len(tiles)),
            )
            for k in (0, 1)
        ]
    ) / (2 * np.pi)
    ref = phase @ grid.steps
    error = ref[local] + grid.wrap(position - ref[local])

    def mean(values, weights, n):
        return (
            np.column_stack(
                [np.bincount(local, weights * values[:, k], len(tiles)) for k in (0, 1)]
            )
            / np.maximum(n, 1)[:, None]
        )

    ones = np.ones(len(local))
    first = mean(error, ones, count)
    spread = np.sqrt(mean((error - first[local]) ** 2, ones, count))
    limit = OUTLIER_SD * spread + 1e-6
    kept = (np.abs(error - first[local]) <= limit[local]).all(axis=1)
    holes = np.bincount(local, kept, len(tiles))
    value = np.where(holes[:, None] > 0, mean(error, kept, holes), first)
    sd = np.sqrt(mean((error - value[local]) ** 2, kept, holes))
    return {
        "tile": tiles,
        "holes": holes.astype(np.int64),
        "outliers": (count - holes).astype(np.int64),
        "centre_nm": mean(position, ones, count),
        "error_nm": value,
        "spread_nm": sd,
        "reference_nm": ref,
        "first_nm": first,
        "limit_nm": limit,
    }


def follow(points, values, weights, grid, reach):
    """Put back the whole steps that nearest-grid-point errors lost.

    `values` are tile errors known only to within half a step. Neighbouring
    tiles (closer than `reach`) differ by far less than half a step, so the
    difference of two neighbours, brought within half a step, is their true
    difference. Starting from the tile with the most holes, the differences
    are added along a tree of neighbours that prefers the smallest steps.

    Returns the continuous errors and the group of every tile: tiles with no
    chain of neighbours to the largest group are moved by the whole steps
    that bring their median nearest to the largest group's.
    """
    n = len(values)
    out = values.copy()
    group = np.zeros(n, dtype=np.int64)
    if n < 2:
        return out, group
    pairs = cKDTree(points).query_pairs(reach, output_type="ndarray")
    if len(pairs):
        i, j = pairs.T
        step = np.linalg.norm(grid.wrap(values[j] - values[i]), axis=1) + 1e-9
        tree = minimum_spanning_tree(coo_matrix((step, (i, j)), shape=(n, n)).tocsr())
    else:
        tree = coo_matrix((n, n)).tocsr()
    count, group = connected_components(tree, directed=False)
    members = np.split(
        np.argsort(group, kind="stable"), np.cumsum(np.bincount(group))[:-1]
    )
    out_list = values.tolist()
    for chosen in members:
        if len(chosen) < 2:
            continue
        root = int(chosen[np.argmax(weights[chosen])])
        order, parent = breadth_first_order(tree, root, directed=False)
        later = order[1:]
        differences = grid.wrap(values[later] - values[parent[later]]).tolist()
        for node, up, (dx, dy) in zip(
            later.tolist(), parent[later].tolist(), differences
        ):
            base = out_list[up]
            out_list[node] = [base[0] + dx, base[1] + dy]
    out = np.asarray(out_list, dtype=np.float64)
    sizes = np.bincount(group, weights, count)
    main = int(np.argmax(sizes))
    centre = np.median(out[members[main]], axis=0)
    for g, chosen in enumerate(members):
        if g != main:
            move = np.median(out[chosen], axis=0) - centre
            out[chosen] -= move - grid.wrap(move)
    order = np.argsort(-sizes)
    rank = np.empty(count, dtype=np.int64)
    rank[order] = np.arange(count)
    return out, rank[group]


def straight_terms(points, errors, tile_nm):
    """Fit E = t + M (X - mean X) to the tile errors, leaving out far tiles.

    A direction in which the tiles span less than two tiles gets no terms.
    Returns t, M, the mean position, which tiles were kept, and the fit.
    """
    middle = points.mean(axis=0)
    offset = points - middle
    axes = [k for k in (0, 1) if np.ptp(offset[:, k]) > 2 * tile_nm]
    design = np.column_stack([np.ones(len(points))] + [offset[:, k] for k in axes])
    kept = np.ones(len(points), dtype=bool)
    for _ in range(4):
        coef = np.linalg.lstsq(design[kept], errors[kept], rcond=None)[0]
        residual = errors - design @ coef
        centre = np.median(residual[kept], axis=0)
        sd = 1.4826 * np.median(np.abs(residual[kept] - centre), axis=0)
        now = (np.abs(residual - centre) <= FIT_SD * sd + 1e-9).all(axis=1)
        if now.sum() < len(design[0]) + 1 or (now == kept).all():
            break
        kept = now
    matrix = np.zeros((2, 2))
    for row, k in enumerate(axes, 1):
        matrix[:, k] = coef[row]
    return coef[0], matrix, middle, kept, design @ coef


def terms_summary(t, matrix):
    """The six straight-line terms in the units mask registration uses."""
    return {
        "translation_nm": t,
        "scale_x_ppm": matrix[0, 0] * 1e6,
        "scale_y_ppm": matrix[1, 1] * 1e6,
        # A positive rotation turns +x toward +y.
        "rotation_urad": (matrix[1, 0] - matrix[0, 1]) / 2 * 1e6,
        # The angle between the x and y axes less 90 degrees.
        "orthogonality_urad": -(matrix[0, 1] + matrix[1, 0]) * 1e6,
    }


# ---------------------------------------------------------------------------
# Rows of holes and the place of a hole within its pixel


class Rows:
    """The mean errors of every row of holes of every stripe."""

    FIELDS = (
        "holes",
        "y_nm",
        "error_x",
        "error_y",
        "residual_x",
        "residual_y",
        "error_y2",
    )

    def __init__(self):
        self.spans, self.sums = {}, {}

    def reserve(self, key, first, last):
        low, high = self.spans.get(key, (first, last))
        self.spans[key] = min(low, first), max(high, last)

    def start(self):
        for key, (low, high) in self.spans.items():
            self.sums[key] = np.zeros((len(self.FIELDS), high - low + 1))
        self.dropped = 0

    def add(self, key, row, ideal_y, error, residual):
        low, high = self.spans[key]
        inside = (row >= low) & (row <= high)
        self.dropped += int((~inside).sum())
        index = row[inside] - low
        size = high - low + 1
        columns = (
            np.ones(inside.sum()),
            ideal_y[inside],
            error[inside, 0],
            error[inside, 1],
            residual[inside, 0],
            residual[inside, 1],
            error[inside, 1] ** 2,
        )
        for k, column in enumerate(columns):
            self.sums[key][k] += np.bincount(index, column, size)

    def arrays(self):
        parts = {name: [] for name in ("stripe", "row", *self.FIELDS[:-1], "sd_y")}
        for key in sorted(self.sums):
            sums, low = self.sums[key], self.spans[key][0]
            held = np.flatnonzero(sums[0] > 0)
            n = sums[0, held]
            parts["stripe"].append(np.full(len(held), key))
            parts["row"].append(held + low)
            parts["holes"].append(n.astype(np.int64))
            for k, name in enumerate(self.FIELDS[1:-1], 1):
                parts[name].append(sums[k, held] / n)
            mean_y = sums[3, held] / n
            parts["sd_y"].append(np.sqrt(np.maximum(sums[6, held] / n - mean_y**2, 0)))
        out = {
            name: np.concatenate(p) if p else np.empty(0) for name, p in parts.items()
        }
        out["y_um"] = out.pop("y_nm") / 1000.0
        for name in ("error_x", "error_y", "residual_x", "residual_y", "sd_y"):
            out[f"{name}_nm"] = out.pop(name)
        return out


class WithinPixel:
    """The mean error against where a hole lies within its pixel, in image axes."""

    def __init__(self):
        self.sums = np.zeros((2, PIXEL_BINS))
        self.counts = np.zeros((2, PIXEL_BINS))

    def add(self, x, y, residual_image):
        for k, value in enumerate((x, y)):
            where = np.minimum(
                ((value - np.floor(value)) * PIXEL_BINS).astype(np.int64),
                PIXEL_BINS - 1,
            )
            self.sums[k] += np.bincount(where, residual_image[:, k], PIXEL_BINS)
            self.counts[k] += np.bincount(where, None, PIXEL_BINS)

    def arrays(self):
        with np.errstate(invalid="ignore", divide="ignore"):
            mean = self.sums / self.counts
        overall = np.nansum(self.sums, axis=1) / np.maximum(self.counts.sum(axis=1), 1)
        return {
            "fraction": (np.arange(PIXEL_BINS) + 0.5) / PIXEL_BINS,
            "error_x_nm": mean[0] - overall[0],
            "error_y_nm": mean[1] - overall[1],
            "holes_x": self.counts[0],
            "holes_y": self.counts[1],
        }


# ---------------------------------------------------------------------------
# One map of one method


def _map(segments, method, grid, origin_um, folder, say, placed):
    """Measure the registration errors of `segments` (one map) for one method."""
    start = perf_counter()
    stats, owners = [], []
    for number, seg in enumerate(segments):
        say(f"{method}, {seg.name}: errors per tile")
        for tile, x, y, position, signs in _chunks(seg, method):
            values = _tile_values(tile, position, grid)
            stats.append(values)
            owners.append(np.full(len(values["tile"]), number))
    if not stats:
        return None
    tiles = {key: np.concatenate([s[key] for s in stats]) for key in stats[0]}
    tiles["segment"] = np.concatenate(owners)
    centre = tiles["centre_nm"]
    tile_nm = float(np.mean([seg.tile * seg.pixel_nm.mean() for seg in segments]))
    followed, part = follow(
        centre,
        tiles["error_nm"],
        tiles["holes"].astype(np.float64),
        grid,
        1.6 * tile_nm,
    )
    put_back = followed - tiles["error_nm"]
    if origin_um is None:
        zero = np.median(followed, axis=0)
    else:
        nearest = int(
            np.argmin(np.linalg.norm(centre - np.asarray(origin_um) * 1000, axis=1))
        )
        zero = followed[nearest]
        say(
            f"{method}: zero error at the tile centred at "
            f"({centre[nearest, 0] / 1000:.3f}, {centre[nearest, 1] / 1000:.3f}) um"
        )
    raw = followed - zero
    t, matrix, middle, fitted, line = straight_terms(centre, raw, tile_nm)
    residual = raw - line

    # Second pass: every hole, for the rows and the place within a pixel.
    rows, pixel = Rows(), WithinPixel()
    index = []
    for number, seg in enumerate(segments):
        lookup = np.full(seg.grid[0] * seg.grid[1], -1, dtype=np.int64)
        mine = np.flatnonzero(tiles["segment"] == number)
        lookup[tiles["tile"][mine]] = mine
        index.append(lookup)
        row = ((centre[mine] - zero) @ grid.inverse)[:, 1]
        reach = tile_nm / max(abs(grid.steps[1, 1]), 1e-9) + 3
        if len(row):
            rows.reserve(
                seg.stripe,
                int(np.floor(row.min() - reach)),
                int(np.ceil(row.max() + reach)),
            )
    if method != "harmonic":
        rows.start()
        for number, seg in enumerate(segments):
            say(f"{method}, {seg.name}: errors per hole")
            for tile, x, y, position, signs in _chunks(seg, method):
                g = index[number][tile]
                ref = tiles["reference_nm"][g]
                error = ref + grid.wrap(position - ref)
                kept = (
                    np.abs(error - tiles["first_nm"][g]) <= tiles["limit_nm"][g]
                ).all(axis=1)
                error = error[kept] + put_back[g[kept]] - zero
                position = position[kept]
                hole_residual = error - (t + (position - middle) @ matrix.T)
                ideal = position - error
                row = np.rint(((ideal - zero) @ grid.inverse)[:, 1]).astype(np.int64)
                rows.add(seg.stripe, row, ideal[:, 1], error, hole_residual)
                pixel.add(x[kept], y[kept], hole_residual * signs[kept])

    folder.mkdir(parents=True, exist_ok=True)
    seg_of = tiles["segment"]
    np.savez_compressed(
        folder / "tiles.npz",
        segment=np.asarray([s.name for s in segments])[seg_of],
        stripe=np.asarray([s.stripe for s in segments])[seg_of],
        tile_row=tiles["tile"] // np.asarray([s.grid[1] for s in segments])[seg_of],
        tile_column=tiles["tile"] % np.asarray([s.grid[1] for s in segments])[seg_of],
        x_um=centre[:, 0] / 1000,
        y_um=centre[:, 1] / 1000,
        holes=tiles["holes"],
        outliers=tiles["outliers"],
        error_nm=raw,
        residual_nm=residual,
        spread_nm=tiles["spread_nm"],
        part=part,
        in_fit=fitted,
    )
    summary = {
        "tiles": len(raw),
        "holes": int(tiles["holes"].sum()),
        "outlier_holes": int(tiles["outliers"].sum()),
        "zero_nm": zero,
        "origin": "median tile" if origin_um is None else {"near_um": list(origin_um)},
        # Tiles whose errors were moved by whole steps to follow their neighbours.
        "tiles_put_back": int((np.abs(put_back) > 1e-6).any(axis=1).sum()),
        "parts": int(part.max()) + 1,
        "tiles_outside_largest_part": int((part > 0).sum()),
        "straight_terms": terms_summary(t, matrix),
        "fit_centre_um": middle / 1000,
        "tiles_in_fit": int(fitted.sum()),
        "tile_residual_sd_nm": 1.4826
        * np.median(
            np.abs(residual[fitted] - np.median(residual[fitted], axis=0)), axis=0
        ),
        "hole_spread_median_nm": np.median(
            tiles["spread_nm"][tiles["holes"] > 1], axis=0
        )
        if (tiles["holes"] > 1).any()
        else [None, None],
    }
    pictures = {
        "map": _map_figure(
            folder / "map.png", centre, raw, residual, tile_nm, method, placed
        )
    }
    if method != "harmonic":
        row_arrays = rows.arrays()
        pixel_arrays = pixel.arrays()
        np.savez_compressed(folder / "rows.npz", **row_arrays)
        np.savez_compressed(folder / "pixel.npz", **pixel_arrays)
        summary["rows"] = len(row_arrays["row"])
        summary["holes_outside_rows"] = rows.dropped
        summary["within_pixel_range_nm"] = [
            float(np.nanmax(pixel_arrays[k]) - np.nanmin(pixel_arrays[k]))
            for k in ("error_x_nm", "error_y_nm")
        ]
        pictures["rows"] = _rows_figure(folder / "rows.png", row_arrays, method)
        pictures["pixel"] = _pixel_figure(folder / "pixel.png", pixel_arrays, method)
    summary["files"] = sorted(p.name for p in folder.iterdir())
    summary["seconds"] = perf_counter() - start
    return summary


# ---------------------------------------------------------------------------
# Pictures


def _pyplot():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap

    diverging = LinearSegmentedColormap.from_list(
        "blue-red", ["#0f4a96", "#6aabf1", "#efefef", "#f08a8a", "#a8201f"]
    ).with_extremes(bad="#ffffff")
    return plt, diverging


# A picture's map has at most this many cells; more tiles share cells.
MAX_CELLS = 4_000_000


def _cells(centre, values, cell_nm):
    """The mean tile value in every cell of a regular grid, NaN where no tile lies.

    Cells are one tile, or several tiles wide where the map would otherwise
    exceed MAX_CELLS. Returns the grid (y, x), its extent in um, and the cell.
    """
    low = centre.min(axis=0)
    span = np.ptp(centre, axis=0) / cell_nm + 1
    cell_nm *= max(1, int(np.ceil(np.sqrt(span.prod() / MAX_CELLS))))
    where = np.floor((centre - low) / cell_nm + 0.5).astype(np.int64)
    shape = where.max(axis=0) + 1
    flat = where[:, 1] * shape[0] + where[:, 0]
    finite = np.isfinite(values)
    size = int(shape.prod())
    with np.errstate(invalid="ignore", divide="ignore"):
        grid = np.bincount(flat[finite], values[finite], size) / np.bincount(
            flat[finite], None, size
        )
    extent = (
        (low[0] - cell_nm / 2) / 1000,
        (low[0] + (shape[0] - 0.5) * cell_nm) / 1000,
        (low[1] - cell_nm / 2) / 1000,
        (low[1] + (shape[1] - 0.5) * cell_nm) / 1000,
    )
    return grid.reshape(shape[1], shape[0]), extent, cell_nm


def _map_figure(path, centre, raw, residual, cell_nm, method, placed):
    """Four maps. With a placement, y grows upward; without, as rows do, downward."""
    plt, cmap = _pyplot()
    width = np.ptp(centre[:, 0]) + cell_nm
    height = np.ptp(centre[:, 1]) + cell_nm
    aspect = height / width
    panel_w = 3.2 if aspect > 1 else 5.0
    panel_h = float(np.clip(panel_w * aspect, 2.0, 9.0))
    fig, axes = plt.subplots(
        1, 4, figsize=(4 * panel_w + 2, panel_h + 1.2), squeeze=False
    )
    panels = (
        (raw[:, 0], "x error"),
        (raw[:, 1], "y error"),
        (residual[:, 0], "x error, six terms removed"),
        (residual[:, 1], "y error, six terms removed"),
    )
    for ax, (values, title) in zip(axes[0], panels):
        grid, extent, cell = _cells(centre, values, cell_nm)
        finite = values[np.isfinite(values)]
        reach = float(np.percentile(np.abs(finite), 99)) if finite.size else 1.0
        image = ax.imshow(
            grid,
            cmap=cmap,
            vmin=-(reach or 1.0),
            vmax=reach or 1.0,
            interpolation="nearest",
            origin="lower" if placed else "upper",
            extent=extent if placed else (extent[0], extent[1], extent[3], extent[2]),
            aspect="auto",
        )
        ax.set_title(title, fontsize=9, color="#191919")
        ax.set_xlabel("x (um)", fontsize=8, color="#666666")
        ax.tick_params(labelsize=7, colors="#666666")
        bar = fig.colorbar(image, ax=ax, fraction=0.06, pad=0.03)
        bar.set_label("nm", fontsize=8, color="#666666")
        bar.ax.tick_params(labelsize=7, colors="#666666")
    axes[0, 0].set_ylabel("y (um)", fontsize=8, color="#666666")
    fig.suptitle(
        f"{method}: hole position minus design grid, cells of {cell / 1000:.1f} um",
        fontsize=10,
    )
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return path.name


def _rows_figure(path, rows, method, most=12):
    plt, _ = _pyplot()
    stripes = np.unique(rows["stripe"])
    shown = stripes[:most]
    fig, axes = plt.subplots(
        len(shown), 1, figsize=(9, 1.6 * len(shown) + 0.8), sharex=True, squeeze=False
    )
    for ax, stripe in zip(axes[:, 0], shown):
        mine = rows["stripe"] == stripe
        order = np.argsort(rows["y_um"][mine])
        ax.plot(
            rows["y_um"][mine][order] / 1000,
            rows["error_y_nm"][mine][order],
            color="#257de0",
            linewidth=0.8,
        )
        ax.axhline(0, color="#c2c2c2", linewidth=0.8)
        ax.set_ylabel(f"stripe {stripe}\ny error (nm)", fontsize=8, color="#666666")
        ax.tick_params(labelsize=7, colors="#666666")
        ax.grid(axis="y", color="#e7e7e7", linewidth=0.6)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    axes[-1, 0].set_xlabel("y of the row (mm)", fontsize=8, color="#666666")
    note = "" if len(stripes) <= most else f" (first {most} of {len(stripes)} stripes)"
    fig.suptitle(f"{method}: mean y error of every row of holes{note}", fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return path.name


def _pixel_figure(path, pixel, method):
    plt, _ = _pyplot()
    fig, ax = plt.subplots(figsize=(5.5, 3.2))
    for key, label, colour in (
        ("error_x_nm", "x error against x within the pixel", "#257de0"),
        ("error_y_nm", "y error against y within the pixel", "#f47230"),
    ):
        ax.plot(
            pixel["fraction"],
            pixel[key],
            color=colour,
            linewidth=2,
            marker="o",
            markersize=4,
            label=label,
        )
    ax.axhline(0, color="#c2c2c2", linewidth=0.8)
    ax.set_xlabel(
        "where the hole centre lies within its pixel (0 to 1)",
        fontsize=8,
        color="#666666",
    )
    ax.set_ylabel("mean error less overall mean (nm)", fontsize=8, color="#666666")
    ax.tick_params(labelsize=7, colors="#666666")
    ax.grid(axis="y", color="#e7e7e7", linewidth=0.6)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.legend(fontsize=7, frameon=False)
    ax.set_title(
        f"{method}: a flat line means no error tied to the pixel grid", fontsize=9
    )
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return path.name


# ---------------------------------------------------------------------------
# Placement checks and the command


def placement_checks(segments):
    """How far each page lies from where its rows put it after the page before."""
    out = {}
    for seg in segments:
        if len(seg.origin_nm) < 2:
            continue
        rows, pixel = int(seg.data["page_rows"]), seg.pixel_nm
        expected = seg.signs[:-1, 1] * rows * pixel[1]
        step = np.diff(seg.origin_nm, axis=0)
        along = step[:, 1] - expected
        out[seg.name] = {
            "pages": len(seg.origin_nm),
            "page_step_um": float(np.median(step[:, 1])) / 1000,
            "rows_x_pixel_um": float(np.median(expected)) / 1000,
            "along_ppm": float(np.median(along / np.abs(expected)) * 1e6),
            "along_max_nm": float(np.max(np.abs(along - np.median(along)))),
            "across_max_nm": float(np.max(np.abs(step[:, 0] - np.median(step[:, 0])))),
        }
    return out


def register(
    results,
    output,
    *,
    placement=None,
    methods=None,
    pitch_nm=None,
    origin_um=None,
    progress=None,
):
    """Write the registration maps of a stripe run into `output`; return the summary."""
    say = progress or (lambda line: None)
    results, output = Path(results), Path(output)
    place = None if placement is None else Placement(placement)
    manifest, segments, left_out = load_segments(results, place)
    available = list(manifest.get("hole_methods", []))
    if "harmonic" in manifest["settings"]["methods"]:
        available.append("harmonic")
    chosen = list(methods or available)
    missing = [m for m in chosen if m not in available]
    if missing or not chosen:
        raise ValueError(
            f"This run has positions from {', '.join(available) or 'no method'}; "
            f"not from {', '.join(missing) or 'any'}"
        )
    if pitch_nm is not None:
        pitch_nm = (pitch_nm[0], pitch_nm[-1])
    lattices = manifest.get("reference_lattices", [])
    first = segments[0]
    grid = design_grid(
        first.data["reference_basis_px"][0],
        lattices[0] if lattices else "oblique",
        first.pixel_nm,
        first.signs[0],
        pitch_nm,
    )
    for line in grid.warnings:
        say(f"Warning: {line}")
    if len(lattices) > 1:
        say(
            f"Warning: the run has {len(lattices)} references; the design grid comes "
            "from the first"
        )
    say(
        f"Design grid: steps ({grid.steps[0, 0]:g}, {grid.steps[0, 1]:g}) and "
        f"({grid.steps[1, 0]:g}, {grid.steps[1, 1]:g}) nm; the reference measures "
        f"({grid.measured[0, 0]:.3f}, {grid.measured[0, 1]:.3f}) and "
        f"({grid.measured[1, 0]:.3f}, {grid.measured[1, 1]:.3f}) nm"
    )
    maps = {"scan": segments} if place else {seg.name: [seg] for seg in segments}
    output.mkdir(parents=True, exist_ok=True)
    summary = {
        "results": str(results.resolve()),
        "placement": None if place is None else str(place.path.resolve()),
        "segments": [seg.name for seg in segments],
        "segments_left_out": left_out,
        "pixel_nm": first.pixel_nm,
        "design": {
            "lattice": grid.lattice,
            "steps_nm": grid.steps,
            "measured_steps_nm": grid.measured,
            "given_pitch_nm": pitch_nm,
            "warnings": grid.warnings,
        },
        "placement_checks": placement_checks(segments) if place else {},
        "maps": {},
    }
    for method in chosen:
        for name, members in maps.items():
            folder = output / method / name
            result = _map(
                members, method, grid, origin_um, folder, say, place is not None
            )
            summary["maps"].setdefault(method, {})[name] = result
            if not result:
                say(
                    f"{method}, {name}: no positions. The run measured {method} "
                    "without its GPU kernels, which alone find positions"
                )
            else:
                terms = result["straight_terms"]
                say(
                    f"{method}, {name}: {result['holes']:,} holes in {result['tiles']:,} "
                    f"tiles; rotation {terms['rotation_urad']:.2f} urad, scale "
                    f"{terms['scale_x_ppm']:.2f} / {terms['scale_y_ppm']:.2f} ppm; tile "
                    "error without the six terms, robust SD "
                    + " / ".join(f"{v:.3f}" for v in result["tile_residual_sd_nm"])
                    + " nm (x / y)"
                )
    (output / "registration.json").write_text(
        json.dumps(native(summary), indent=2, allow_nan=False), encoding="utf-8"
    )
    return native(summary)


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("results", type=Path, help="Output folder of actis.stripes")
    parser.add_argument(
        "--output", type=Path, required=True, help="Folder for the maps"
    )
    parser.add_argument(
        "--placement",
        type=Path,
        help="CSV with the stage position of every page (stripe, vertical, page, "
        "x_um, y_um, column_sign, row_sign). Without it, each segment is mapped alone",
    )
    parser.add_argument(
        "--method",
        nargs="+",
        choices=METHODS,
        help="Methods to map (default: every method of the run that gives positions)",
    )
    parser.add_argument(
        "--pitch-nm",
        type=float,
        nargs="+",
        metavar=("X", "Y"),
        help="Design step along x, and of the rows along y if it differs (default: "
        "the reference's pitch rounded to whole nm)",
    )
    parser.add_argument(
        "--origin-um",
        type=float,
        nargs=2,
        metavar=("X", "Y"),
        help="Make the tile nearest this point have zero error (default: the median "
        "tile). Without --placement, in each segment's own pixels times the pixel size",
    )
    return parser


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.pitch_nm is not None and not 1 <= len(args.pitch_nm) <= 2:
        parser.error("--pitch-nm takes one or two values")
    start = perf_counter()
    try:
        register(
            args.results,
            args.output,
            placement=args.placement,
            methods=args.method,
            pitch_nm=args.pitch_nm,
            origin_um=args.origin_um,
            progress=lambda line: print(line, flush=True),
        )
    except (OSError, ValueError) as error:
        parser.exit(1, f"ACTIS registration: {error}\n")
    print(f"Maps in {args.output.resolve()} | {perf_counter() - start:.0f} s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
