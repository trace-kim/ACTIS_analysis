import csv
import json
import warnings

import numpy as np
import pytest

from actis import truthmap
from actis.truthmap import (
    Scan,
    combine,
    find_offset,
    main,
    middle_offset,
    nanmedian,
    on_grid,
    pair_map,
    solve,
    turned,
)

STRIPE = 10  # cells across a stripe
NOISE = 0.2
OFFSET_SD = 0.8


# Fine structure: plane waves of 30 to 120 um, about 0.3 SD in all. A map without
# it gives the shift search nothing to hold on to.
_WAVES = np.random.default_rng(99)
_K = 2 * np.pi / _WAVES.uniform(30, 120, 40)
_ANGLE = _WAVES.uniform(0, np.pi, 40)
_PHASE = _WAVES.uniform(0, 2 * np.pi, 40)


def truth(y, x):
    """The map at (y, x) um: two blobs, a slope across the area and fine structure."""
    blob = lambda y0, x0, w: np.exp(-((y - y0) ** 2 + (x - x0) ** 2) / (2 * w**2))
    fine = sum(
        np.cos(k * (np.cos(t) * y + np.sin(t) * x) + p) for k, t, p in zip(_K, _ANGLE, _PHASE)
    ) * (0.3 / np.sqrt(20))
    return 1.3 * blob(400, 450, 160) - 1.1 * blob(900, 1100, 140) + (700 - x) / 500 + fine


def zero_scan(rng, origin, shape, cell, name="zero", wrong=0.0, empty=0.0):
    """A 0° scan: stripes run down the columns, one offset per stripe."""
    y = origin[0] + (np.arange(shape[0]) + 0.5)[:, None] * cell[0]
    x = origin[1] + (np.arange(shape[1]) + 0.5)[None, :] * cell[1]
    stripes = np.arange(shape[1]) // STRIPE
    offsets = OFFSET_SD * rng.standard_normal(stripes.max() + 1)
    values = truth(y, x) + offsets[stripes][None, :] + NOISE * rng.standard_normal(shape)
    values = _spoil(rng, values, wrong, empty)
    return Scan(name, {"raw": values, "half": values / 2}, tuple(cell), stripes + 1), offsets[stripes]


def ninety_scan(rng, origin, shape, cell, back, name="ninety", wrong=0.0, empty=0.0):
    """A 90° scan of the area whose corner is `origin` in the 0° frame.

    `shape` and `cell` are in the 0° frame, where its stripes run along the
    rows. It is stored in its own frame, stripes down the columns, so that
    numpy.rot90(stored, back) is the 0° frame again.
    """
    y = origin[0] + (np.arange(shape[0]) + 0.5)[:, None] * cell[0]
    x = origin[1] + (np.arange(shape[1]) + 0.5)[None, :] * cell[1]
    stripes = np.arange(shape[0]) // STRIPE
    offsets = OFFSET_SD * rng.standard_normal(stripes.max() + 1)
    values = truth(y, x) + offsets[stripes][:, None] + NOISE * rng.standard_normal(shape)
    values = _spoil(rng, values, wrong, empty)
    own = np.rot90(values, -back)
    # The own frame's columns are the 0° frame's rows, in the order the turn gives.
    order = np.rot90(np.broadcast_to(np.arange(shape[0])[:, None], shape), -back)[0]
    own_cell = (cell[1], cell[0])
    scan = Scan(name, {"raw": own, "half": own / 2}, own_cell, stripes[order] + 1)
    return scan, offsets[stripes]


def _spoil(rng, values, wrong, empty):
    values = values.copy()
    bad = rng.random(values.shape) < wrong
    values[bad] += rng.choice([-6.0, 6.0], bad.sum())
    values[rng.random(values.shape) < empty] = np.nan
    return values


def test_nanmedian_matches_numpy():
    rng = np.random.default_rng(0)
    values = rng.standard_normal((37, 23))
    values[rng.random(values.shape) < 0.3] = np.nan
    values[:, 4] = np.nan
    for axis in (0, 1, None):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            expected = np.nanmedian(values, axis=axis)
        np.testing.assert_allclose(nanmedian(values, axis=axis), expected, equal_nan=True)


def test_pair_map_of_the_page_example():
    T = np.array([[1, 2, 3], [2, 6, 4], [3, 4, 5]], float)
    A = T + np.array([2.0, 0.0, 1.0])[None, :]
    B = T + np.array([3.0, 0.0, -2.0])[:, None]
    pair = pair_map(A, B, least=1)
    np.testing.assert_array_equal(pair.F, T - 3)
    np.testing.assert_array_equal(pair.a, [2, 0, 1])
    np.testing.assert_array_equal(pair.b, [3, 0, -2])


def test_pair_map_removes_offsets_and_wrong_cells():
    rng = np.random.default_rng(1)
    zero, _ = zero_scan(rng, (0, 0), (150, 160), (10, 10), wrong=0.005, empty=0.02)
    ninety, _ = ninety_scan(rng, (0, 0), (150, 160), (10, 10), back=1, wrong=0.005, empty=0.02)
    B = turned(ninety.values["raw"], ninety.cell_um, 1)[0]
    pair = pair_map(zero.values["raw"], B)
    y = (np.arange(150) + 0.5)[:, None] * 10
    x = (np.arange(160) + 0.5)[None, :] * 10
    T = truth(y, x)
    error = pair.F - (T - np.nanmedian(np.where(np.isfinite(pair.F), T, np.nan)))
    assert np.nanstd(error) < 1.15 * NOISE / np.sqrt(2)
    assert np.nanmax(np.abs(error)) < 6 * NOISE  # the wrong cells are out
    assert pair.left_out > 0.8 * 2 * 0.005 * 150 * 160


@pytest.mark.parametrize("reach", [60.0, 300.0])
def test_find_offset_with_different_cells(reach):
    rng = np.random.default_rng(2)
    zero, _ = zero_scan(rng, (0, 0), (130, 140), (10, 10))
    # The 90° scan's cells are 2 % larger and its corner lies 37 um down, 52 um left.
    ninety, _ = ninety_scan(rng, (37, -52), (127, 141), (10.2, 10.2), back=-1)
    B, cell, _, _ = turned(ninety.values["raw"], ninety.cell_um, -1)
    start = (37 + 20.0, -52 - 15.0) if reach < 100 else None
    offset, record = find_offset(zero.values["raw"], zero.cell_um, B, cell, reach_um=reach, start_um=start)
    assert abs(offset[0] - 37) <= 10 and abs(offset[1] + 52) <= 10
    assert record["best_score"] < 0.8 * record["median_score"]
    assert not record["on_edge"]


def test_find_offset_on_a_central_window(monkeypatch):
    rng = np.random.default_rng(2)
    zero, _ = zero_scan(rng, (0, 0), (130, 140), (10, 10))
    ninety, _ = ninety_scan(rng, (37, -52), (127, 141), (10, 10), back=1)
    B, cell, _, _ = turned(ninety.values["raw"], ninety.cell_um, 1)
    monkeypatch.setattr(truthmap, "SEARCH_CELLS", 4000)
    offset, record = find_offset(zero.values["raw"], zero.cell_um, B, cell, reach_um=100)
    window = record["window"]
    cells = (window["rows"][1] - window["rows"][0]) * (window["columns"][1] - window["columns"][0])
    assert 0 < cells <= 4000
    assert abs(offset[0] - 37) <= 5 and abs(offset[1] + 52) <= 5
    assert record["offset_um"] == list(offset)


def test_middle_offset_is_the_middle_of_the_range_that_places_alike():
    # Cells of 10: every offset in (35, 45] puts the same map cell under each grid centre.
    assert middle_offset(20, 10.0, 45.0, 30, 10.0) == pytest.approx(40.0)
    assert middle_offset(20, 10.0, 36.0, 30, 10.0) == pytest.approx(40.0)
    placed = [on_grid(np.arange(30.0)[:, None], (10, 10), (o, 0), (20, 1), (10, 10))[1] for o in (35.01, 40, 45)]
    assert all((p == placed[0]).all() for p in placed)


def test_on_grid_takes_the_cell_under_each_centre():
    values = np.arange(12.0).reshape(3, 4)
    out, rows, columns = on_grid(values, (10, 10), (10, -10), (4, 4), (10, 10))
    np.testing.assert_array_equal(rows, [-1, 0, 1, 2])
    np.testing.assert_array_equal(columns, [1, 2, 3, -1])
    assert np.isnan(out[0]).all() and np.isnan(out[:, 3]).all()
    np.testing.assert_array_equal(out[1:, :3], values[:, 1:])


def test_combine_sets_each_median_to_zero():
    base = np.arange(20.0).reshape(4, 5)
    maps = [base + 3, base - 1, base + 0.5]
    maps[1][0, 0] = np.nan
    mean, _, repeat = combine(maps)
    assert np.isnan(mean[0, 0])
    np.testing.assert_allclose(mean[1:], (base - np.nanmedian(np.where(np.isnan(maps[1]), np.nan, base)))[1:])
    assert repeat == pytest.approx(0.0, abs=1e-12)


def make_pairs(rng, misread=1.0):
    """Three pairs of one area; every scan lies a little apart from the others."""
    pairs, truths = [], []
    corners = [(0, 0), (23, -18), (-31, 27)]
    shifts = [(12, -24), (-28, 9), (5, 33)]
    turns = [1, -1, 1]
    for k in range(3):
        z, a = zero_scan(rng, corners[k], (140, 150), (10, 10), name=f"zero{k + 1}", wrong=0.003, empty=0.01)
        corner = (corners[k][0] + shifts[k][0], corners[k][1] + shifts[k][1])
        n, b = ninety_scan(rng, corner, (138, 152), (10, 10), back=turns[k], name=f"ninety{k + 1}",
                           wrong=0.003, empty=0.01)
        n.cell_um = (n.cell_um[0] * misread, n.cell_um[1] * misread)
        pairs.append((z, n))
        truths.append((a, b, corners[k], shifts[k], turns[k]))
    return pairs, truths


def test_solve_three_pairs(tmp_path):
    rng = np.random.default_rng(3)
    pairs, truths = make_pairs(rng)
    lines = []
    summary = solve(pairs, tmp_path, reach_um=80, say=lines.append, figures=False)

    for k, (record, (_, _, corner, shift, turn)) in enumerate(zip(summary["pairs"], truths)):
        assert record["turn"] == {1: "ccw", -1: "cw"}[turn]
        assert abs(record["offset_um"][0] - shift[0]) <= 5 and abs(record["offset_um"][1] - shift[1]) <= 5
        assert not record["warnings"], record["warnings"]
        if k:
            found = record["to_first_pair"]["offset_um"]
            assert abs(found[0] - corner[0]) <= 5 and abs(found[1] - corner[1]) <= 5

    for method in ("raw", "half"):
        results = summary["results"][method]
        scale = 1.0 if method == "raw" else 0.5
        # Two pair maps differ by the noise of four scans over two, per cell: NOISE / sqrt(2) each.
        assert results["repeatability"] == pytest.approx(scale * NOISE / np.sqrt(2), rel=0.25)
        with np.load(tmp_path / method / "maps.npz") as maps:
            mean = maps["mean"]
        y = (np.arange(140) + 0.5)[:, None] * 10
        x = (np.arange(150) + 0.5)[None, :] * 10
        T = scale * truth(y, x)
        T = np.where(np.isfinite(mean), T, np.nan)
        assert np.nanstd(mean - (T - np.nanmedian(T))) < 1.3 * scale * NOISE / np.sqrt(6)

    # The offsets of every scan against the mean map are its stripe offsets, up to one constant.
    with open(tmp_path / "offsets.csv", encoding="utf-8") as table:
        rows = [r for r in csv.DictReader(table) if r["method"] == "raw"]
    for k, (a, b, _, _, _) in enumerate(truths, 1):
        for angle, true in (("0", a), ("90", b)):
            mine = [r for r in rows if r["pair"] == str(k) and r["angle"] == angle]
            assert len(mine) > 0.9 * len(true)
            found = np.array([float(r["offset"]) for r in mine])
            # Lines of the 90° scan are its own columns; they map to the 0° rows through the turn.
            line = np.array([int(r["line"]) for r in mine])
            if angle == "90":
                rows_of_lines = line if truths[k - 1][4] == -1 else len(true) - 1 - line
                expected = true[rows_of_lines]
            else:
                expected = true[line]
            difference = found - expected
            assert np.std(difference) < 0.05
    stripes = {r["stripe"] for r in rows}
    assert "" not in stripes

    written = json.loads((tmp_path / "summary.json").read_text(encoding="utf-8"))
    assert written["methods"] == ["raw", "half"]


def test_solve_finds_a_mirrored_scan(tmp_path):
    rng = np.random.default_rng(6)
    pairs, truths = make_pairs(rng)
    zero, ninety = pairs[0]
    # Rows reversed in the scan's own frame: built with the other row order than the 0° scan.
    ninety.values = {name: values[::-1] for name, values in ninety.values.items()}
    summary = solve([(zero, ninety)], tmp_path, reach_um=80, say=lambda line: None, figures=False)
    record = summary["pairs"][0]
    assert record["turn"] == "ccw-mirrored"
    shift = truths[0][3]
    assert abs(record["offset_um"][0] - shift[0]) <= 5 and abs(record["offset_um"][1] - shift[1]) <= 5
    assert any("mirrored" in w for w in record["warnings"])
    assert summary["results"]["raw"]["pairs"][0]["sd_d"] < 1.2 * NOISE * np.sqrt(2)


def test_solve_warns_when_the_cell_size_is_wrong(tmp_path):
    rng = np.random.default_rng(4)
    pairs, _ = make_pairs(rng, misread=1.03)
    summary = solve(pairs[:1], tmp_path, reach_um=80, say=lambda line: None, figures=False)
    assert any("different shifts" in w for w in summary["pairs"][0]["warnings"])


def test_command_line(tmp_path):
    rng = np.random.default_rng(5)
    pairs, _ = make_pairs(rng)
    names = []
    for zero, ninety in pairs[:2]:
        for scan in (zero, ninety):
            path = tmp_path / f"{scan.name}.npz"
            np.savez(path, values_raw=scan.values["raw"].astype(np.float32), cell_um=np.array(scan.cell_um),
                     stripe=scan.stripe)
            names.append(str(path))
    out = tmp_path / "out"
    code = main(["--pair", names[0], names[1], "--pair", names[2], names[3], "--output", str(out),
                 "--reach-um", "80"])
    assert code == 0
    for name in ("summary.json", "offsets.csv", "alignment.npz", "alignment.png", "raw/maps.npz",
                 "raw/maps.png", "raw/residuals.npz", "raw/residuals.png", "raw/pair1.npz", "raw/pair1.png",
                 "raw/pair2.npz", "raw/pair2.png"):
        assert (out / name).is_file(), name
    with np.load(out / "raw" / "pair1.npz") as pair:
        for stage in ("A", "A_median_subtracted", "B", "D", "A1", "B1", "d", "F", "a", "b", "left_out"):
            assert stage in pair.files, stage
        assert pair["F"].shape == pair["A"].shape
    with np.load(out / "raw" / "residuals.npz") as residuals:
        assert {"pair1_0", "pair1_90", "pair2_0", "pair2_90"} <= set(residuals.files)
    with np.load(out / "alignment.npz") as alignment:
        assert "pair1_ccw_surface" in alignment.files and "pair2_to_pair1_surface" in alignment.files
    assert main(["--pair", names[0], str(tmp_path / "missing.npz"), "--output", str(out)]) == 1
