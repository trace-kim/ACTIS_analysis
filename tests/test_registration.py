import csv

import numpy as np
import pytest
from scipy.spatial import cKDTree

from actis.fit import array_backend
from actis.registration import (
    Placement,
    _chunks,
    design_grid,
    follow,
    load_segments,
    main,
    register,
    straight_terms,
)
from actis.stripes import HOLE_NONE, HoleFile, measure_stripes
from actis.synthetic import _aperture, _capture

PIXEL_NM, PITCH_NM, CD_PX = 21.0, 142.0, 3.6
PAGE_ROWS, PAGES, WIDTH, SIDE = 150, 4, 416, 96
MOVED_ROW, MOVED_PX = 40, 0.1  # one row of holes written 2.1 nm low


@pytest.fixture(scope="module")
def cuda():
    try:
        return array_backend("cuda")
    except RuntimeError as exc:
        pytest.skip(str(exc))


def render(height, width, moved_row=None):
    """8-bit holes on a 142 nm grid, and the true centre (x, y) of every hole."""
    pitch = PITCH_NM / PIXEL_NM
    rows, columns = np.mgrid[-1 : int(height / pitch) + 2, -1 : int(width / pitch) + 2]
    centres = (
        np.array([0.3, 0.2]) + np.column_stack((columns.ravel(), rows.ravel())) * pitch
    )
    if moved_row is not None:
        centres[rows.ravel() == moved_row, 1] += MOVED_PX
    size = [CD_PX] * len(centres)
    aperture = _aperture((height, width), centres, size, size, True, 1.0, 0.0, 6)
    image = 170 * _capture(aperture, (0.7, 0.7), 6, height, width) + 30
    return np.clip(np.rint(image), 0, 255).astype(np.uint8), centres


def test_hole_files_hold_their_rows_in_a_standard_npy(tmp_path):
    file = HoleFile(tmp_path / "1_1_holes_model.npy", columns=3, seeds=5)
    blocks = [np.full((rows, 3, 5, 2), HOLE_NONE, dtype=np.int16) for rows in (2, 1, 4)]
    blocks[1][0, 2, 4] = (123, -7)
    for block in blocks:
        file.append(block)
    part = file.finish()
    assert part.name == "1_1_holes_model.npy.part"
    saved = np.load(part, mmap_mode="r")
    assert saved.shape == (7, 3, 5, 2) and saved.dtype == np.int16
    np.testing.assert_array_equal(saved, np.concatenate(blocks))
    del saved
    with pytest.raises(ValueError, match="does not fit"):
        HoleFile(tmp_path / "other.npy", 3, 5).append(np.zeros((1, 2, 5, 2)))
    lost = HoleFile(tmp_path / "lost.npy", 3, 5)
    lost.discard()
    assert not (tmp_path / "lost.npy.part").exists()


def test_the_design_grid_is_the_reference_pitch_in_whole_nm():
    pixel = np.array([21.0, 21.0])
    # 6.7615 px of 21 nm is 141.99 nm: a 142 nm square grid.
    grid = design_grid([[6.7615, 0.0001], [0.0, 6.7616]], "square", pixel, [1, 1])
    np.testing.assert_allclose(grid.steps, [[142, 0], [0, 142]])
    assert not grid.warnings
    # Stored upside down: the rows step toward -y on the map.
    flipped = design_grid([[6.7615, 0.0], [0.0, 6.7616]], "square", pixel, [1, -1])
    np.testing.assert_allclose(flipped.steps, [[142, 0], [0, -142]])
    # Rectangular and staggered grids round each step on its own.
    rect = design_grid([[0.0, 9.52], [6.7615, 0.0]], "rectangular", pixel, [1, 1])
    np.testing.assert_allclose(rect.steps, [[142, 0], [0, 200]])
    stagger = design_grid([[7.62, 0.0], [-3.81, 5.71]], "staggered", pixel, [1, 1])
    np.testing.assert_allclose(stagger.steps, [[160, 0], [-80, 120]])
    # A pitch far from a whole nm is warned of; a given one is used as it is.
    off = design_grid([[6.78, 0.0], [0.0, 6.78]], "square", pixel, [1, 1])
    assert (
        off.steps[0, 0] == 142 and "142.380 nm is 0.380 nm from 142" in off.warnings[0]
    )
    given = design_grid(
        [[6.78, 0.0], [0.0, 6.78]], "square", pixel, [1, 1], (142.5, 142.5)
    )
    np.testing.assert_allclose(given.steps, [[142.5, 0], [0, 142.5]])
    # A turned array keeps its measured steps.
    turn = np.deg2rad(3)
    turned = [
        [6.76 * np.cos(turn), 6.76 * np.sin(turn)],
        [-6.76 * np.sin(turn), 6.76 * np.cos(turn)],
    ]
    kept = design_grid(turned, "square", pixel, [1, 1])
    np.testing.assert_allclose(kept.steps, kept.measured)
    assert "turned 3.00 degrees" in kept.warnings[0]
    with pytest.raises(ValueError, match="--pitch-nm needs"):
        design_grid(turned, "square", pixel, [1, 1], (142, 142))


def test_errors_beyond_half_a_step_are_followed_from_tile_to_tile():
    grid = design_grid(
        [[6.7619, 0.0], [0.0, 6.7619]], "square", np.array([21.0, 21.0]), [1, 1]
    )
    y, x = np.mgrid[0:60, 0:12] * 10_000.0  # tile centres, 10 um apart, in nm
    points = np.column_stack((x.ravel(), y.ravel()))
    # A turn of 300 urad and a scale of 100 ppm: errors up to 180 nm, past half a step.
    rng = np.random.default_rng(3)
    true = points @ np.array([[100e-6, 300e-6], [-300e-6, 0.0]]) + rng.normal(
        0, 0.2, points.shape
    )
    wrapped = grid.wrap(true)
    assert np.abs(wrapped).max() <= 71.0 and np.abs(true).max() > 150
    out, part = follow(points, wrapped, np.ones(len(points)), grid, 16_000)
    moved = out - true
    np.testing.assert_allclose(moved, moved[:1].repeat(len(moved), 0), atol=1e-6)
    np.testing.assert_allclose(grid.wrap(moved[0]), 0, atol=1e-6)  # whole steps only
    assert (part == 0).all()

    # Two areas with no tile between them: the smaller is moved by whole steps
    # to lie nearest the larger, and is told apart.
    far = points[:, 1] > 400_000
    points[far, 1] += 100_000
    out, part = follow(points, grid.wrap(true), np.ones(len(points)), grid, 16_000)
    assert set(part[far]) == {1} and set(part[~far]) == {0}
    np.testing.assert_allclose(
        out[~far] - true[~far], (out - true)[:1].repeat((~far).sum(), 0), atol=1e-6
    )


def test_straight_terms_are_found_and_far_tiles_left_out():
    rng = np.random.default_rng(5)
    points = rng.uniform(0, 1e6, (400, 2))
    matrix = np.array([[2e-6, -3e-6], [5e-6, -1e-6]])
    errors = (
        4.0 + (points - points.mean(0)) @ matrix.T + rng.normal(0, 0.05, points.shape)
    )
    errors[:5] += 30  # five tiles far off
    t, found, _, kept, _ = straight_terms(points, errors, 10_000)
    np.testing.assert_allclose(found, matrix, atol=2e-8)
    np.testing.assert_allclose(t, 4.0, atol=0.02)
    assert not kept[:5].any() and kept[5:].all()
    # Tiles in a single column give no terms across.
    column = points.copy()
    column[:, 0] = 7.0
    _, none, *_ = straight_terms(column, errors, 10_000)
    assert (none[:, 0] == 0).all() and none[0, 1] != 0


def test_the_placement_file_is_read_and_checked(tmp_path):
    def write(
        lines,
        header=(
            "stripe",
            "vertical",
            "page",
            "x_um",
            "y_um",
            "column_sign",
            "row_sign",
        ),
    ):
        path = tmp_path / "placement.csv"
        with path.open("w", newline="") as file:
            writer = csv.writer(file)
            writer.writerow(header)
            writer.writerows(lines)
        return path

    place = Placement(write([[1, 1, 0, 10, 20, 1, -1], [1, 1, 1, 10, 16.85, 1, -1]]))
    origin, signs = place.pages(1, 1, [1, 0])
    np.testing.assert_allclose(origin, [[10_000, 16_850], [10_000, 20_000]])
    np.testing.assert_array_equal(signs, [[1, -1], [1, -1]])
    with pytest.raises(ValueError, match="lacks 1 pages of segment 1_1: 2"):
        place.pages(1, 1, [0, 1, 2])
    with pytest.raises(ValueError, match="no page of segment 2_1"):
        place.pages(2, 1, [0])
    with pytest.raises(ValueError, match="given twice"):
        Placement(write([[1, 1, 0, 1, 2, 1, 1], [1, 1, 0, 1, 2, 1, 1]]))
    with pytest.raises(ValueError, match=r"signs \+1 or -1"):
        Placement(write([[1, 1, 0, 1, 2, 1, 0]]))
    with pytest.raises(ValueError, match="no column row_sign"):
        Placement(
            write(
                [[1, 1, 0, 1, 2, 1]],
                header=("stripe", "vertical", "page", "x_um", "y_um", "column_sign"),
            )
        )


def test_a_moved_row_of_holes_shows_in_the_map(cuda, tmp_path):
    tifffile = pytest.importorskip("tifffile")
    reference, _ = render(256, 256)
    tifffile.imwrite(tmp_path / "reference.tiff", reference, photometric="minisblack")
    strip, centres = render(PAGES * PAGE_ROWS, WIDTH, moved_row=MOVED_ROW)
    pages = strip.reshape(PAGES, PAGE_ROWS, WIDTH)
    columns = (WIDTH + 3 * 32) // 4
    folder = tmp_path / "scan" / "RAW" / "S1"
    folder.mkdir(parents=True)
    for k in range(4):
        board = pages[..., k * (columns - 32) : k * (columns - 32) + columns]
        tifffile.imwrite(folder / f"1_1_{k + 1}.tiff", board, photometric="minisblack")
    run = tmp_path / "run"
    manifest = measure_stripes(
        tmp_path / "scan",
        run,
        reference=tmp_path / "reference.tiff",
        tile_um=SIDE * PIXEL_NM / 1000,
        pixel_nm=PIXEL_NM,
        shape="square",
        methods=("raw", "contour", "flux", "model", "harmonic"),
    )
    entry = manifest["segments"][0]
    assert entry["status"] == "complete", entry.get("traceback") or entry.get("error")
    assert manifest["hole_methods"] == ["contour", "flux", "model"]
    assert manifest["reference_lattices"] == ["square"]
    assert entry["holes"] == {
        m: f"1_1_holes_{m}.npy" for m in ("contour", "flux", "model")
    }
    assert not list(run.glob("*.part"))
    data = np.load(run / "1_1.npz")
    assert data["tile_shift_px"].shape == (6, 4, 2)
    assert np.isfinite(data["tile_harmonic_px"]).all()

    # The saved centres put every hole where it was drawn.
    _, segments, _ = load_segments(run)
    truth = cKDTree(centres)
    for method, tolerance in (("model", 0.03), ("flux", 0.05), ("contour", 0.06)):
        found = np.concatenate(
            [np.column_stack((x, y)) for _, x, y, *_ in _chunks(segments[0], method)]
        )
        distance, _ = truth.query(found)
        assert len(found) > 3000 and distance.max() < tolerance, method

    # Without a placement, the segment is mapped in its own pixels: y grows
    # with the rows, and the moved row reads +2.1 nm.
    lines = []
    summary = register(run, tmp_path / "maps", progress=lines.append)
    assert np.allclose(summary["design"]["steps_nm"], [[142, 0], [0, 142]])
    assert set(summary["maps"]) == {"contour", "flux", "model", "harmonic"}
    for method in ("model", "flux"):
        rows = np.load(tmp_path / "maps" / method / "1_1" / "rows.npz")
        y = rows["error_y_nm"]
        moved = np.argmax(np.abs(y))
        assert y[moved] == pytest.approx(MOVED_PX * PIXEL_NM, abs=0.15), method
        assert rows["y_um"][moved] == pytest.approx(
            (0.2 + MOVED_ROW * PITCH_NM / PIXEL_NM) * 0.021, abs=1e-3
        )
        others = np.delete(y, moved)
        assert np.abs(others).max() < 0.15, method
    result = summary["maps"]["model"]["1_1"]
    assert result["holes"] > 3000 and result["parts"] == 1
    assert all(
        (tmp_path / "maps" / "model" / "1_1" / name).is_file()
        for name in ("map.png", "rows.png", "pixel.png", "tiles.npz")
    )
    assert (tmp_path / "maps" / "registration.json").is_file()

    # With a placement whose rows run toward -y, the same row reads -2.1 nm;
    # a page that the stage put 5 nm too far in x shows +5 nm.
    placement = tmp_path / "placement.csv"
    with placement.open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(
            ["stripe", "vertical", "page", "x_um", "y_um", "column_sign", "row_sign"]
        )
        for page in range(PAGES):
            y = 2000 - page * PAGE_ROWS * PIXEL_NM / 1000
            writer.writerow([1, 1, page, 1000 + (0.005 if page == 1 else 0), y, 1, -1])
    placed = register(run, tmp_path / "placed", placement=placement, methods=["model"])
    assert placed["placement_checks"]["1_1"]["across_max_nm"] == pytest.approx(5.0)
    rows = np.load(tmp_path / "placed" / "model" / "scan" / "rows.npz")
    moved = np.argmax(np.abs(rows["error_y_nm"]))
    assert rows["error_y_nm"][moved] == pytest.approx(-MOVED_PX * PIXEL_NM, abs=0.15)
    page = np.floor((2000 - rows["y_um"]) * 1000 / (PAGE_ROWS * PIXEL_NM)).astype(int)
    x = rows["error_x_nm"]
    assert x[page == 1].mean() - x[page != 1].mean() == pytest.approx(5.0, abs=0.1)

    # A tile with zero error where asked, and the command line.
    zero = register(run, tmp_path / "zero", methods=["harmonic"], origin_um=(1.0, 1.0))
    tiles = np.load(tmp_path / "zero" / "harmonic" / "1_1" / "tiles.npz")
    nearest = np.argmin(np.hypot(tiles["x_um"] - 1, tiles["y_um"] - 1))
    np.testing.assert_allclose(tiles["error_nm"][nearest], 0, atol=1e-9)
    assert zero["maps"]["harmonic"]["1_1"]["origin"] == {"near_um": [1.0, 1.0]}
    assert (
        main(
            [
                str(run),
                "--output",
                str(tmp_path / "cli"),
                "--method",
                "model",
                "--pitch-nm",
                "142",
            ]
        )
        == 0
    )
    with pytest.raises(SystemExit):
        main([str(run), "--output", str(tmp_path / "cli"), "--method", "raw"])


def test_a_failed_segment_leaves_no_hole_file(cuda, tmp_path, monkeypatch):
    tifffile = pytest.importorskip("tifffile")
    from actis import stripes

    reference, _ = render(256, 256)
    tifffile.imwrite(tmp_path / "reference.tiff", reference, photometric="minisblack")
    strip, _ = render(2 * PAGE_ROWS, WIDTH)
    pages = strip.reshape(2, PAGE_ROWS, WIDTH)
    columns = (WIDTH + 3 * 32) // 4
    folder = tmp_path / "scan" / "RAW" / "S1"
    folder.mkdir(parents=True)
    for k in range(4):
        board = pages[..., k * (columns - 32) : k * (columns - 32) + columns]
        tifffile.imwrite(folder / f"1_1_{k + 1}.tiff", board, photometric="minisblack")
    added = stripes.Positions.add

    def fails_later(self, *args):
        if self.shift:
            raise ValueError("disk full")
        return added(self, *args)

    monkeypatch.setattr(stripes.Positions, "add", fails_later)
    manifest = measure_stripes(
        tmp_path / "scan",
        tmp_path / "run",
        reference=tmp_path / "reference.tiff",
        tile_um=SIDE * PIXEL_NM / 1000,
        pixel_nm=PIXEL_NM,
        shape="square",
        methods=("model",),
    )
    entry = manifest["segments"][0]
    assert (entry["status"], entry["error"]) == ("failed", "disk full")
    assert sorted(p.name for p in (tmp_path / "run").iterdir()) == ["stripes.json"]
