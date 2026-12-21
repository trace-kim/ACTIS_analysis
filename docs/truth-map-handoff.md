# Truth map on the workstation: handoff

For the agent on the workstation, which has the real scans, the stripe results and the header reader.
The development side wrote and tested the method on simulated scans only. What is still to build here
is the step from each scan's stripe results to one map per scan. Then run the method on the three
pairs, check what it gives, and report back.

## What the user wants

The user has six scans of the same area: three with the mask at 0° and three at 90°. Each scan has
an unknown offset per stripe. Each pair (one 0° scan with one 90° scan) gives one map without those
offsets. The three pair maps give the repeatability, and each scan minus the mean map gives that
scan's offsets, to fit against equipment parameters later. **Solve the pairs one by one, never all six
scans together.** The user also wants every intermediate map, to review.

`docs/truth-map-intro-ko.html` explains the method (in Korean). In short, take A, the 0° scan, and B,
the 90° scan turned onto A's grid:

    A(r, c) = T(r, c) + a(c) + noise        a: one constant per column (stripe) of the 0° scan
    B(r, c) = T(r, c) + b(r) + noise        b: one constant per row (stripe) of the 90° scan
    D = A - B = a(c) - b(r)                 T cancels
    F = (A - a + B - b) / 2                 the map, up to one constant (median set to 0)

## What is in the repository

- `src/actis/truthmap.py`: the method, the placement search, the combination of pairs, the
  residuals, the pictures, and the command. The module docstring lists the input and every output
  file.
- `scripts/truth_map.py` (also `actis-truthmap` when the package is installed): the command.
- `tests/test_truthmap.py`: simulated scans with known stripe offsets, turns, shifts, a mirrored
  scan and a wrong cell size.

## The input to build: one `.npz` per scan

| Key | Content |
|---|---|
| `values_<method>` | float array (rows, columns): one cell per tile, in **the scan's own frame**. The stripes run down the columns, stripe 1 at the left and stripe N+1 to the right of stripe N. Row 0 is at the top of the mask as this scan sees it. NaN where a cell has no tile. One array per method (`values_raw`, `values_harmonic`, …). |
| `cell_um` | `[along the stripe, across it]`: the size of one cell in µm |
| `stripe` | optional, int array (columns,): the stripe of each column, 0 for a column without tiles. Only used to label `offsets.csv`. |

A 90° scan is built **exactly like a 0° scan, in its own frame, not turned**. The command finds the
turn itself: it tries `numpy.rot90(…, 1)` and `(…, -1)`, each also with the rows reversed, and keeps
the best. A reversed (mirrored) fit only means that the two scans were built with different row
orders, and the command warns when it wins.

### From the stripe results to a map

- **Tiles, not bins.** The default bins of `actis.stripes` are 100 µm along the stripe and the
  whole stripe across it. In a 0° scan and a 90° scan they cover different areas, so the method
  cannot use them. Use `tile_<method>` (tile row along the stripe, tile column across) from every
  `<stripe>_<vertical>.npz`: about 10 µm square, `tile_size` pixels.
- **Raw values.** Do not subtract or divide by the stripe medians before this step. The method fits
  the stripe constants itself (raw and median-subtracted inputs give the same pair map). The
  residuals and `offsets.csv` are only meaningful from raw scans: median subtraction has already
  removed the tool's stripe offsets that they are meant to show.
- **Every measured tile.** A tile without a value stays NaN. Do not use `tile_<method>_used`, which
  is the bin averaging's own rejection. The method leaves out cells whose two scans disagree, by its
  own rule.
- **Placing each tile.** Place every tile at its position on the mask, from the header and the
  scan's layout (`docs/actis-data.md`):
  - Odd stripes are stored top to bottom. Even stripes are stored bottom to top, with their segments
    in reverse order, so reverse their tile rows.
  - Tile rows continue from page to page within a segment. Each segment starts its own tiling, so
    take each segment's start from the header, not from a row count.
  - Across, the first tile starts `tile_x0` pixels into the merged page. Stripes step 5,376 px
    (merged width 5,408 px minus the 32 shared columns), which is not a whole number of tiles.
  - Use the stripe shift along the stripe from the header, and from the 32 shared edge columns if
    they were kept.
  - The pixel size is per scan, from its header: `pixel_um` is (across, along), so
    `cell_um = [tile_size × pixel along, tile_size × pixel across]`.
- **A regular grid.** Use cells of the tile size in each direction. Each tile goes to the cell under
  its centre. Columns with no tile (about every third or fourth stripe, from the 5,376 px step) stay
  NaN. Never interpolate between tiles: averaging tiles of two stripes mixes their offsets, which the
  method assumes are constant per column.
- **A check on placement.** A stripe placed too high or low shows in the pair's `d` map as a column
  band with structure, where the rest of `d` is noise.

The workstation already builds maps from the stripe results. If those keep tile values with their
positions, build these files from them rather than starting over.

## Running it

~~~powershell
.\.venv\Scripts\python scripts\truth_map.py --pair maps\0deg-1.npz maps\90deg-1.npz --pair maps\0deg-2.npz maps\90deg-2.npz --pair maps\0deg-3.npz maps\90deg-3.npz --output D:\ACTIS\truth-map --method raw
~~~

- The first `--pair`'s 0° grid holds the mean map.
- Without `--method`, it runs every method that all six files hold. Run `raw` first. The output
  takes about 40 bytes per cell, per pair and method, before compression.
- `--reach-um` (default 500) is how far from "centres together" a 90° scan, or a later pair's 0°
  scan, may lie. If a warning says the best shift is on the edge, widen it.
- `--align-method` chooses the method used to place the scans (default: the first). Use the one
  with the clearest structure.
- On this development PC, 2,000 × 600 cells and one method took 95 s for three pairs. Most of that
  is placement, which tries four orientations. The shift search looks at a central window of at
  most 2 million cells, so it does not grow with the map. The fits on the whole map do.

## What it writes

In `--output`:

- `summary.json`: per pair, the turn, the offset, the search record of every orientation, the shifts
  of the four quarters of the map, and the warnings. Per method: the robust SD of `d` per pair, the
  cells left out, and the repeatability per cell and per `--bin-um` block.
- `offsets.csv`: every scan's offset per line against the mean map (a column of a 0° scan, a row of
  a turned 90° scan), with its stripe.
- `alignment.npz` and `alignment.png`: the correlation over every shift tried, and the score around
  the best shift.
- `<method>/pair<k>.npz` and `.png`: every stage on the pair's 0° grid. `A`,
  `A_median_subtracted` (for comparison), `B` (turned and placed), `D`, `a`, `b`, `A1 = A − a`,
  `B1 = B − b`, `d = A1 − B1`, `left_out` and `F`.
- `<method>/maps.npz` and `.png`: the pair maps on the first pair's grid, their mean, and the
  per-cell SD, also in blocks.
- `<method>/residuals.npz` and `.png`: every raw scan minus the mean map.

## What to check, and report back to the user

1. **Turn.** For each pair, which orientation won, and the correlation peak (`correlation_z`) and
   best score of each orientation. In simulation the right turn gave z of 6 to 7 and the wrong one 3
   to 4. If a mirrored orientation wins, find why the two scans' row orders differ.
2. **Offsets** of each 90° scan on its 0° scan, and of pairs 2 and 3 on pair 1. Do they agree with
   what the header says about the stage positions? Are the four quarter shifts (`local_shifts`)
   within one cell of each other? If not, the two scans' scales or angles differ. Check the pixel
   sizes and any rotation.
3. **Every warning** printed.
4. **Robust SD of `d`** per pair, compared with the noise expected from two scans: √2 × the
   per-tile noise of one scan, if you can estimate that (for example from two scans at the same
   angle). Much larger means misplacement or a model that does not fit.
5. **The pictures of one pair:** `d` should look like noise everywhere, with no bands or blobs,
   `F` should show no stripes in either direction, and `left_out` should be scattered, not
   clustered.
6. **Repeatability** per cell and per 100 µm block, per method.
7. **The residuals:** whether each scan minus the mean map is stripes only (the tool's offsets) or
   also holds structure along the stripes.

The workstation cannot push, so give the user these numbers and the pictures to pass on.

## Known limits

- Placement is in whole cells, so a scan can lie up to half a cell from its true position. This
  adds to `d` where the map has structure at the cell scale, and barely matters at 100 µm. The
  reported offset is the middle of the range of offsets that place the scan the same way.
- The map's overall level is not determined by any pair. Each map is given with median 0.
- An error along the stripe that has the same shape in every stripe of a scan (and the same in the
  0° and 90° scans) cannot be separated from the map. It passes into the map unseen.
- Nothing here has run on real data.

## Prompt to paste to the workstation agent

> Pull the branch `report-redesign`. Read `docs/truth-map-handoff.md` and follow it: build one
> input `.npz` per scan (three 0° and three 90° scans of the same area) from the stripe results and
> the header, at tile level and with raw values, as the handoff describes. Run
> `scripts/truth_map.py` on the three pairs with `--method raw`, then on the other methods if raw
> works. Do not change `src/actis/truthmap.py`. If something in it does not fit the real data, say
> what and why. Report the checks listed in "What to check" with the numbers, and say where the
> pictures are.
