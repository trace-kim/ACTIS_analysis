# Registration map on the workstation: handoff

For the agent on the workstation, which has the real scans, the header reader and the GPUs. The
development side wrote and tested this on synthetic scans only. Two things remain to do here:

1. Write a placement file: where the stage put every page, read from the header.
2. Measure a scan again with this version, map it, and report the checks below.

## What the user wants

The user wants a map of how far every hole lies from where the design puts it: a registration
error map, per hole. For the real application, the errors will later be averaged along x, along every
row of holes of a stripe, to give the y error of each row.

There are no design coordinates, so the design comes from the images:

- The holes form a regular grid. Hole (i, j) belongs at `G(i, j) = O + i a + j b`.
- The grid type and the directions of the steps `a` and `b` come from the reference tile.
- The step lengths are the measured pitch, rounded to whole nm (the user's choice), or given.
- `O` is set by one point: the median tile, or the tile nearest a point the user names.

A hole found at `P` has the error `E = P − G(i, j)`, with `G` the grid point nearest `P`. A row of
holes written 2 nm off reads about 2 nm. Only what every hole shares cannot be seen: a translation,
scale, rotation or orthogonality of the whole array. Those six terms are fitted and reported, and
the map is given with and without them.

Within one scan, a stage error during a row and a row written off on the mask look the same. The
user will test the stage separately. This map gives the numbers for that test.

## What is in the repository

- `src/actis/registration.py`: the map. Its docstring describes the method and every output file.
- `scripts/registration_map.py` (also `actis-registration` once the package is installed): the
  command.
- `src/actis/stripes.py`: now also writes where contour, flux and model found every opening, one
  `.npy` per method and segment. Harmonic gives one lattice position per tile. Format
  `actis-stripes-3`.
- `tests/test_registration.py`: a synthetic scan with one row of holes written 2.1 nm low, mapped
  with and without a placement file.
- README, section "Map where every hole lies": options, output files and the synthetic accuracy.

## Step 1: measure a scan again

Older runs (`actis-stripes-2`) have no positions. Measure one scan with the methods that give
positions:

~~~powershell
.\.venv\Scripts\python scripts\measure_stripes.py D:\ACTIS\scan --reference holes.tiff --output D:\ACTIS\scan-positions --method contour flux model harmonic
~~~

`--method all` works too, and `scripts\measure_scans.py` runs it unattended as before.

The hole files are large. Each is 16-bit integers, (tile row, tile column, seed, 2). A 1,500-page
segment of 10 µm tiles at a 142 nm pitch has about 71,000 tiles of about 5,200 seeds, so each file
is about 1.5 GB, and about 4.5 GB for the three methods. `measure_scans.py` scales its disk check
from the trial's files, which now include them. Before a full scan, run a trial with `--max-pages
50` and look at the sizes.

Positions come only from the GPU kernels. A pattern the kernels do not take (a pitch above 27 px,
or an opening shape they do not model) still gets hole files, but with no opening found, and the map
says so.

## Step 2: a map of every segment on its own

~~~powershell
.\.venv\Scripts\python scripts\registration_map.py D:\ACTIS\scan-positions --output D:\ACTIS\registration-own
~~~

Without a placement, every segment is mapped in its own pixels. This needs nothing from the header
beyond the pixel size, which the stripe run already read. Look at this map first. It shows what the
images say before any stage position is added.

## Step 3: the placement file

One CSV line per page of every segment:

| Column | Content |
|---|---|
| `stripe`, `vertical` | The segment, as in the board file names `<stripe>_<vertical>_<board>.tiff`. |
| `page` | The zero-based page of the segment's TIFFs. |
| `x_um`, `y_um` | Where on the mask the centre of pixel (row 0, column 0) of board 1 of that page lies, in µm. |
| `column_sign` | +1 if a later column lies at a larger x on the mask, −1 if at a smaller one. |
| `row_sign` | +1 if a later row lies at a larger y on the mask, −1 if at a smaller one. |

Board 1's column 0 is also column 0 of the merged page, because the merge keeps the first columns
of board 1.

The map computes the place of a hole found at merged column `X` and row `Y` of its page as

    x = x_um + column_sign × X × pixel_x
    y = y_um + row_sign    × Y × pixel_y

so the four columns must make these true. How to get them from the header:

- **Which point the header gives.** If the header gives the position of the page centre, or of
  another point, convert: with `W` merged columns (5,408) and `R` rows per page (2,048),
  `x_um = x_centre − column_sign × (W − 1) / 2 × pixel_x` and
  `y_um = y_centre − row_sign × (R − 1) / 2 × pixel_y`.
- **Mask or stage.** The map needs where the pixel lies on the mask. If the header gives the
  stage's own position, the mask point under the camera may move opposite to it (`−x`, `−y`, plus a
  constant). The check below shows which.
- **Signs from the layout.** By `docs/actis-data.md`: odd stripes are stored top to bottom, so with
  y growing toward the top of the mask, `row_sign` is −1. Even stripes are stored flipped, row 0 of a
  page being its lowest row, so `row_sign` is +1. Pages are flipped only vertically, so
  `column_sign` is the same for all stripes. Confirm all of this with the header.
- **Only the stage's positions.** Write what the header says for each page, not positions computed
  from page counts. The map compares them with the rows and pixel size (below); a computed position
  would make that check pass by construction.

A wrong sign does not show in the errors of a regular array, because a mirrored grid is still a
grid. What it does show: a feature that does not repeat (the edge of the pattern, a defect) lands
in the wrong place, and the row errors of that stripe appear mirrored. Check the signs with the flip
test in `docs/actis-data.md` (step 7 of "What to check first on the real data").

## Step 4: one map of the whole scan

~~~powershell
.\.venv\Scripts\python scripts\registration_map.py D:\ACTIS\scan-positions --output D:\ACTIS\registration-scan --placement D:\ACTIS\scan-pages.csv
~~~

`--method model` maps one method only. `--pitch-nm 142` gives the design pitch. `--origin-um X Y`
makes the tile nearest that point the zero.

## What to check, and report back to the user

1. **The design grid.** The console prints the rounded steps and the steps measured on the
   reference. Report both. If they differ by more than 0.25 nm, it warns: the pixel size is off, or
   the pitch is not a whole number of nm. Example: a measured 141.6 nm against a design of 142 nm
   is 0.28% short, which is what a pixel of 21.06 nm read as 21.00 nm gives.
2. **Placement checks** (console and `registration.json`, `placement_checks`), per segment:
   - `page_step_um` against `rows_x_pixel_um`: the step from one page to the next, as the stage
     gives it and as rows × pixel size gives it. Their difference is `along_ppm`. A value near
     −2,000,000 ppm means `y_um` runs against `row_sign`: the header gives the stage, not the mask,
     or the sign is wrong. A small nonzero value means pages overlap or leave gaps, which the tiling
     assumes they do not, or the pixel size along the stripe is off.
   - `along_max_nm` and `across_max_nm`: the largest departure of a page step from the usual step,
     along and across the stripe. These are what the stage did from page to page, as recorded.
3. **The six terms**, per segment (step 2) and for the scan (step 4): translation, x and y scale
   (ppm), rotation and orthogonality (µrad). Do segments of one stripe agree? Do odd and even
   stripes differ?
4. **`map.png` without the six terms.** With the placement: do stripes, or pages, stand out as
   bands? A band per stripe is a stage offset between stripes. A band at every page boundary is the
   stage between pages. Report the size of such jumps.
5. **`rows.png` and `rows.npz`.** The y error of every row of holes. Report the SD of
   `residual_y_nm` over the rows of a stripe, and whether rows of model, flux and contour agree
   (correlation of their `residual_y_nm`, row by row). Rows missing at regular intervals are
   expected: see the limits.
6. **`pixel.png`.** Should be flat. On synthetic images contour ran from −0.3 to +0.3 nm against
   where a hole falls in its pixel, while model and flux varied by 0.07 nm in all. Report the range
   of each method (`within_pixel_range_nm`).
7. **`parts`, `tiles_put_back`, `outlier_holes`** in `registration.json`. `parts` above 1 means
   areas of the map with no chain of neighbouring tiles between them. They are aligned only within
   one step of each other.
8. **Every warning**, and the time per map.

The workstation cannot push, so give the user these numbers and the pictures to pass on.

## Known limits

- **Tile edges.** Openings within about half a pitch of a tile's edge are not measured. On the synthetic
  scan (pitch 6.76 px), the rows of holes within 3.5 px of a border between tile rows were
  missed by both tiles: one or two rows at every border. At 10 µm tiles that is one or two rows in
  70, which have no value in `rows.npz`. The same holds for columns of holes at the borders between
  tile columns.
- **Half a step.** A jump of more than half a step between neighbouring tiles, such as a stage error
  of 100 nm between two stripes at a 142 nm pitch, reads as 100 − 142 = −42 nm. A periodic pattern
  cannot tell them apart. The coarse position has to come from the stage, or from something that
  does not repeat.
- **One design.** With several reference tiles, the design comes from the first.
- **What is measured.** A method finds the centre of the opening as imaged. Anything that moves the
  image of an opening, such as an uneven blur, moves the found centre with it.
- Nothing here has run on real data.

## Prompt to paste to the workstation agent

> Pull the branch `report-redesign`. Read `docs/registration-handoff.md` and follow it. Measure one
> scan again with `--method contour flux model harmonic` after a 50-page trial to check the file
> sizes. Map it without a placement file. Then write the placement file from the header, one line
> per page, as the handoff describes, and map the scan with it. Do not change
> `src/actis/registration.py` or `src/actis/stripes.py`. If something does not fit the real data,
> say what and why. Report the checks listed in "What to check" with the numbers, and say where the
> pictures are.
