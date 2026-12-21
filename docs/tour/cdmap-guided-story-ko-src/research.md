# Research notes: how ACTIS_analysis measures the values of a CD map

Compiled 2026-12-04 from this repository (branch `report-redesign`, commit 7cf4bc6 of 2026-11-27), its
documents, and a few published sources. Every line is one fact with how sure it is and where it comes from;
the page may state only what is here.

Confidence tags
- **verified**: read in the code or document of this repository, or computed from numbers read there (said how).
- **likely**: a published source seen through a search summary, or a document of this repository that is
  itself second-hand (the brief).
- **unverified**: memory, or a source that could not be opened. Never printed as fact.

## 0. Where sources disagree (read first)

1. Pixel size: README and the older tools default to 21 nm/px [verified] [readme] vs. the user (2026-11-25):
   21 nm "is a typical value" and each scan's value must come from its header.xml [verified] [data]. Use: the
   page says "약 21 nm(스캔마다 header.xml에서 읽는 값)" and computes sizes at 21 nm as an example only.
2. "Method": the user asked for "all methods"; the code's `--method all` runs seven (`raw contour model
   differential flux harmonic pooled`) [verified] [code-bench]. The contour lab's eleven contour workflows are
   not part of the CD-map pipeline [verified] [readme]. Use: the page tells the seven, and says so.
3. The CD map itself: README and actis-data.md say no step yet flips even stripes, finds the shift between
   stripes or places a bin on the mask [verified] [readme] [data]. Use: the page ends at bin values per stripe,
   and says plainly what is still to be built.
4. Real data: nothing in this repository was measured on real ACTIS pages except remarks the user passed on
   [verified] [data]; timings and the blur-step table come from synthetic stacks on the development PC
   [verified] [readme]. Use: every such number is named as a synthetic test of 2026-11.

## 1. What it is, and the one question the page answers

- ACTIS A150 is Lasertec's actinic (13.5 nm) EUV patterned-mask inspection system, announced in 2019 [likely] [lasertec]
- Actinic inspection runs in vacuum because air absorbs EUV [likely] [miyai]
- In the ACTIS data this repository handles, openings are bright on a darker background [verified] [data]
- The features measured are arrays of contact holes on a square or staggered lattice; the code finds lattice, pitch and hole shape from the image [verified] [data] [code-disc]
- A hole is only about four pixels across (brief) [likely] [data]
- The synthetic images of the repository use 80 nm openings (3.81 px at 21 nm/px) at a pitch of 6.77 px; the 80 nm comes from a published Lasertec example, not from the user's mask [verified] [data] [metro]
- `actis.stripes` measures every stripe of a scan in tiles of about 10 µm and averages them into bins of about 100 µm "for a map" [verified] [code-stripes]
- The user's goal (2026-11-24): the results "would later be loaded to create a CD map", with pattern position, flip and pixel size from the header [verified] [data]
- `--method all` runs all seven methods on the same accepted tiles in one pass over the scan [verified] [readme]
- The seven methods: raw, contour, model, differential, flux, harmonic, pooled (METHODS in tiff_benchmark.py) [verified] [code-bench]
- Units: raw in DN, flux in DN·px², the other five in px (UNITS) [verified] [code-bench]
- The question the page answers: from a scan folder to one value per bin per method, what happens, and what does each method actually measure.

## 2. The parts, in the order the data passes them

### 2.1 The scan: stripes, segments, boards, files
- A scan is a folder with header.xml and a RAW folder; RAW holds one folder per stripe [verified] [data] (User 2026-11-25)
- A stripe is one pass of the instrument along the mask; four boards record it side by side, each into its own TIFF [verified] [data]
- Boards 1 to 4 go left to right: "That never changes." [verified] [data]
- File names are `<stripe>_<vertical>_<board>.tiff` (stripe, vertical segment, board), e.g. 1_1_1.tiff to 1_1_4.tiff [verified] [data] [readme]
- find_segments finds the stacks by file name alone, at any depth; folder names are not read; a name stored twice stops the run [verified] [code-stripes]
- A set of files with the same stripe and vertical number is a segment; a segment with a board missing is listed as incomplete and not measured [verified] [code-stripes]
- A board TIFF page is 2,048 rows × 1,376 columns, 8-bit grayscale; up to 1,500 pages [likely] [data] (Brief)
- A board file is "about 2~4 GB" (User 2026-11-23) [verified] [data]
- 1,500 uncompressed pages are 4,227,072,000 bytes (1500 × 2048 × 1376) [verified] [data] (Derived)
- Pages follow one another along the scan direction and can be stacked "to create a one long strip of image" (User 2026-11-20) [verified] [data]
- Stripe 1 is scanned top to bottom and stored as scanned; stripe 2 bottom to top and stored flipped; and so on alternately (User 2026-11-25) [verified] [data]
- Stripe N+1 lies to the right of stripe N; neighbouring stripes share 32 columns [verified] [data]
- Neighbouring stripes do not begin at the same height and need a vertical shift; the header may hold it but "likely not completely accurate" [verified] [data]
- Vertical segments are numbered in scan order, so in an even stripe segment 1 is at the bottom of the mask [verified] [data]
- The pixel size is read per scan from header.xml through the workstation's actis.header (pixel_x, pixel_y in µm); --pixel-nm overrides [verified] [code-stripes]
- A pixel size outside 0.005–0.1 µm is refused as a misread header [verified] [code-stripes] (PIXEL_UM_RANGE)
- At 21 nm/px a board page is 28.896 µm wide and 43.008 µm tall; a 1,500-page segment is 64.512 mm long [verified] [data] (Derived)
- A scan is "hundreds or thousands of tiff files" (User 2026-11-23) [verified] [data]

### 2.2 Merging the four boards
- Page by page, the four boards of a segment are merged into one page of 5,408 columns (4 × 1,376 − 3 × 32) [verified] [readme] [code-stripes]
- Neighbouring boards image the same 32 columns; each gives up 16 of them, so a column comes from the board it lies deeper inside [verified] [code-stripes] (merge_boards, _given_up)
- The seams then fall at merged columns 1,360, 2,704 and 4,048 [verified] [data] [code-stripes] (seam_columns)
- For every page the 32 shared columns of each pair are correlated at zero offset (seam_agreement): near 1 where both boards show the same pattern, near 0 on an empty page or where boards do not overlap as assumed [verified] [code-stripes]
- The console prints per seam the 90th percentile of the segment's pages, so empty pages do not pull it down [verified] [code-stripes] (seam_correlation_p90)
- Assumed, not checked on real pages: exactly 32 columns at every seam; boards aligned in rows; boards respond alike in gain and dark level [verified] [data]
- Boards are uploaded to the GPU and merged there (cp.asarray, merge_boards with xp = CuPy) [verified] [code-stripes]
- A background thread reads one block ahead: about 64 MB of one board (READ_BLOCK_BYTES = 2^26), then the same pages of the next board [verified] [code-stripes]
- On a synthetic 4-board, 1,500-page segment (16.9 GB) read from a SATA disk, reading one page of each board in turn took 140–150 s against 103–109 s for 64 MB blocks (2026-11, synthetic) [verified] [readme]
- If boards differ in page count, only the pages all boards have are measured and a note is written [verified] [code-stripes]

### 2.3 The long image and its tiles
- The merged pages of a segment are stacked into one long image in stored order and orientation; no flip, no reversed order [verified] [readme] [code-stripes]
- Tiles are square; `--tile-um 10` becomes the nearest even number of pixels at the mean pixel size: 476 px at 21 nm (tile_pixels) [verified] [code-stripes] [readme]
- Across the stripe the tiles are centred: 5,408 columns hold 11 tiles of 476 px and leave 86 columns at each edge (5,408 − 11 × 476 = 172) [verified] [readme] (Derived)
- So the 32 columns a stripe shares with each neighbour are measured by no tile [verified] [readme]
- Along the stripe a tile may run from one page into the next; rows at the end of a segment that do not fill a tile are not used (rows_left) [verified] [code-stripes]
- Cutting across page boundaries assumes pages continue without a gap or repeat; unchecked on real pages [verified] [readme]
- On a synthetic stack that repeated one page with a half-pitch jump at every boundary, tiles within pages passed 100% and tiles across boundaries 19% [verified] [readme]
- So every segment records accepted/tested counts for tile rows within one page and across two (accepted_by_rows) [verified] [code-stripes]
- Tiles under 16 px are refused [verified] [code-stripes]
- A page of 2,048 rows holds 4.3 tile rows of 476 px (2048 / 476) [verified] (Derived)
- Screening runs on batches of at most 2^24 pixels (SCREEN_PIXELS); one merged page of four boards fits [verified] [code-stripes]

### 2.4 The reference and the screening
- Board pages are mixed: the hole array does not fill every page (brief: "mixed-pattern TIFF stacks") [likely] [data]
- Measuring needs a holes-only reference page at the scan's scale and orientation, passed as --reference (a TIFF page or PNG) [verified] [readme] [data]
- "My reference image is a single page within a tiff file." (User 2026-11-23) [verified] [data]
- discover() finds bright islands: a 0.65 px Gaussian smoothing, local background and contrast from the 10th and 98th percentiles of 64-px cells, interpolated; a pixel is in an island where it exceeds 47% of the local contrast [verified] [code-disc] (_islands)
- An island's centre is the weighted centroid of its core (pixels at least 50% of its peak excursion); islands touching the border, too small (<4 px) or too elongated (ratio ≥ 8) are dropped [verified] [code-disc]
- The pitch is the median nearest-neighbour distance of the centres; a lattice basis of two vectors is fitted; coherence < 0.45 rejects the region [verified] [code-disc]
- The lattice is named square, rectangular, staggered or oblique from the basis vectors [verified] [code-disc]
- The hole shape (circle, square, ellipse) is guessed from the islands' moments (axis ratio > 1.18, fourfold moment > 0.205) and then compared on harmonic profiles; unresolved means "ambiguous" [verified] [code-disc]
- With the shape ambiguous, the two aperture fits and the lattice harmonics give no sizes [verified] [readme]
- prepare_reference keeps a region only if a tile fits inside it and the tile spans at least five pitches; it cuts one exemplar tile from the region's middle [verified] [code-tiles]
- The exemplar must hold at least max(16, 74% of the expected sites) [verified] [code-tiles]
- A reference with several hole arrays gives several templates; a tile is compared with all and keeps the best [verified] [code-tiles] (score_tiles)
- Shift: a Hann-windowed FFT cross-correlation of tile and template, searched within ± radius (min(side/4, the longer basis vector)) [verified] [code-tiles] (_match)
- Whole-pitch shifts are equivalent on a periodic array; among near-equal peaks the nearest to zero shift is taken [verified] [code-tiles]
- The peak is refined to subpixel by a parabola through its neighbours, clipped to ±0.5 px [verified] [code-tiles]
- The template is shifted by bilinear interpolation onto the tile; in each of the four quadrants the Pearson correlation of overlapping pixels is computed after removing each quadrant's own mean [verified] [code-tiles] (_quadrant_scores)
- The tile's score is the lowest of the four quadrant correlations; it is accepted at ≥ 0.80 (--min-corr) [verified] [code-tiles] [readme]
- A blank or striped quadrant can therefore disqualify a tile whose overall correlation is high [verified] [readme]
- The selector tests every complete tile, independent of page position [verified] [readme]
- An accepted tile gets the reference's hole centres moved by its shift (ReferenceTile.geometry): the per-opening methods start from these seeds, not from a new detection [verified] [code-tiles] [code-sites]
- Before any scan is read, every method measures the reference tile itself, and the console prints what each found; a method that finds nothing there finds nothing in the scan [verified] [code-stripes] [readme]
- Screening cost about 11.7 µs per tile with the 672 tiles of one merged page in a batch (128-px tiles, synthetic, RTX 4060 Ti, 2026-11) [verified] [readme]

### 2.5 raw
- raw is the mean of all pixels of the tile, in DN (_raw_means) [verified] [code-bench]
- It is the default method of a stripe run [verified] [readme]
- In the 16.9 GB synthetic segment test the brightness itself took 0.5 s of GPU time against 13 s for screening (2026-11) [verified] [readme]
- Image intensity carries pattern geometry, materials and optical conditions together; a tile mean also follows gain, offset and illumination [verified] [metro]
- TDI illumination uniformity and source changes are confounded with detector position [verified] [metro]

### 2.6 flux
- flux sums, over a disc of radius pitch/2 round each seed, the pixel values minus a local background [verified] [code-est] [code-sites]
- The background is the median of the pixels in a ring from 0.48 to 0.64 pitch [verified] [code-est]
- Pixels near the disc's edge (within ±0.72 px of the radius) are weighted by the share of 4 × 4 sub-pixel points inside the disc [verified] [code-est]
- A value is kept when the flux is positive, its signal-to-noise ratio is at least 3.5 (noise from the ring's interquartile range) and the flux-weighted centre lies within a quarter pitch (half the radius) of the seed [verified] [code-sites] [code-est]
- The tile value is the mean flux of its valid openings, in DN·px²; `<method>_openings` counts them [verified] [readme]
- Turning flux into an area needs independent bright and dark levels (area = flux / (bright − dark)); a stripe run supplies none, so flux stays in DN·px² [verified] [code-est] [readme]
- Flux is relatively stable under a normalised linear blur when the integration area holds the redistributed signal; gain, phase contrast, leakage from neighbours and background errors remain [verified] [metro]
- The flux-area idea: sum the differences between an intensity profile and a constant, divide by the intensity range to get an area (Fiekowsky patents) [likely] [fiekowsky]

### 2.7 contour
- contour casts 40 rays from the seed (N_RAYS), each 0.64 pitch long, sampled at about four samples per pixel, by bilinear interpolation [verified] [code-est] [code-sites]
- The dark level is the 16th percentile of the samples beyond 65% of the ray length; the bright level the 96th percentile of the samples within max(0.7 px, 0.15 pitch) [verified] [code-sites]
- The contour is at half way between them (normalised level 0.5); along each ray the first downward crossing is taken, so a neighbour is not included [verified] [code-est]
- The hole must stand at least 3.5 times a noise floor above the dark level (noise floor 1.9 × (32nd − 16th percentile)) [verified] [code-sites]
- At least 94% of the rays must find a crossing; missing rays are interpolated from their neighbours [verified] [code-sites]
- The size comes from the area of the 40-point polygon: equal-area diameter for a circle, √area for a square, 4√(larger second moment) for an ellipse's major axis [verified] [code-sites]
- The tile value is the mean of the valid openings' sizes [verified] [code-sites] (tile_means)
- Blur, neighbouring contacts, uneven illumination and small openings displace the apparent boundary [verified] [metro]
- In the synthetic blur-step stack the contour's page median changed −0.3% and +0.2% at two blur steps of about 0.1 px [verified] [readme]

### 2.8 pooled
- pooled measures each seed in a window of (2·half+1)² px with half = max(2, floor((pitch − 1)/2)) [verified] [code-pooled] (pooled_matched_cds)
- bright = the second brightest pixel of the central 3 × 3 (suppresses a hot pixel); dark = the median of 16 points on the window border [verified] [code-pooled] (_measure)
- A pixel's weight (its share of the opening) rises linearly from 0 at dark + 28% of the contrast to 1 at dark + 72% [verified] [code-pooled]
- Sum of weights = area; first moments = centre; second moments = the axes of an ellipse [verified] [code-pooled]
- An opening is dropped when contrast < 3.5 noise, two core pixels are saturated, area < 2 px, or the weight on the window's border exceeds 3.5% of its area [verified] [code-pooled]
- Per tile: at least max(9, 70% of the expected sites) present and max(8, 65%) valid, and a pooled offset under a third of a pitch [verified] [code-pooled] (_rows)
- The tile's CD comes from the mean area: 2√(A/π) for a circle, √A for a square, the major axis from pooled second moments for an ellipse [verified] [code-pooled]
- At a 6.7 px pitch the window is 5 × 5 px; its border lies on the opening's own blurred edge, so every opening fails: no value at tiles of 128, 238 or 476 px (synthetic 80 nm squares, 2026-11) [verified] [readme]
- With openings farther apart, as at the 8 px pitch of the tests, pooled measures [verified] [readme]

### 2.9 model and differential (the aperture fits)
- Both compare each opening with a blurred template of a known shape, so they need the blur of the optics [verified] [readme]
- The template library: an opening of the region's shape and angle drawn on a 5× sub-pixel grid at 9 sizes (81 width–height pairs for an ellipse) from 0.48 to 1.72 times the page's typical contour size [verified] [code-sites] (Library)
- The library is blurred by a separable Gaussian (σx, σy) convolved with the native pixel box (pixel integration), by two matrix products [verified] [code-sites] (_filter_matrix, Library.blur)
- Each opening is fitted in a stamp of (2·half+1)² px, half = max(3, ceil(min(0.54 pitch, 0.7 × size + 3))) [verified] [code-sites]
- The eight nearest lattice sites' templates, at their contour sizes and contrast ratio (clipped to 0–4), are added as a fixed tail [verified] [code-sites] (fit_apertures)
- The fitted values are background, gain, dx, dy and width (and height for an ellipse) [verified] [code-sites]
- Each iteration solves a damped (3e-4 on the diagonal), scaled normal system; residuals larger than twice a robust noise (1.4826 × median |residual|) are down-weighted [verified] [code-sites]
- model takes 6 iterations; differential takes 1, a single linearised update from the contour seed [verified] [code-sites] [code-est]
- A fit is valid when RMSE ≤ 0.16 (normalised), |dx|, |dy| ≤ 1.98 px, the width is not within 0.02 of the library's ends, and the system is well conditioned (eigenvalue ratio ≤ 2·10⁴) [verified] [code-sites]
- Large displacement or CD change invalidates the differential linearisation [verified] [metro]
- Blur–CD trade-off: a wider, less blurred opening can resemble another under another blur and gain [verified] [metro]
- Radial contours, flux apertures and the two aperture fits run as CUDA kernels over all openings of a page, for pitches up to 27 px; larger pitches use the per-tile estimators [verified] [readme] [code-sites]

### 2.10 The page blur
- No blur is supplied: "No blur value can be given before running the pipeline in real data processing." (User 2026-11-23) [verified] [data]
- On each page the fits try six blur settings (0.45, 0.85, 1.25, 1.75 px round; 0.7 × 1.15 and 1.15 × 0.7) on up to ten openings from every accepted tile, with 3 iterations each [verified] [code-est] [code-sites] (BLUR_CANDIDATES, PageFits.prepare)
- Around the best, four more settings ±0.16 px in x and y, then the vertex of a parabola through them [verified] [code-sites] (_blur_vertex)
- The setting with the lowest median RMSE wins and every tile of the page is fitted with it [verified] [code-sites]
- If settings within a small RMSE tolerance (max(0.0025, 5%)) disagree on size by ≥ max(0.3 px, 7%), or the best blur lies at the search's edge (≥ 1.74 or ≤ 0.31 px), the page gives no aperture-fit values [verified] [code-est] (_blur_result)
- In a stripe run the blur is found per batch of tile rows, about one page's worth, and stored as blur_sigma_px and blur_usable [verified] [readme]
- Synthetic stack (2026-11): true blur 0.78 × 0.96 then 0.88 × 1.04 px, the search returned 0.85 × 1.01 on both sides; after the second step (true 1.00 × 1.14) it returned 1.09 × 1.25 [verified] [readme]
- In that stack the model's page median moved +0.3% and −2.8% at the two steps, differential +0.3% and −2.5%, while contour moved −0.3% and +0.2% [verified] [readme]
- Sharing one blur across the four boards of a merged page is "okay for now, we should check later" (User 2026-11-25) [verified] [data]
- The user does not trust blur-dependent sizes much (2026-11-23) [verified] [data]

### 2.11 harmonic
- harmonic treats the whole tile at once: on a periodic array the spectrum has values only at the lattice orders [verified] [code-harm]
- The orders are integer combinations of the dual basis, i in 0..5 and j in −5..5, kept where both frequency components are below 0.445 cycles/px [verified] [code-harm] (_frequencies)
- Each tile's orders are sampled by a separable DFT of the Hann-windowed, mean-removed tile; off-lattice probes at offsets of a few bins give a noise floor [verified] [code-tiles] [code-harm]
- The lattice phase is anchored with the tile's shift, so the orders become signed real amplitudes [verified] [code-tiles] [code-harm]
- Model of the signed amplitudes: gain × form factor (2J₁(z)/z for a circle or ellipse, sinc·sinc for a square) × Gaussian MTF exp(−2π²(σx²fx² + σy²fy²)) × pixel sinc [verified] [code-harm] (_fit_orders)
- The fit finds width (and height), σx, σy and gain together, with bounded least squares from three starting widths (0.23, 0.46, 0.74 pitch); the best cost wins [verified] [code-harm] [code-tiles]
- So harmonic finds its blur in each tile itself, from the envelope of the orders [verified] [code-harm]
- Tests: at least two independent fundamental orders above 5 noise; a common displacement within 0.35 pitch; at least 5 good orders (7 for an ellipse) reaching 1.8/pitch; condition ≤ 10⁴, size sensitivity ≥ 7, no size at a bound, RMS ≤ 0.095 [verified] [code-harm]
- A tile needs at least max(16, 74% of expected) seeds inside and at least five pitches across [verified] [code-tiles]
- The GPU fit runs one thread per start for all tiles of a page, holding the same accepted tiles and sizes as the CPU reference in the tests [verified] [readme] [code-tharm]
- Lattice harmonics: relative amplitudes and a fitted contrast scale reduce gain dependence; failure: too few resolved orders, aliases, non-uniform coverage, confounding with optical transfer [verified] [metro]
- Multiple-order optical CD measurements support evaluating sensitivity carried by different frequencies [likely] [nist-orders]

### 2.12 Bins and files
- Bins are 10 tiles along the stripe (`--bin-y-um 100`) by every tile across (11 tiles, 110 µm at 21 nm) by default [verified] [readme] [code-stripes]
- Bin sides are whole numbers of tiles; a bin never reaches into a neighbouring stripe; the last bin row of a segment holds the rows that are left [verified] [readme]
- A bin's value: the mean of its accepted tiles after leaving out each tile more than 1.5 sample standard deviations from the mean of the bin's tiles; mean and SD are taken once [verified] [code-stripes] (bin_tiles)
- A bin with one tile keeps it; `--reject-sigma` sets another threshold, `--no-reject` keeps all [verified] [readme]
- No tile of n can lie more than (n − 1)/√n SD from their mean: 1.5 for four tiles; 10.4 for 110 tiles [verified] [readme]
- Each method is filtered on its own values (tile_<method>_used per method) [verified] [readme] [code-stripes]
- Every segment gets `<stripe>_<segment>.npz`: bin_<method>, bin_<method>_tiles, tile_<method>, tile_<method>_used, tile_reference, bin_rows, bin_columns, page_index, seam_correlation and the geometry numbers [verified] [readme]
- stripes.json (format actis-stripes-2) lists settings, pixel size and source, the reference shapes and pitch, what every method measured on the reference tile, and one entry per segment [verified] [readme]
- Tile values are kept so bins of another size or threshold can be computed without reading the scan again (bin_tiles) [verified] [readme]
- `--edge-strips` keeps the first and last 32 columns of every merged page (188 MB per 1,500-page segment, 1.1% of what was read) for a later shift estimate [verified] [readme]
- A method that raises an error loses only its own values in that batch of tile rows; the batch is measured again one method at a time [verified] [code-stripes] (_measure_kept)
- A failed segment is recorded with its reason and the run goes on, unless the GPU no longer works [verified] [code-stripes]
- Running the same command again continues a stopped run: complete segments stay [verified] [readme]

### 2.13 Many scans unattended
- measure_scans.py measures several scans at once, each on its own GPU, from an INI file [verified] [readme] [code-scans]
- It first runs a 30-page trial in a segment in the middle of every scan, all at once, and reports pixel size, tiles accepted, seams, methods with values and the pace [verified] [readme]
- Then one supervisor per scan runs in the background, one process per segment, so every segment starts with a fresh GPU [verified] [readme] [code-scans]
- Every segment ends complete, failed, crashed or stalled (no progress for 30 minutes); segments that did not complete are tried once more [verified] [readme]
- After three failures in a row it waits ten minutes before each next segment; after five processes in a row ended without recording, it stops [verified] [readme]
- The workstation has four GPUs; the user plans one GPU per dataset over a weekend (User 2026-11-27, via memory notes) [likely] [data]

### 2.14 Speed (synthetic, 2026-11)
- All seven methods on 10 µm tiles took 0.33 s per merged page on an RTX 4060 Ti: synthetic pages of 2,048 × 5,408 px of 80 nm squares at a pitch of 6.7 px, about 4,900 openings per tile [verified] [readme]
- Per page: contour seeds and the two aperture fits 0.18 s, pooled 0.06 s, harmonic 0.03 s, flux 0.02 s, screening 0.015 s [verified] [readme]
- That is about 8 minutes of GPU time for a 1,500-page segment, less than reading the segment from a hard disk takes [verified] [readme]
- A 476-px tile at a 6.77-px pitch holds about (476/6.77)² ≈ 4,900 openings [verified] (Derived)

## 3. What each part looks like, for the model

The subject is data, not a machine, so its parts are what the data is made of; the model gives each a body.

- A photomask: 152 × 152 mm quartz-based plate, 6.35 mm thick [likely] [own knowledge, standard 6025 mask]; drawn as a 12 × 12 unit plate with a patterned area. The stripes are drawn hundreds of times wider than they are (a stripe is about 113 µm across).
- A board stack: a multi-page TIFF; drawn as a stack of thin sheets (12 drawn for up to 1,500 pages), each sheet a 1,376 × 2,048 px page with the pattern on top.
- A merged page: 5,408 × 2,048 px; drawn at 1 unit = 500 px (10.8 × 4.1 units).
- A tile: 476 × 476 px; drawn 0.952 units at the strip plate's scale.
- The pattern on a page: hole arrays, lines, pads and blank areas (mixed pages) [likely] [data]; drawn as an invented layout (the real layout is not recorded).
- A hole: about 4 px across at a pitch of about 7 px; drawn with about 10 holes per tile side on the plates (not 70), and as a pixel heightfield (bars, height = DN) at the method stations.
- The reference page: a holes-only page; drawn as a tile on an easel beside the screening plate.
- Spectrum: lattice orders as signed spikes on a frequency plane, the envelope as a surface.

## 4. History and status (dated)

- 2026-11-18: first commit, reference-PNG CD benchmark [verified] [git]
- 2026-11-19: seven methods benchmarked on mixed-pattern TIFF stacks with CUDA [verified] [git]
- 2026-11-23: TIFF pages measured whole, one blur per page, GPU harmonic fit [verified] [git]
- 2026-11-25: every stripe measured on merged board pages [verified] [git]
- 2026-11-27: 10 µm tiles and 100 µm bins; all methods on every stripe; several scans unattended [verified] [git]
- 2026-11-23: the first TIFF benchmark on one real stack took "more than 3 days"; after a rework about 1,300 s at 1.17 pages/s; no timing of the rebuilt version has come back [verified] [data]

## 5. Open questions (what could not be confirmed)

- The real hole size, pitch, shape and lattice on the user's masks are not recorded here.
- Whether neighbouring boards overlap by exactly 32 columns and respond alike: unchecked on real pages.
- Whether pages continue without gap or repeat: unchecked on real pages.
- header.xml's structure, stripe positions and shift: unknown on the development side.
- Whether one reference page screens the flipped (even) stripes as well as the odd ones.
- Which of the seven methods follows real mask CD best: needs matched CD-SEM or AFM (metrology.md).

## Bibliography

- [code-stripes] src/actis/stripes.py, this repository, 2026-11-27
- [code-bench] src/actis/tiff_benchmark.py, this repository
- [code-tiles] src/actis/tiff_tiles.py, this repository
- [code-sites] src/actis/tiff_sites.py and tiff_sites.cu, this repository
- [code-est] src/actis/estimators.py, this repository
- [code-harm] src/actis/harmonics.py, this repository
- [code-tharm] src/actis/tiff_harmonics.py, this repository
- [code-pooled] src/actis/pooled.py, this repository
- [code-disc] src/actis/discovery.py, this repository
- [code-scans] src/actis/scans.py, this repository
- [readme] README.md, this repository, sections "Time all seven methods", "Measure every stripe of a scan", "Measure several scans unattended"
- [data] docs/actis-data.md, "ACTIS scan data: what is known and what to verify", 2026-11-25
- [metro] docs/metrology.md, "Metrology basis and qualification limits"
- [git] git log of this repository
- [lasertec] Lasertec, "ACTIS A150 Actinic EUV Patterned Mask Inspection System", product page. https://www.lasertec.co.jp/en/products/semiconductor/actis_a150.html
- [miyai] Miyai et al., "Actinic patterned mask defect inspection for EUV lithography", Proc. SPIE 11148, 2019. https://doi.org/10.1117/12.2538001
- [fiekowsky] Fiekowsky, US Patent 6,760,473, flux of an intensity profile divided by the intensity range gives an area, 2004. https://patentimages.storage.googleapis.com/fa/6b/20/26e3033258a066/US6760473.pdf
- [guizar] Guizar-Sicairos, Thurman, Fienup, "Efficient subpixel image registration algorithms", Optics Letters 33(2), 156–158, 2008. https://doi.org/10.1364/OL.33.000156
- [nist-orders] NIST, multiple-order imaging for optical critical dimension metrology (cited in docs/metrology.md). https://tsapps.nist.gov/publication/get_pdf.cfm?pub_id=912169
