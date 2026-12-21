# ACTIS 스캔에서 CD map 값까지: brief

The plan of the page, written before any scene code and kept up to date.

## 1. The answer and the reader

- The page answers: **ACTIS 스캔의 board TIFF를 페이지마다 이어 붙여 10 µm 타일로 자르고, 기준 페이지의 홀
  배열과 닮은 타일만 일곱 가지 방법으로 재어 100 µm bin마다 평균한다. 방법들은 같은 타일에서 밝기(raw, flux),
  밝기의 경계(contour, pooled), 블러를 넣은 모델(model, differential, harmonic)을 잰다.**
- The reader: a mask metrology engineer who knows ACTIS, contact holes and CD, but not this code. They will
  run `actis.stripes --method all` on real scans and must know what each column of the output means, and
  what each method can and cannot tell them.
- Levels: 핵심 only, with deep dives (one depth). The user asked for a page in the style of the AffineRANSAC
  workflow tour, which has one depth.
- Based on: this repository's code and documents (README, docs/actis-data.md, docs/metrology.md, src/actis),
  four published sources for the instrument and the techniques; see research.md. No real ACTIS page is on
  the development PC: every number about speed or a method's behaviour is a named synthetic test of 2026-11.
- One question runs through the tour: what happens to **tile T** (one 10 µm tile of stripe 1) and to
  **opening A** (the hole in its middle), from the scan to one value per bin? Tiles **R** (lines and pads)
  and **S** (one blank quadrant) are the rejected examples; tile **X** is the outlier in its bin.
- Terms (references/korean.md, 용어):
  - 영어로: CD, CD map, stripe, segment, board, bin, TIFF, DN, pitch, seam, FFT, GPU, RMSE, MTF, SNR,
    header.xml, npz, form factor, raw, contour, model, differential, flux, harmonic, pooled
  - 한국어로: 페이지, 타일, 홀, 격자, 윤곽선, 블러, 잡음, 배경, 상관계수, 사분면, 표준편차, 점유율, 템플릿,
    스펙트럼, 차수, 주파수, 기준 페이지, 기준 타일, 가우시안
  - 쓰지 않는 말: 스트라이프 (stripe), 세그먼트 (segment), 레퍼런스 (기준 페이지), 컨투어 (윤곽선)
- English particles by sound: CD는, stripe는, segment는, board는, bin은, DN은, pitch는, seam은,
  header.xml은, raw는, contour는, model은, differential은, flux는, harmonic은, pooled는, GPU는, RMSE는.

## 2. The picture

- What the 3D model is: **stations on a floor**, two rows. The front row carries the data from the mask to
  the tiles, left to right: the **scan** station (a mask on its holder with eight stripes drawn on it, a
  field of view with four board lanes moving along stripe 1, and the RAW tray beside it where four board
  stacks grow), the **merge** station (the four stacks put side by side and joined into one wide page),
  the **tiles** station (merged pages laid end to end on a long tray, a grid of tiles over them), and the
  **screen** station (the reference page on an easel, and a stand where tile T is lifted and compared with
  the template). The back row is the **method bench**: six pedestals (raw, flux, contour, pooled, fit,
  harmonic), each carrying the same patch of tile T as a field of pixel bars whose heights are DN, with the
  method's own apparatus on it. A rail carries tile T from the screen stand to the bench and the values on
  to the **bins** station at the right end: a plate of tile values as columns, bin frames over them,
  output cards beside it.
- Archetype: stations on a floor (pellicle), with lanes and cells for the data (transformer).
- Scales, per station: mask 1 unit = 25 mm (stripes drawn about 120 times wider than they are, eight of
  them); board and merged pages 1 unit = 1,000 px (overlap bands drawn four times wider); method patches
  1 unit = 7.5 px, so one pitch (6.77 px) is 0.9 units and a pixel 0.133 units; spectrum plane 1 unit =
  0.1 cycles/px.
- Enlarged or invented: the hole arrays on the plates (twelve holes across a tile instead of seventy); the
  pattern layout of the pages (invented: hole arrays, lines, pads, blank areas); the pixel values of tile T
  (computed from blurred discs of 3.8 px at 6.77 px pitch, the repository's synthetic setting, not a
  measurement); every value shown on the bench is illustrative and the card says so.
- Colours by meaning (one meaning each, across model, close-ups and labels):
  - white to grey: pixel brightness (DN)
  - sky #6CC8FF: the reference (template, its lattice, seeds)
  - mint #7FE0B0: accepted (tile passed, opening valid)
  - red #FF6B6B: rejected (tile failed, value left out)
  - gold #FFC56B: the followed example (tile T, opening A)
  - violet #A99BFF: what a method measures (edge, area, sum, value)
  - orange #FFA24C: blur (Gaussian, MTF envelope)
  - teal #4FD1C5: the instrument's geometry (scan direction, board lanes, seams)
  - slate #8C9BB4: background and dark level

### Parts: scan station (scan)

| part | real size → drawn | finish | held by / fed by / joined to | what it does in a beat |
|------|-------------------|--------|------------------------------|------------------------|
| mask | 152 × 152 × 6.35 mm → 6 × 6 × 0.25 units | quartz body, absorber face (canvas texture) | on the holder's frame | carries the pattern being scanned |
| pattern area | about 130 mm → 5.2 units; mixed hole arrays, lines, pads, blank | dark absorber with bright openings (texture) | on the mask face | what the pages will show |
| stripe lanes | about 113 µm wide → 0.62 units (eight drawn) | teal outlines | on the mask face | the band one pass records |
| scan arrows | one per stripe | teal arrows, alternating down and up | just above each lane | stripe 1 top to bottom, 2 bottom to top |
| field of view | 5,408 px × one page → 0.62 × 0.3 units | glowing frame with four lanes | travels along stripe 1 | four boards record side by side |
| holder | a frame under the mask rim | ceramic | on four posts on a base plate | holds the mask flat |
| base plate | 7.4 × 7.4 units | granite | on the floor, with a shadow | stands the station on the floor |
| RAW tray | 5 × 3 units | graphite with a steel rim | beside the mask, fed by the field of view | holds the four board stacks |
| board stacks | 1,376 × 2,048 px pages, up to 1,500 → 1.38 × 2.05 units, 14 sheets drawn | dark sheets with page texture, teal number | on the tray | pages pile up per board |
| file name tiles | `1_1_1.tiff` … `1_1_4.tiff` | text tiles, teal frame | leaning on each stack | stripe, segment, board in the name |
| header.xml card | one file per scan | text tile, sky frame | on the tray's corner | pixel size of the scan |

### Parts: merge station (merge)

| part | real size → drawn | finish | held by / fed by / joined to | what it does in a beat |
|------|-------------------|--------|------------------------------|------------------------|
| disk | one drive | aluminium box with a dark face and LED | at the left end of the station | where the TIFFs are read from |
| read buffer | blocks of about 64 MB of one board | small dark blocks, teal edge | travel along the cable from the disk | reading one board a block at a time |
| cable | | cable | from the disk to the GPU card | carries the blocks |
| GPU card | a graphics board | graphite body, copper fins, two fans | on a stand behind the tray | merges the pages |
| four board pages | 1,376 × 2,048 px → 1.38 × 2.05 units | dark sheets with page texture | slide out of the four stacks onto the tray | the same page of each board |
| overlap bands | 32 px → 0.032 units, drawn 0.13 (four times wider) | teal translucent band | where two neighbours meet | the shared columns |
| given-up halves | 16 px of each board at each seam | the dimmed half of each band | inside the band | each board keeps the half nearer its middle |
| merged page | 5,408 × 2,048 px → 5.41 × 2.05 units | dark sheet with the same texture, steel edge | on the merge tray | one page of the whole stripe |
| seam lines | at columns 1,360, 2,704, 4,048 | teal lines | on the merged page | where the boards meet |
| merge tray | 6.2 × 2.8 units | graphite with steel rails | on two legs on the floor | holds the pages while they join |

### Parts: tiles station (tiles)

| part | real size → drawn | finish | held by / fed by / joined to | what it does in a beat |
|------|-------------------|--------|------------------------------|------------------------|
| long image | four merged pages end to end: 5,408 × 8,192 px → 5.41 × 8.19 units | dark plate with page texture | on the long tray, fed from the merge tray | one segment as one image |
| page boundaries | every 2,048 px | dashed lines across the plate | between pages | tiles run across them |
| tile grid | 476 px → 0.476 units, 11 across, 17 rows | thin steel lines | over the plate | 10 µm tiles |
| side margins | 86 px each side | hatched dark strips | both long edges | not measured (they include the 32 shared columns) |
| tile T | 476 px | gold frame | in the grid, stripe 1, row 5 | the followed tile |
| leftover rows | rows that do not fill a tile at the end | dimmed band | at the far end | not used |
| long tray | 6.2 × 9 units | graphite with steel rails, four legs | on the floor | carries the long image |

### Parts: screen station (screen)

| part | real size → drawn | finish | held by / fed by / joined to | what it does in a beat |
|------|-------------------|--------|------------------------------|------------------------|
| reference page | 1,376 × 2,048 px, holes only → 1.38 × 2.05 units | dark sheet with a hole array, sky frame | on a steel easel | the holes-only page given with `--reference` |
| easel | | steel legs, graphite ledge | on the floor | holds the reference upright |
| template | 476 px from the page's middle → 0.476 units, shown 1.6 units on the stand | sky frame, glass | cut from the reference, slides onto the stand | what every tile is compared with |
| comparison stand | | ceramic top on a steel column, granite foot | beside the tiles tray | where tile T is lifted and compared |
| tile T, lifted | 476 px → shown 1.6 units | gold frame, page texture | rises from its grid place to the stand | the tile being judged |
| quadrant panels | four quarters of the tile | tinted glass: mint passes, red fails | over tile T on the stand | correlation per quadrant |
| shift arrow | the FFT shift | sky arrow | from the template's place to the tile's | how far the pattern is moved |
| seeds | the reference's hole centres moved by the shift | sky dots | on tile T | where the methods start |
| verdict light | | LED, mint or red | on the stand's front | accepted at ≥ 0.80 |
| tiles R and S | 476 px | red frames on the long image | in the grid | rejected examples |

### Parts: raw pedestal (raw)

| part | real size → drawn | finish | held by / fed by / joined to | what it does in a beat |
|------|-------------------|--------|------------------------------|------------------------|
| pedestal | 5 × 5 units, 0.9 high | granite body, steel top plate | on the floor, fed by the rail | carries the method's patch |
| tile patch | 34 × 34 px of tile T → 4.5 units, one bar per pixel | bars, grey to white by DN | on the top plate | the pixels the method reads |
| whole-tile panel | 476 px tile → 1.8 units | page texture, gold frame | standing behind the patch on a post | raw takes all of it |
| mean lid | one plane at the mean DN | violet glass with edges | over the patch | the tile's one number |
| lamp | the illumination, drawn 0.6 units across | steel housing with a glowing face | on an arm over the patch | gain and illumination change raw too |
| name plate | 1.6 × 0.8 units | text tile | on the pedestal front | the method's name |
| rail stop | 0.6 × 0.3 units | steel bracket | where the rail meets the pedestal | tile T arrives here |

### Parts: flux pedestal (flux)

| part | real size → drawn | finish | held by / fed by / joined to | what it does in a beat |
|------|-------------------|--------|------------------------------|------------------------|
| pedestal and patch | as raw | granite, steel; bars by DN | on the floor | the same pixels of tile T |
| integration disc | radius pitch/2 → 0.45 units | violet ring line on the patch | centred on seed A | where the brightness is summed |
| edge weights | pixels within ±0.72 px of the rim | bars half violet | on the rim | partial pixels count in part |
| background ring | 0.48–0.64 pitch | slate ring band | around the disc | its median is the background |
| background plane | at the ring's median DN | slate glass | across the disc | subtracted from every pixel |
| flux caps | each bar's part above the background | violet caps | inside the disc | the summed amount |
| validity light | | LED mint or red | on the pedestal's front | SNR ≥ 3.5, centre within a quarter pitch |
| name plate | 1.6 × 0.8 units | text tile | on the pedestal front | the method's name |

### Parts: contour pedestal (contour)

| part | real size → drawn | finish | held by / fed by / joined to | what it does in a beat |
|------|-------------------|--------|------------------------------|------------------------|
| pedestal and patch | as raw | granite, steel; bars by DN | on the floor | the same pixels of tile T |
| dark level plane | 16th percentile of the outer samples | slate glass | over the patch | the background of the opening |
| bright level plane | 96th percentile of the inner samples | white glass | over the patch | the opening's peak |
| half-way plane | normalised level 0.5 | violet glass with edges | between the two | where the edge is taken |
| rays | 40, each 0.64 pitch long | thin steel lines | from seed A outward | sampled every quarter pixel |
| crossing dots | one per ray | violet dots | on the rays | first downward crossing |
| polygon and circle | 40-point polygon, equal-area circle | violet line, dashed violet circle | on the half-way plane | the opening's size |
| name plate | 1.6 × 0.8 units | text tile | on the pedestal front | the method's name |

### Parts: pooled pedestal (pooled)

| part | real size → drawn | finish | held by / fed by / joined to | what it does in a beat |
|------|-------------------|--------|------------------------------|------------------------|
| pedestal and patch | as raw | granite, steel; bars by DN | on the floor | the same pixels of tile T |
| window frame | (2·2 + 1)² = 5 × 5 px at 6.77 px pitch | steel frame | around opening A | the only pixels it uses |
| core outline | the central 3 × 3 px | white line | in the window's middle | its second-brightest pixel is the bright level |
| border samples | 16 points on the window border | slate dots | on the frame | their median is the dark level |
| weight caps | 0 below dark + 28%, 1 above dark + 72% | violet, as tall as the weight | on each window pixel | the pixel's share of the opening |
| neighbour edge | the blurred edge of A reaching the border | red bars | at the window border | why it fails at this pitch |
| name plate | 1.6 × 0.8 units | text tile | on the pedestal front | the method's name |

### Parts: fit pedestal (fit)

| part | real size → drawn | finish | held by / fed by / joined to | what it does in a beat |
|------|-------------------|--------|------------------------------|------------------------|
| pedestal and patch | as raw | granite, steel; bars by DN | on the floor | the same pixels of tile T |
| stamp frame | 9 × 9 px for A | steel frame | around opening A | the pixels compared |
| template surface | a blurred opening on a 5× sub-pixel grid | violet wireframe with orange rim | lowered from a gantry onto A | the model of one opening |
| gantry | | steel posts and beam | over the pedestal | holds the template |
| neighbour templates | the eight nearest sites | dim violet wireframes | around A | the fixed tail of the neighbours |
| residual bars | data minus template | small red and mint bars | above the stamp | what the template does not explain |
| library rack | nine sizes, 0.48–1.72 × the contour size | violet rings on steel pegs | behind the patch | the sizes it may choose from |
| blur rack | six blur settings | orange wire bells on a shelf | beside the library | the page blur search |
| step counter | 6 for model, 1 for differential | text tile | on the gantry | iterations |
| name plate | 1.6 × 0.8 units | text tile | on the pedestal front | the methods' names |

### Parts: harmonic pedestal (harmonic)

| part | real size → drawn | finish | held by / fed by / joined to | what it does in a beat |
|------|-------------------|--------|------------------------------|------------------------|
| pedestal | 5 × 7 units | granite, steel top | on the floor | carries tile and spectrum |
| whole tile | 476 px → 1.6 units | page texture, gold frame | standing at the back on a post | the whole tile is used at once |
| spectrum plane | ±0.445 cycles/px → ±2.2 units | dark glass with a grid | on the pedestal | the frequencies |
| order spikes | lattice orders i 0–5, j −5…5 | violet bars up (positive) or down (negative) | on the spectrum plane | signed amplitudes |
| envelope | gain × form factor × MTF × pixel | violet mesh with orange shading | over the spikes | the fitted model |
| noise probes | off-lattice points | slate short bars | beside the orders | the noise floor |
| limit ring | 0.445 cycles/px | dashed steel ring | on the plane | the highest order used |
| name plate | 1.6 × 0.8 units | text tile | on the pedestal front | the method's name |

### Parts: bins station (bins)

| part | real size → drawn | finish | held by / fed by / joined to | what it does in a beat |
|------|-------------------|--------|------------------------------|------------------------|
| value plate | 11 × 20 tiles → 5.2 × 9.5 units | dark plate | on a tray on four legs, fed by the rail | one segment's tile values |
| tile columns | one per tile | violet columns, height = value (illustrative) | on the plate | tile values of one method |
| rejected tiles | screened out | empty sockets | in the grid | no value |
| bin frames | 10 rows × 11 tiles | steel frames | over the columns | 100 µm bins |
| outlier tile X | one tile far from its bin's mean | red column | in its bin | left out above 1.5 σ |
| bin blocks | one per bin | violet blocks over the frames | rising above each bin | the bin's mean |
| method selector | seven tabs | text tiles | beside the plate | each method its own values |
| output cards | `1_1.npz`, `stripes.json` | text tiles, steel stand | beside the plate | what the run writes |

## 3. Chapters

| # | id | group | place (clickable part) | the claim (the card's title, a sentence) | the question it answers |
|---|----|-------|------------------------|-------------------------------------------|-------------------------|
| 1 | intro | 들어가며 | (whole) | 스캔 페이지를 10 µm 타일로 재고 100 µm bin으로 평균합니다 | what does the pipeline make, and from what |
| 2 | scan | 스캔에서 타일로 | scan | stripe 하나를 board 네 개가 나눠 찍어 TIFF 네 개에 담습니다 | what is in a scan folder |
| 3 | merge | 스캔에서 타일로 | merge | 같은 페이지의 board 네 장을 겹치는 32열에서 이어 붙입니다 | how four boards become one page |
| 4 | tiles | 스캔에서 타일로 | tiles | 이어 붙인 페이지를 쌓아 10 µm 타일로 자릅니다 | what unit is measured |
| 5 | screen | 잴 타일 고르기 | screen | 기준 페이지의 홀 배열과 닮은 타일만 잽니다 | which tiles are measured, and where the holes are |
| 6 | raw | 일곱 가지 방법 | raw | raw는 타일 전체의 평균 밝기입니다 | the simplest value |
| 7 | flux | 일곱 가지 방법 | flux | flux는 홀 둘레의 빛을 배경을 빼고 더합니다 | the light of each opening |
| 8 | contour | 일곱 가지 방법 | contour | contour는 반쯤 밝은 곳을 홀의 경계로 봅니다 | an edge from brightness |
| 9 | pooled | 일곱 가지 방법 | pooled | pooled는 픽셀마다 홀이 차지한 몫을 더해 면적을 구합니다 | an area from brightness |
| 10 | fit | 일곱 가지 방법 | fit | model과 differential은 블러를 넣은 홀 모양을 맞춰 봅니다 | a size with the blur put in |
| 11 | harmonic | 일곱 가지 방법 | harmonic | harmonic은 타일 전체의 격자 차수로 크기와 블러를 함께 찾습니다 | a size from the whole tile's spectrum |
| 12 | bins | bin에서 지도로 | bins | 타일 값을 100 µm bin마다 평균하고 튀는 타일은 뺍니다 | how tile values become bin values |
| 13 | recap | bin에서 지도로 | (whole) | 일곱 방법은 같은 타일에서 서로 다른 것을 잽니다 | how they compare, and what is not built yet |

## 4. Storyboard: 핵심

### 1. intro

| beat | the sentence says (one idea) | anchor (what the note points at) | the model shows (phase: what moves or changes) | view | names / values / close-up | term introduced |
|------|------------------------------|----------------------------------|-----------------------------------------------|------|---------------------------|-----------------|
| 1 | ACTIS records a mask in thousands of TIFF pages; this code turns a scan into one value per 100 µm bin per method, the input of a CD map | the whole floor | intro.path: every station lit, the rail glows from the mask to the bins | all | names of the stations | CD map |
| 2 | the path: scan, merge, tiles, screen, measure, bins; the tour follows tile T | the rail | intro.travel: a gold tile travels the rail from the mask to the bin plate | all | tile T | |
| 3 | seven methods measure the same accepted tile in one pass (`--method all`) | the bench | intro.bench: the six pedestals light one after another, the rest dim | bench | close-up: seven methods in three families | |
| 4 | the map itself is not built yet: the output is bin values per stripe | the mask | intro.map: a dashed ghost map over the mask, then the bin plate lit | scanTop | names: 아직 없음 | |

### 2. scan

| beat | the sentence says (one idea) | anchor (what the note points at) | the model shows (phase: what moves or changes) | view | names / values / close-up | term introduced |
|------|------------------------------|----------------------------------|-----------------------------------------------|------|---------------------------|-----------------|
| 1 | one pass along the mask is a stripe; four boards record it side by side | the field of view | scan.pass: the field of view runs down stripe 1, its four lanes lit | scanMask | board 1–4, stripe 1 | stripe, board |
| 2 | stripes lie side by side, N+1 right of N, sharing 32 columns | stripe 2's lane | scan.lanes: all eight lanes appear, the shared strips teal | scanTop | 32열 공유 | |
| 3 | stripe 1 runs top to bottom, stripe 2 bottom to top and is stored flipped | the arrows | scan.dir: arrows run alternately; stripe 2's stored copy turns over | scanTop | close-up: stored orientation of stripes 1 and 2 | |
| 4 | each board writes its pages into one TIFF; four files with one stripe and segment number make a segment | the RAW tray | scan.files: four stacks grow as the field moves; file name tiles appear | scanRaw | 1_1_1.tiff … 1_1_4.tiff | segment, TIFF |
| 5 | a page is 2,048 × 1,376 px, 8-bit; up to 1,500 pages; the pixel size, about 21 nm, comes from header.xml | one page | scan.page: one page lifts off stack 1 with its dimensions; header card lights | scanPage | close-up: page in px and µm at 21 nm | DN, header.xml |

### 3. merge

| beat | the sentence says (one idea) | anchor (what the note points at) | the model shows (phase: what moves or changes) | view | names / values / close-up | term introduced |
|------|------------------------------|----------------------------------|-----------------------------------------------|------|---------------------------|-----------------|
| 1 | page by page, the same page of the four boards is laid side by side | the four pages | merge.line: the four pages slide out of their stacks and line up | mergeView | board 1–4 | |
| 2 | neighbours image the same 32 columns; each gives up the 16 nearer its edge | an overlap band | merge.overlap: bands appear, the given-up halves dim | mergeSeam | close-up: 32 columns, 16 + 16, the seam | seam |
| 3 | the result is one page of 5,408 columns, seams at 1,360, 2,704 and 4,048 | the merged page | merge.join: the pages close up into one sheet, three seam lines | mergeView | 5,408, seam columns | |
| 4 | each seam's 32 shared columns are correlated page by page; the 90th percentile is printed | a seam | merge.corr: the seam band pulses, a bar per page beside it | mergeSeam | close-up: same pattern ≈ 1, empty page ≈ 0 | 상관계수 |
| 5 | a reader thread fetches about 64 MB of one board at a time; the GPU merges | the cable | merge.gpu: blocks run from the disk along the cable to the GPU | mergeGpu | close-up: 140–150 s vs 103–109 s, synthetic 2026-11 | GPU |

### 4. tiles

| beat | the sentence says (one idea) | anchor (what the note points at) | the model shows (phase: what moves or changes) | view | names / values / close-up | term introduced |
|------|------------------------------|----------------------------------|-----------------------------------------------|------|---------------------------|-----------------|
| 1 | merged pages are stacked end to end, in stored order, into one long image | the long tray | tiles.stack: pages slide onto the tray one after another | tilesView | page boundaries | |
| 2 | it is cut into square tiles of 10 µm: 476 px at 21 nm, 11 across | the grid | tiles.grid: the grid draws itself row by row | tilesTop | 476 px, 11 tiles | 타일 |
| 3 | 86 columns at each edge are not measured, the 32 shared ones among them | a margin | tiles.margin: margins hatch, the 32 shared columns teal inside | tilesEdge | close-up: 5,408 − 11 × 476 = 172 | |
| 4 | tiles run across page boundaries; rows left at the end are not used | a boundary tile | tiles.cross: a tile across a boundary glows; the last rows dim | tilesCross | close-up: 100% vs 19% in the jump test | |

### 5. screen

| beat | the sentence says (one idea) | anchor (what the note points at) | the model shows (phase: what moves or changes) | view | names / values / close-up | term introduced |
|------|------------------------------|----------------------------------|-----------------------------------------------|------|---------------------------|-----------------|
| 1 | pages are mixed: lines, pads and blank areas lie between the hole arrays | tile R | screen.mixed: tiles light by what they hold | tilesTop | 홀 배열, 선, 패드, 빈 곳 | |
| 2 | a holes-only reference page is given; a tile from its middle is the template | the easel | screen.ref: the template is cut from the page and lifted | screenRef | 기준 페이지, 기준 타일 | 기준 페이지 |
| 3 | each tile is first matched to the template: how far is its pattern moved | the stand | screen.shift: tile T rises to the stand, the template slides over it, the shift arrow | screenStand | | |
| 4 | the match is scored in each quadrant; the tile's score is the lowest of the four | the quadrants | screen.quad: the four quadrants tint with their correlation | screenStand | close-up: four values and their minimum | 사분면 |
| 5 | a tile passes at 0.80; tile S with one blank quadrant fails though the rest match | tile S | screen.fail: S replaces T on the stand, its blank quadrant red | screenStand | close-up: S's four values | |
| 6 | an accepted tile gets the reference's hole centres moved by the shift: the seeds | the seeds | screen.seeds: sky dots drop onto tile T | screenSeeds | seed A | |
| 7 | before the scan, every method measures the template itself; nothing there means nothing later | the bench | screen.check: the template's copies run to the six pedestals | bench | | |

Deep dive `lattice` from beat 2 (4 beats): how the reference's hole lattice is found: bright islands → their centres → the pitch and the two lattice vectors → the lattice and the hole shape, and what happens when the shape is ambiguous.

Deep dive `shift` from beat 3 (3 beats): how the shift is found: a windowed FFT cross-correlation → whole-pitch shifts look alike, the nearest is taken → a parabola through the peak gives the sub-pixel part.

### 6. raw

| beat | the sentence says (one idea) | anchor (what the note points at) | the model shows (phase: what moves or changes) | view | names / values / close-up | term introduced |
|------|------------------------------|----------------------------------|-----------------------------------------------|------|---------------------------|-----------------|
| 1 | raw is the mean of all pixels of the tile, in DN | the lid | raw.flat: the bars sink to one level, the violet lid settles | rawView | 평균 DN | |
| 2 | it averages the openings and the background between them together | the whole-tile panel | raw.whole: the whole-tile panel lights, patch bars split hole/background tint | rawWide | close-up: mean = share of openings × bright + rest × dark | |
| 3 | so it rises with CD and also with gain and illumination; it is the cheapest value | the lamp | raw.gain: the lamp dims, the lid drops though the holes did not change | rawView | close-up: two causes, one change | |

### 7. flux

| beat | the sentence says (one idea) | anchor (what the note points at) | the model shows (phase: what moves or changes) | view | names / values / close-up | term introduced |
|------|------------------------------|----------------------------------|-----------------------------------------------|------|---------------------------|-----------------|
| 1 | flux adds up the brightness in a disc of radius pitch/2 round each seed | the disc | flux.disc: the violet ring settles round A, the bars inside it light | fluxView | 반지름 pitch/2 | |
| 2 | the background is the median of a ring just outside, and is subtracted | the ring | flux.bg: the slate ring and the background plane appear | fluxView | close-up: profile, ring, background line | |
| 3 | blur spreads the light but keeps it inside the disc, so the sum hardly moves | the caps | flux.blur: the opening blurs and widens; the sum label stays | fluxClose | close-up: sharp and blurred profiles, same area | |
| 4 | the tile value is the mean flux in DN·px²; without bright and dark levels it is not turned into an area | the value | flux.unit: A's light mint, a shifted opening red; the unit card | fluxView | close-up: area = flux / (bright − dark) | |

### 8. contour

| beat | the sentence says (one idea) | anchor (what the note points at) | the model shows (phase: what moves or changes) | view | names / values / close-up | term introduced |
|------|------------------------------|----------------------------------|-----------------------------------------------|------|---------------------------|-----------------|
| 1 | contour takes the edge where brightness is half way between dark and bright | the half-way plane | contour.level: dark plane, bright plane, then the violet plane between | contourView | dark, bright, 50% | 윤곽선 |
| 2 | 40 rays go out from the seed, each 0.64 pitch long, sampled every quarter pixel | the rays | contour.rays: the rays shoot out | contourTop | 40 rays | |
| 3 | on each ray the first downward crossing is the edge, so a neighbour is never reached | a crossing | contour.cross: dots appear; one ray's profile runs on into a neighbour | contourTop | close-up: a ray's profile and its first crossing | |
| 4 | the 40 points make a polygon; its area gives the size | the polygon | contour.poly: the polygon closes, the equal-area circle | contourTop | close-up: circle 2√(A/π), square √A, ellipse major axis | |
| 5 | a valid opening stands 3.5 × noise above dark with 94% of rays found; blur can move the half-way edge | the edge | contour.blur: blur grows, the polygon moves a little | contourView | close-up: synthetic blur steps −0.3%, +0.2% | |

### 9. pooled

| beat | the sentence says (one idea) | anchor (what the note points at) | the model shows (phase: what moves or changes) | view | names / values / close-up | term introduced |
|------|------------------------------|----------------------------------|-----------------------------------------------|------|---------------------------|-----------------|
| 1 | pooled measures each opening only inside a small window, 5 × 5 px at this pitch | the window | pooled.window: the steel frame settles round A, outside bars dim | pooledView | 5 × 5 px | |
| 2 | bright is the second brightest of the core 3 × 3; dark the median of 16 border points | the core and border | pooled.levels: white core outline, slate border dots | pooledTop | | |
| 3 | each pixel's share of the opening is read from its brightness; the shares add up to the area | the weight caps | pooled.weights: caps rise as high as each share; the area counts up | pooledView | close-up: the 28%–72% ramp | 점유율 |
| 4 | a tile needs 70% of its openings and 65% valid; at 6.7 px pitch the border lies on the opening's own edge and none is valid | the border | pooled.fail: border pixels flash red, the light turns red | pooledTop | close-up: 6.7 px no value, 8 px a value | |

Deep dive `dense` from beat 4 (3 beats): why the window is so small at 6.7 px pitch: the window's half size from the pitch → the border pixel on a blurred edge → at 8 px pitch the border is dark.

### 10. fit

| beat | the sentence says (one idea) | anchor (what the note points at) | the model shows (phase: what moves or changes) | view | names / values / close-up | term introduced |
|------|------------------------------|----------------------------------|-----------------------------------------------|------|---------------------------|-----------------|
| 1 | model and differential compare each opening with a blurred template | the template | fit.lower: the template descends from the gantry onto A | fitView | 템플릿 | 템플릿 |
| 2 | the templates are drawn on a 5× grid at nine sizes, blurred by a Gaussian and the pixel | the library rack | fit.library: the nine rings light from small to large | fitLib | close-up: sharp → Gaussian → pixel box | 가우시안 |
| 3 | the eight neighbours' templates are added as a fixed tail | the neighbour wires | fit.neigh: eight dim wireframes settle round A | fitTop | | |
| 4 | the blur is not given: six blurs are tried on each page and the lowest RMSE wins | the blur rack | fit.blur: the six bells light in turn, one stays | fitLib | close-up: RMSE per blur | 블러, RMSE |
| 5 | model fits background, gain, shift and width in six steps | the template | fit.model: the template moves and widens over six steps; residuals shrink | fitView | step 1 … 6 | |
| 6 | differential takes one linearised step from the contour size | the step counter | fit.diff: one jump, the counter reads 1 | fitView | close-up: 6 steps vs 1, validity tests | |

Deep dive `blur` from beat 4 (4 beats): how the page blur is chosen: six candidates on up to ten openings a tile → a finer search ±0.16 px and a parabola → a page with no clear blur gives no values → the synthetic blur step.

### 11. harmonic

| beat | the sentence says (one idea) | anchor (what the note points at) | the model shows (phase: what moves or changes) | view | names / values / close-up | term introduced |
|------|------------------------------|----------------------------------|-----------------------------------------------|------|---------------------------|-----------------|
| 1 | harmonic uses the whole tile at once: a periodic array's spectrum lives only at the lattice orders | the spectrum | harm.spec: the tile panel lights, spikes rise on the spectrum plane | harmView | 격자 차수 | 스펙트럼, 차수 |
| 2 | with the phase fixed by the shift, each order is a signed amplitude | a negative spike | harm.sign: some spikes turn downward | harmTop | close-up: 2J₁(z)/z with its negative lobe | |
| 3 | the amplitudes follow gain × form factor × blur MTF × pixel | the envelope | harm.env: the envelope mesh rises over the spikes | harmView | close-up: form factor and MTF along the radius | form factor, MTF |
| 4 | width, blur and gain are fitted together from three starts, so each tile finds its own blur | the envelope | harm.fit: three trial envelopes, one remains | harmView | three starts 0.23, 0.46, 0.74 pitch | |
| 5 | a tile gives a value only when enough orders stand above the noise and the fit is well determined | the noise probes | harm.test: off-lattice probes rise, passing orders turn mint | harmTop | | |

Deep dive `orders` from beat 5 (3 beats): the tests in detail: the fundamentals and the displacement → at least five good orders up to 1.8/pitch, condition and sensitivity → the GPU fit, one thread per start.

### 12. bins

| beat | the sentence says (one idea) | anchor (what the note points at) | the model shows (phase: what moves or changes) | view | names / values / close-up | term introduced |
|------|------------------------------|----------------------------------|-----------------------------------------------|------|---------------------------|-----------------|
| 1 | each method's tile values of a segment are laid out as the tiles were | the value plate | bins.grid: columns rise tile by tile; rejected tiles stay empty | binsView | | |
| 2 | a bin is 10 tile rows along the stripe by the whole stripe across: 100 µm × 11 tiles | a bin frame | bins.frame: the frames drop over the columns | binsTop | 100 µm, 11 tiles | bin |
| 3 | a tile more than 1.5 σ from its bin's mean is left out | tile X | bins.reject: X lifts and turns red | binsClose | close-up: (n − 1)/√n | 표준편차 |
| 4 | the bin's value is the mean of the rest, for each method on its own | the bin blocks | bins.mean: blocks rise; the method tabs change the columns | binsView | | |
| 5 | each segment is written as a file of bins and tiles; tile values are kept to re-bin | the output cards | bins.files: the cards light, a line from plate to card | binsFiles | 1_1.npz, stripes.json | npz |

Deep dive `runs` from beat 5 (4 beats): what keeps a long run going: a method's error loses only its batch → a stopped run resumes → several scans on several GPUs with a 30-page trial first → stalled and failed segments, retried.

### 13. recap

| beat | the sentence says (one idea) | anchor (what the note points at) | the model shows (phase: what moves or changes) | view | names / values / close-up | term introduced |
|------|------------------------------|----------------------------------|-----------------------------------------------|------|---------------------------|-----------------|
| 1 | three families: brightness (raw, flux), boundary (contour, pooled), blurred model (model, differential, harmonic) | the bench | recap.family: pedestals light by family | bench | close-up: the seven, what each gives, in what unit | |
| 2 | all seven run in one pass: 0.33 s per merged page on a synthetic test | the rail | recap.pass: tile copies run to all pedestals at once | all | close-up: time per method, synthetic 2026-11 | |
| 3 | which follows the mask's real CD best needs CD-SEM or AFM on the same places | the bin plate | recap.compare: the method tabs cycle on the bin plate | binsView | | |
| 4 | still to build: flip even stripes, the shift between stripes, the place of each bin on the mask | the mask | recap.next: the ghost map returns on the mask, stripe 2 flips, an offset arrow | scanTop | | |

Deep dive `mapnext` from beat 4 (3 beats): the three missing steps: turn even stripes and their segment order → the shift between stripes from the kept edge columns → each bin's place from the header.

## 5. 상세

Not built: the page has one depth (핵심 with deep dives), as the AffineRANSAC tour the user named.

## 6. 개요

Not built, for the same reason.

## 7. Log

- bar: the reference sheets (pellicle principle and euvNeed beats, transformer gallery) show what mine must match: a subject that fills the frame with the note beside it and a short leader, the card at the left with the claim as title, a close-up in about four beats of ten, labels pinned where the eye is, dimmed but present context, and a picture that changes every beat; the transformer page shows an abstract subject built as lit tiles, cells and slabs with edges on a floor grid, which is the model for my data stations.
- levels: the user asked for a page in the style of the AffineRANSAC workflow tour, which has one depth (핵심 with deep dives), so this page has the 핵심 level only.
- blockout: looked at the intro overview and all 86 pictures at 1440x900. Every station reads by shape and place (mask with stripe lanes, RAW tray of board stacks, merge tray with disk and GPU, the long image with its tile grid, easel and screening stand, six pedestals on the back rail, the bin plate). Fixed: the contour, flux and pooled close views put the camera inside the pixel bars, so contour now cuts its bars at the half level once the rays are cast, flux sinks the pixels beyond its background ring, pooled sinks the pixels outside its window, and the four views were widened; a diagonal overview was tried and dropped (the scan end went behind the card), the frontal overview was widened to 62 so the bin plate clears the zoom controls; the six pedestal proxies were written as literal calls so the build sees them; the raw mean label moved off the note's side and intro beat 1 points at the mask, where the story starts.
- intro: the pictures show the whole floor with every station named (beat 1, leader to the mask), the gold path and tile T travelling it (beat 2), the six pedestals lit one by one beside the families close-up (beat 3) and the mask under the ghost map labelled as not built (beat 4). Fixed: the bench view was too small between card and note (pedestals about 80 px); a diagonal and a near-plan angle were tried and dropped (the raw end went under the card, the row sank to the bottom), the frontal view now docks the note above the row so it spans the width.
- scan: the pictures show the mask with the field of view travelling stripe 1 and its four board columns (now also drawn in a close-up, since the columns were 15 px wide in the 3D view), the eight lanes with their shared 32-column bands, stripe 2's stored copy turning over beside the orientation close-up, the four stacks growing with their file names, and board 1's page lifted beside the header.xml card. Fixed: the header stand stood inside the mask frame, so it moved behind the RAW tray between boards 1 and 2; the lifted page was tilted away from the camera and invisible (rotation sign); scan.2's note sat on the mask and hid the stripe 1 and 2 labels, so it now points at a new anchor on the lanes' east edge; the page view was re-aimed at board 1.
- merge: the pictures show the four pages flying from their stacks to the merge tray in board order, the shared 32-column bands with each board's given-up half at the three seams, the seam columns 1,360 / 2,704 / 4,048 and the 5,408-column page, the seam agreement bars (two low ones for blank pages), and the disk, cable and GPU with the 64 MB blocks travelling. Fixed: the bands, given-up halves, seam lines and merged outline lay under the page surfaces and never showed (they now sit just above the highest page); the seam view was so close that one page of dots filled the screen, so it widened; the merge notes stood over the tray, so these two views now count the model as continuing north and the notes go east.
- tiles: the pictures show the four merged pages sliding in end to end over the dashed page boundaries, the 10 um grid drawing row by row with tile T in gold, the right edge with the hatched 86-column margin and the shared 32 columns in teal, and the tile across the first page boundary. Fixed: the edge view was so far out that the 86 columns were 14 px wide, so it moved in and looks almost straight down; the crossing tile was fainter than tile T beside it, so its fill is stronger, the boundary it crosses is drawn solid in teal, and tile T fades while it is followed; the close-up bar's "100%" ran off the panel (cuBar now writes a long bar's value inside it).
- screen: the pictures show the long image with lines, pads and blank tiles in red and the hole arrays labelled, the reference page on its easel with the reference tile cut from its middle, tile T carried to the stand and compared after the shift, the four quadrant scores of T (lowest 0.90) and of S (0.12 in its blank quadrant, red), the seeds with opening A, and the bench where every method first measures the reference tile. Nothing needed fixing beyond the earlier hidden-label fix.
- raw: the pictures show tile T's bars flattening into one mean plane (87 DN), the whole tile on the easel with holes and background both inside the average, and the lamp dimming so every bar and the mean drop (66 DN) while the holes stay the same. Fixed: the last beat's note stood above the lamp and pushed the pedestal into the bottom corner, so the beat now uses the close view and points at the plate's east edge, where the mean label is.
- flux: the pictures show the violet cylinder of radius pitch/2 over opening A with the bars above the background lifted in violet, the background ring and its plane with the profile close-up, the sum label holding near 1,474 DN·px² while the blur widens, and the unit beat with an off-centre opening ringed in red as no value. Fixed: the first beat's note went above the pedestal, which left the pedestal small in the bottom corner (the chapter's tallest note, with a picture, sets the room above), so the beat now pins its note to the east.
- contour: the pictures show the bright, dark and half-way levels on tile T's bars, the bars cut at the half level with the 40 rays drawn from the seed, the profile close-up where a ray crosses the level, the violet polygon and its equal-area size, and the size label moving as the blur steps while the close-up compares the three methods' median shifts. The camera passes over the whole bench while it moves from the side view to the top view (the engine's path between distant views); no fix needed.
- pooled: the pictures show the steel 5 × 5 window over opening A with the bars outside sinking, the bright level from the centre 3 × 3 and the 16 border points, the violet shares with the area label (9.0 px²), and the failure at pitch 6.7 px with the border pixels on the hole's blurred edge in red. Fixed: twelve loops (this chapter's among them) restarted just before the 6 s rest picture, so the rest showed their start; each now holds 2.6 s. The failure pulse dipped to zero, so the red marks, the no-value state and the LEDs blinked off; it now ramps up and stays. The red marks used the occupancy, which is zero on the border by construction (the dark level is the border's own median); they now mark border pixels above that median. Running src/actis/pooled.py on the page's synthetic tile showed every hole rejected by two tests about equally (contrast under 3.5 × the border's spread, and border share over 3.5 %), and all passing at 8 px pitch; the dense dive and the about table had named only the border share and now name both.
- fit: the pictures show the violet template lowered on its rod onto opening A, the library of nine template sizes as rings with the blur close-up, the eight neighbour templates, the six orange blur bells with the RMSE bars, model's six updates (width 3.81 px) and differential's single step with its close-up. Fixed: the tall bars around A hid the templates, and the camera looked in from low down; once the template is down the bars beyond A's eight neighbours now sink and darken (as at flux and pooled), and the view looks down more steeply.
- harmonic: the pictures show the glass frequency plane with tile T on its easel and the order spikes rising, the signed amplitudes with the jinc close-up, the violet envelope with the blur's MTF along the back edge, the fit cycling through its three starts (width 3.81 px), and the noise probes between the orders in the top view. Fixed: the orange MTF curve hung in the air with nothing naming it, so the envelope and fit beats label it "블러의 MTF"; the start count stood on an anchor under the note (flagged hidden), so it now shares the width label.
- bins: the pictures show the method's tile values standing where their tiles were (screened-out tiles empty), the 10-row bin across the stripe in the top view with the seven method tabs, tile X rising red past the 1.5 σ band with the close-up, the bin mean plane over the remaining tiles, and the npz and stripes.json signs. Fixed: the outlier view put the camera among the bars with the note over tile X; it is now wider and steeper and pins its note east.
- recap: the pictures show the seven pedestals along the rail with the summary table close-up, the whole path with the time close-up, the bin plate cycling through the seven methods' values with the method named at its tab, and the mask with stripe 2's pages turning over and the ghost map. Fixed: the method label combined two highlight classes and its text was pale on a pale chip; it now uses the plain violet label, as the bins chapter does.
- dives: the pictures show the lattice dive's islands, centres, basis vectors and shape ring on the reference page; the shift dive's correlation peak and its pitch ambiguity on the stand; the dense dive's 5 × 5 window with its border on the blurred edge and the 7 × 7 window at 8 px pitch; the blur dive's six candidate bells, the RMSE vertex, a page that fails (red bells) and the blur-step comparison; the orders dive's fundamental orders, the 1.8/pitch ring and one GPU thread per start; the runs dive's failed tile, the rerun, the files and the supervisor; and the map dive's flipped even stripe, its offset and the edge strips. Fixed: the lattice view spanned twenty pitches, so its centre dots (white, on white holes) and its one-pitch basis vectors could not be seen; the view now centres on the middle hole at a third of the width, the centres are violet, and the names point at that hole (the pitch name had pointed at the page's far edge, under the note). The blur candidates' name and the orders dive's two names stood east of anchors under the note (flagged hidden); the first now stands above the bells, the second is one name below the envelope anchor. The dense dive named only the 3.5 % border test as the cause; it now names both tests the repository's code applies (see the pooled line).
- review: read every chapter and dive in order (the text printed from content.js and deep.js, beside korean.md and the term list), took all 86 pictures at 1440x900 and audited at 1440x900, 1366x657, 1024x768 and 390x844 (the tool runs the phone at 500x844), and used the page by hand in a browser: arrows across a chapter boundary, a dive from its button and back, a click on the harmonic stand from the bins chapter and its chip back, autoplay at 1× and 2×, zoom then R, the glossary, the about dialog and a 390 px window. Fixed in the text: the scan page size now reads 1,376열 × 2,048행 (columns first, as everywhere else); the pooled failure and the test notes say pitch 6.77 px (the generator's value; the README rounds it to 6.7); harmonic's amplitude is "the product of" its four factors and names the pixel sinc, not "× … × 픽셀의 곱"; the map dive says the header offset's accuracy is not yet known rather than that it may be wrong; the intro note says "contour의 선 40개" instead of "40개 ray"; bins.2 gives the bin as 10 tile rows (100 um) with 11 tiles across at 21 nm. In the close-ups the axes said "opening A" and the flux unit panel "bright, dark"; they now say 홀 A and 밝은·어두운 기준. The about dialog's table put whole phrases in no-wrap cells and scrolled sideways at 1440; it is now a four-column table (contour and pooled give a size from the area, as pooled.py does) with the no-value conditions as a list below. Fixed in the views: merge.2 stood so close that the RAW tray's tags were cut by the top bar and the seam sat mid-room (leader 317 px); it now looks down more steeply with the seam beside the note (188 px). fit.1 has its own closer view of the template (302 → 261 px). Names with no room at 1024 and on the phone: board 4 (merge.1 now points its note at board 4, so the name is the leader's own), 5,408열, the seam values (alternating above and below), contour's line name (anchor moved to the neighbour hole and shortened to 이웃 홀 쪽 선), the contour size, harmonic's width, 정사각 격자 and the dense pitch, each moved to a side away from the note. The final audit has no hidden names at any size. Still rough: nine leaders of 261–275 px at 1440 (merge.5, tiles.4, flux.1, contour.3, pooled.1, pooled.2, fit.1, bins.3, dense.2) and one each at 1366 (recap.2, 274) and 1024 (screen.3, 262), in close views where the part the sentence names sits mid-room and the note docks east; the median leader is 141 px at 1440, above the reference pages' 60–125. The overview beats (intro.3, screen.7, recap.1, recap.2) leave the top of the frame empty: the wide row of stands or the whole floor takes the full width under the note's band, which the engine judged larger than with the note beside it.
