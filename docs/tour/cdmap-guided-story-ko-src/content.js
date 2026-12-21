  // =====================================================================
  // content.js: sources, looped motions, chapters. Every number is in research.md.
  // =====================================================================
  const SOURCES = {
    readme: ['ACTIS_analysis README.md: 일곱 방법의 시간, stripe 측정, 여러 스캔 측정 (2026-11)', '../../README.md'],
    data: ['docs/actis-data.md: ACTIS 스캔 데이터에 대해 알려진 것과 확인할 것 (2026-11-25)', '../actis-data.md'],
    metro: ['docs/metrology.md: 측정 방법의 근거와 한계', '../metrology.md'],
    stripes: ['src/actis/stripes.py: board 합치기, 타일, bin, 출력 (2026-11-27)', '../../src/actis/stripes.py'],
    bench: ['src/actis/tiff_benchmark.py: 방법 목록과 단위', '../../src/actis/tiff_benchmark.py'],
    tiles: ['src/actis/tiff_tiles.py: 기준 타일, 선별, 이동량, 격자 차수 표본', '../../src/actis/tiff_tiles.py'],
    sites: ['src/actis/tiff_sites.py, tiff_sites.cu: contour, flux, 템플릿 맞춤, 페이지 블러', '../../src/actis/tiff_sites.py'],
    est: ['src/actis/estimators.py: 홀 하나의 측정 방법들', '../../src/actis/estimators.py'],
    harm: ['src/actis/harmonics.py, tiff_harmonics.py: 격자 차수 맞춤', '../../src/actis/harmonics.py'],
    pooled: ['src/actis/pooled.py: 점유율 면적', '../../src/actis/pooled.py'],
    disc: ['src/actis/discovery.py: 홀 격자와 모양 찾기', '../../src/actis/discovery.py'],
    scans: ['src/actis/scans.py: 여러 스캔의 무인 측정', '../../src/actis/scans.py'],
    lasertec: ['Lasertec, ACTIS A150 Actinic EUV Patterned Mask Inspection System (제품 페이지)', 'https://www.lasertec.co.jp/en/products/semiconductor/actis_a150.html'],
    miyai: ['Miyai 외, Actinic patterned mask defect inspection for EUV lithography, Proc. SPIE 11148 (2019)', 'https://doi.org/10.1117/12.2538001'],
    fiekowsky: ['Fiekowsky, US 특허 6,760,473 (2004): 밝기 profile의 flux를 밝기 차로 나눈 면적', 'https://patentimages.storage.googleapis.com/fa/6b/20/26e3033258a066/US6760473.pdf'],
    nist: ['NIST, 광학 CD 계측의 여러 차수 영상(metrology.md에서 인용)', 'https://tsapps.nist.gov/publication/get_pdf.cfm?pub_id=912169'],
    guizar: ['Guizar-Sicairos, Thurman, Fienup, Efficient subpixel image registration algorithms, Optics Letters 33(2), 156–158 (2008)', 'https://doi.org/10.1364/OL.33.000156']
  };

  const LOOPS = {
    'intro.travel': 9.5, 'intro.bench': 6,
    'scan.pass': 5, 'scan.lanes': 3.6, 'scan.dir': 3.6, 'scan.files': 4.6,
    'merge.line': 2.8, 'merge.overlap': 3.2, 'merge.corr': 2.8,
    'tiles.stack': 4, 'tiles.grid': 3.4,
    'screen.shift': 4.8, 'screen.check': 3.8,
    'raw.flat': 2.6, 'raw.gain': 2.6,
    'flux.blur': 2.7, 'contour.rays': 2.6, 'contour.blur': 2.7,
    'pooled.weights': 2.6, 'pooled.wide': 2.6,
    'fit.lower': 2.6, 'fit.library': 4.5, 'fit.blur': 5.2, 'fit.model': 3.8, 'fit.diff': 2.6,
    'harm.spec': 2.6, 'harm.sign': 2.6, 'harm.fit': 4.8,
    'bins.grid': 2.8, 'bins.reject': 2.6, 'bins.mean': 3.4,
    'recap.family': 6, 'recap.pass': 3.4, 'recap.compare': 8.4, 'recap.next': 4,
    'shiftd.pitch': 3.2, 'recap.flip': 2.6, 'recap.offset': 2.6
  };

  const CHAPTERS = [
    // ---------------------------------------------------------------
    {
      id: 'intro', short: '들어가며', group: '들어가며', place: null,
      name: '스캔 페이지를 10 µm 타일로 재고 100 µm bin으로 평균합니다',
      brief: 'ACTIS_analysis의 actis.stripes가 ACTIS 스캔 한 번을 무엇으로 바꾸는지, 그 사이에 어떤 단계가 있는지 보여 줍니다. 바닥 위의 작업대는 데이터가 지나는 순서대로 놓여 있습니다.',
      note: '작업대의 배치와 크기는 설명을 위한 것이고, 작업대마다 축척이 다릅니다. 각 장의 메모에 그 장의 축척을 적었습니다.',
      io: ['스캔 폴더: header.xml, stripe마다 board TIFF', 'segment마다 방법별 bin 값과 타일 값, stripes.json'],
      dir: 'intro', ph: 'path', emph: 'path', view: 'all',
      beats: [
        { t: 'ACTIS 스캔은 마스크 한 장을 수천 장의 TIFF 페이지로 남깁니다. **actis.stripes**는 이 페이지들을 ==방법마다 100 µm bin 하나에 값 하나==로 바꿔 **CD map**의 재료를 만듭니다.', at: 'maskE',
          look: [['스캔', 'maskE', 'n', 'is-cat'], ['board 합치기', 'mergeE', 'n', 'is-cat'], ['타일', 'longE', 'n', 'is-cat'], ['선별', 'standE', 'n', 'is-cat'], ['일곱 가지 방법', 'benchE', 'n', 'is-cat'], ['bin', 'binsE', 'n', 'is-cat']] },
        { t: '투어는 stripe 1의 타일 하나인 ==타일 T==를 따라갑니다. 마스크에서 출발해 board 합치기, 타일 자르기, 선별, 측정을 거쳐 bin 판에 닿습니다.', at: 'travel', ph: 'travel',
          look: [['타일 T', 'travel', 'n', 'is-gold']] },
        { t: '--method all로 실행하면 선별을 통과한 같은 타일을 ==일곱 가지 방법이 한 번에== 잽니다. 뒷줄의 받침대 여섯 개가 그 방법들이고, model과 differential은 하나를 같이 씁니다.', at: 'benchE', ph: 'bench', emph: 'bench', view: 'bench', pic: 'families' },
        { t: '지도 자체는 아직 그리지 않습니다. 결과는 ==stripe마다 따로 놓인 bin 값==이고, 짝수 stripe를 뒤집어 마스크 위에 놓는 단계는 아직 없습니다.', at: 'maskE', ph: 'map', emph: 'map', view: 'scanTop',
          look: [['아직 없는 CD map', 'maskE', 'w', 'is-dim']] }
      ],
      terms: [['CD map', '마스크 위 자리마다 CD를 색으로 나타낸 지도. 이 코드는 그 값을 만드는 데까지 합니다.'], ['bin', '이웃한 타일 여러 개를 묶은 칸. 기본은 stripe 방향 100 µm에 stripe 폭 전체입니다.']],
      more: ['방법 일곱 가지는 raw, flux, contour, pooled, model, differential, harmonic입니다(tiff_benchmark.py의 METHODS).', '단위는 raw가 DN, flux가 DN·px², 나머지 다섯이 px입니다.'],
      src: ['readme', 'stripes', 'bench']
    },
    // ---------------------------------------------------------------
    {
      id: 'scan', short: '스캔', group: '스캔에서 타일로', place: 'scan',
      name: 'stripe 하나를 board 네 개가 나눠 찍어 TIFF 네 개에 담습니다',
      brief: '스캔 폴더 안에 무엇이 어떤 이름으로 들어 있는지 정리합니다. 이 규칙을 알아야 다음 장에서 페이지를 올바르게 이어 붙일 수 있습니다.',
      note: '마스크(실제 152 mm)를 6 단위로 그렸고, stripe는 실제보다 약 120배 넓게 여덟 개만 그렸습니다. 패턴 배치는 지어낸 것이며 기기 자체는 그리지 않았습니다. RAW 쟁반의 페이지는 1 단위 = 1,000 px입니다.',
      io: ['마스크의 패턴', 'stripe와 segment마다 board TIFF 네 개, header.xml'],
      dir: 'scan', ph: 'pass', emph: 'scan', view: 'scanMask',
      beats: [
        { t: '기기는 마스크를 긴 띠 모양으로 한 번씩 훑습니다. 한 번 훑은 띠가 **stripe**이고, ==board 네 개가 stripe를 나란히 나눠 찍습니다==.', at: 'fovE', pic: 'boards4',
          look: [['stripe 1', 'laneTop0', 'n', 'is-att'], ['board 1~4', 'fovE', 'w']] },
        { t: 'stripe는 나란히 놓입니다. stripe N+1은 N의 오른쪽에 오고, ==이웃한 두 stripe는 32열을 함께 찍습니다==.', at: 'lanesE', ph: 'lanes', view: 'scanTop',
          look: [['stripe 1', 'laneTop0', 'n'], ['stripe 2', 'laneTop1', 'n'], ['stripe 8', 'laneTop7', 'n']] },
        { t: 'stripe 1은 위에서 아래로 훑어 그대로 저장합니다. stripe 2는 아래에서 위로 훑어 ==뒤집힌 채 저장되며==, 이 순서가 번갈아 이어집니다.', at: 'arrowsE', ph: 'dir', view: 'scanTop', pic: 'orient',
          look: [['stripe 2의 저장본', 's2E', 'e', 'is-att', 1.5]] },
        { t: 'board마다 페이지를 TIFF 파일 하나에 차례로 쌓습니다. 이름은 1_1_1.tiff처럼 stripe, **segment**, board 번호이고, ==번호가 같은 네 파일이 segment 하나==입니다.', at: 'filesE', ph: 'files', view: 'scanRaw',
          look: [['board 1', 'board0', 'n'], ['board 2', 'board1', 'n'], ['board 3', 'board2', 'n'], ['board 4', 'board3', 'n']] },
        { t: 'board 페이지는 1,376열 × 2,048행의 8-bit 영상입니다. 픽셀 크기는 ==스캔마다 header.xml에서 읽으며==, 약 21 nm가 흔한 값입니다.', at: 'pageUpE', ph: 'page', view: 'scanPage', pic: 'pageDims' }
      ],
      terms: [['stripe', '기기가 마스크를 한 번 훑으며 찍은 긴 띠. 이웃 stripe와 32열을 공유합니다.'], ['board', 'stripe를 나란히 나눠 찍는 네 개의 기록 단위. 왼쪽부터 1~4번이고 board마다 TIFF가 따로 있습니다.'], ['segment', 'stripe를 세로로 나눈 토막. stripe와 segment 번호가 같은 board TIFF 네 개가 segment 하나입니다.'], ['header.xml', '스캔 폴더에 하나 있는 설정 파일. 픽셀 크기를 여기서 읽습니다.']],
      more: ['파일은 이름만 보고 찾으므로 폴더 이름과 깊이는 상관없습니다. 같은 이름이 두 번 나오면 실행을 멈춥니다.', 'board가 하나라도 빠진 segment는 목록에만 남기고 재지 않습니다.', '21 nm/px에서 board 페이지는 28.9 × 43.0 µm, 1,500장짜리 segment는 64.5 mm입니다(계산값).', 'header.xml을 읽는 코드(actis.header)는 측정 워크스테이션에만 있습니다. --pixel-nm로 값을 직접 줄 수도 있고, 0.005~0.1 µm를 벗어난 값은 잘못 읽은 것으로 보고 멈춥니다.', 'ACTIS A150은 Lasertec이 2019년에 발표한 13.5 nm 파장의 EUV 패턴 마스크 검사 장비이며, EUV는 공기에 흡수되므로 검사는 진공에서 합니다.'],
      src: ['data', 'stripes', 'lasertec', 'miyai']
    },
    // ---------------------------------------------------------------
    {
      id: 'merge', short: '합치기', group: '스캔에서 타일로', place: 'merge',
      name: '같은 페이지의 board 네 장을 겹치는 32열에서 이어 붙입니다',
      brief: 'board 네 개는 같은 순간에 stripe의 서로 다른 부분을 찍습니다. 이 장은 그 네 장을 stripe 폭 전체의 한 페이지로 만드는 방법과, 이어 붙인 자리를 검사하는 방법입니다.',
      note: '페이지는 1 단위 = 1,000 px로 그렸습니다. 겹치는 32열의 띠는 보이도록 네 배 넓게 그렸고, 상관계수 막대의 값은 예시입니다.',
      io: ['번호가 같은 board 페이지 네 장', '5,408열짜리 페이지 한 장, seam마다 상관계수'],
      dir: 'merge', ph: 'line', emph: 'merge', view: 'mergeView',
      beats: [
        { t: '페이지마다 네 board에서 같은 번호의 페이지를 꺼내 ==왼쪽부터 board 1, 2, 3, 4 순서로== 놓습니다. 이 순서는 바뀌지 않습니다.', at: 'mp3',
          look: [['board 1', 'mp0', 'n'], ['board 2', 'mp1', 's'], ['board 3', 'mp2', 'n'], ['board 4', 'mp3', 'e']] },
        { t: '이웃한 두 board는 같은 32열을 찍습니다. 두 board가 ==가장자리 쪽 16열씩을 내놓아==, 열마다 더 안쪽에서 찍은 board의 값을 씁니다.', at: 'seamE', ph: 'overlap', view: 'mergeSeam', pic: 'overlap' },
        { t: '그러면 페이지 한 장이 ==5,408열==(4 × 1,376 − 3 × 32)이 됩니다. 이어 붙인 자리인 **seam**은 1,360, 2,704, 4,048열에 놓입니다.', at: 'mergeE', ph: 'join', data: 'seamCols' },
        { t: '페이지마다 seam의 공유 32열끼리 상관계수를 구합니다. 같은 패턴이면 1에 가깝고 ==빈 페이지나 어긋난 board는 0에 가깝습니다==.', at: 'corrE', ph: 'corr', view: 'mergeCorr', pic: 'seamCorr' },
        { t: '읽기 스레드는 한 board를 약 64 MB씩 미리 읽고, **GPU**가 네 장을 합칩니다. ==디스크를 덜 오가도록 묶어 읽는 것==이 이 단계의 속도를 정합니다.', at: 'cableM', ph: 'gpu', view: 'mergeGpu', pic: 'readTime' }
      ],
      terms: [['seam', 'board 두 장을 이어 붙인 자리. 합친 페이지에는 seam이 세 개 있습니다.'], ['상관계수', '두 영상의 밝기가 함께 오르내리는 정도. 1이면 같은 모양, 0이면 관계가 없습니다.']],
      more: ['콘솔은 seam마다 segment 페이지들의 90번째 백분위를 보여 줍니다. 빈 페이지가 값을 끌어내리지 않게 하려는 것입니다.', '32열이 모든 seam에서 정확히 겹치는지, board들의 gain과 dark level이 같은지는 실제 페이지에서 아직 확인하지 않았습니다.', 'board마다 페이지 수가 다르면 네 board에 모두 있는 페이지까지만 재고 메모를 남깁니다.'],
      src: ['stripes', 'data', 'readme']
    },
    // ---------------------------------------------------------------
    {
      id: 'tiles', short: '타일', group: '스캔에서 타일로', place: 'tiles',
      name: '이어 붙인 페이지를 쌓아 10 µm 타일로 자릅니다',
      brief: '측정의 단위는 페이지가 아니라 타일입니다. 이 장은 segment 하나를 긴 영상 하나로 보고, 같은 크기의 정사각형으로 나누는 규칙입니다.',
      note: '페이지 네 장만 그렸습니다(실제 segment는 최대 1,500장). 홀은 타일 한 변에 약 70개 대신 12개로 그렸고, 공유 32열의 띠는 두 배 넓게 그렸습니다.',
      io: ['합친 페이지들', '476 px 타일의 격자(21 nm에서 가로 11개)'],
      dir: 'tiles', ph: 'stack', emph: 'tiles', view: 'tilesView',
      beats: [
        { t: '합친 페이지를 ==저장된 순서와 방향 그대로== 이어 붙여 segment 하나를 긴 영상 하나로 만듭니다. 짝수 stripe도 여기서는 뒤집지 않습니다.', at: 'longE',
          look: [['페이지 경계', 'pageB0', 'e', 'is-dim']] },
        { t: '긴 영상을 10 µm 정사각형 **타일**로 자릅니다. 21 nm에서 ==한 변이 476 px==이고, stripe 폭에 11개가 들어갑니다.', at: 'gridE', ph: 'grid', view: 'tilesTop', pic: 'tileSize' },
        { t: '타일 11개를 가운데에 맞추면 양쪽에 86열씩 남습니다. 이웃 stripe와 공유하는 32열도 ==어느 타일에도 들지 않습니다==.', at: 'marginE', ph: 'margin', view: 'tilesEdge', pic: 'tileFit' },
        { t: '타일은 페이지 경계를 넘어갈 수 있습니다. 경계에서 패턴이 끊기면 그런 타일만 떨어지므로 ==경계를 넘는 타일의 통과율을 따로 기록합니다==.', at: 'crossE', ph: 'cross', view: 'tilesCross', pic: 'jumpTest' }
      ],
      terms: [['타일', '측정의 단위인 정사각형. 기본은 한 변 10 µm이고 픽셀 수는 픽셀 크기에서 정합니다.']],
      more: ['타일 한 변은 10 µm를 평균 픽셀 크기로 나눠 가장 가까운 짝수로 정합니다. 16 px보다 작으면 거부합니다.', 'segment 끝에서 타일 한 줄을 채우지 못하는 행은 쓰지 않습니다.', '페이지 사이가 끊기거나 겹치지 않는다는 가정은 실제 페이지에서 확인하지 않았습니다.'],
      src: ['stripes', 'readme']
    },
    // ---------------------------------------------------------------
    {
      id: 'screen', short: '선별', group: '잴 타일 고르기', place: 'screen',
      name: '기준 페이지의 홀 배열과 닮은 타일만 잽니다',
      brief: '페이지에는 홀 배열 말고도 여러 패턴이 섞여 있습니다. 이 장은 잴 타일을 고르고, 고른 타일에서 홀이 있는 자리를 정하는 단계입니다.',
      note: '선별대 위의 타일은 3.4배 확대한 것입니다. 사분면의 상관계수와 이동량은 예시 값이고, 0.80은 프로그램의 기본 문턱입니다.',
      io: ['타일, 홀만 있는 기준 페이지', '통과한 타일과 그 타일의 홀 중심(seed)'],
      dir: 'screen', ph: 'quad', emph: 'screen', view: 'screenStand',
      beats: [
        { t: '페이지에는 홀 배열 사이로 선, 패드, 빈 곳이 섞여 있습니다. ==홀이 없는 타일까지 재면 bin 값이 흐려지므로== 먼저 골라냅니다.', at: 'tileRE', ph: 'mixed', view: 'screenTiles', data: 'kinds' },
        { t: '고르는 기준은 사용자가 주는 **기준 페이지**입니다. 홀만 있는 페이지를 받아 ==가운데에서 타일 크기만큼 잘라 낸 것이 기준 타일==입니다.', at: 'easelE', ph: 'ref', view: 'screenRef', deep: 'lattice' },
        { t: '타일마다 먼저 기준 타일과 패턴이 얼마나 어긋나 있는지 구합니다. 기준 타일을 ==그만큼 옮겨 겹친 뒤에== 둘을 비교합니다.', at: 'standE', ph: 'shift', view: 'shiftWide', deep: 'shift',
          look: [['타일 T', 'tileTE', 'e', 'is-gold']] },
        { t: '비교는 타일을 네 **사분면**으로 나눠 따로 합니다. 사분면마다 상관계수를 구하고 ==가장 낮은 값이 타일의 점수==입니다.', at: 'quadE', pic: 'quads', pb: 0, data: 'quadVals' },
        { t: '점수가 0.80 이상이면 통과입니다. 타일 S처럼 ==한 사분면이 비어 있으면== 나머지가 잘 맞아도 떨어집니다.', at: 'quadBad', ph: 'fail', pic: 'quads', pb: 1, data: 'quadVals' },
        { t: '통과한 타일에는 기준 타일의 홀 중심을 같은 만큼 옮겨 놓습니다. 측정 방법들은 ==이 seed에서 출발하며== 타일마다 홀을 새로 찾지 않습니다.', at: 'seedA', ph: 'seeds', view: 'screenSeeds',
          look: [['홀 A', 'seedA', 'e', 'is-gold', 1.6]] },
        { t: '스캔을 읽기 전에 방법마다 기준 타일부터 잽니다. ==기준 타일에서 값을 못 내는 방법은 스캔에서도 못 내므로==, 콘솔이 그 결과를 먼저 보여 줍니다.', at: 'railJ', ph: 'check', emph: 'bench', view: 'bench' }
      ],
      terms: [['기준 페이지', '홀만 있는 페이지. --reference로 주며, 스캔과 같은 배율과 방향이어야 합니다.'], ['기준 타일', '기준 페이지 가운데에서 타일 크기만큼 잘라 낸 영상. 모든 타일을 이것과 비교합니다.'], ['사분면', '타일을 가로세로 반씩 나눈 네 부분.'], ['seed', '통과한 타일 위의 홀 중심. 기준 타일의 홀 중심을 이동량만큼 옮긴 것입니다.']],
      more: ['기준 페이지에 홀 배열이 여러 개 있으면 배열마다 기준 타일을 만들고, 타일은 가장 잘 맞는 것을 씁니다.', '선별은 모든 완전한 타일에 대해 하며 페이지 안의 위치와 상관이 없습니다.', '합성 시험에서 합친 페이지 한 장의 타일 672개를 한 번에 묶을 때 타일당 약 11.7 µs가 걸렸습니다(128 px 타일, RTX 4060 Ti, 2026-11).'],
      src: ['tiles', 'disc', 'readme', 'data']
    },
    // ---------------------------------------------------------------
    {
      id: 'raw', short: 'raw', group: '일곱 가지 방법', place: 'raw',
      name: 'raw는 타일 전체의 평균 밝기입니다',
      brief: '가장 단순한 값입니다. 홀을 하나도 따로 보지 않고 타일의 모든 픽셀을 그대로 평균합니다.',
      note: '받침대 위의 막대는 타일 T의 34 × 34 px 부분이고, 막대 높이가 밝기입니다. 밝기는 흐린 원으로 계산한 예시이며 측정값이 아닙니다.',
      io: ['통과한 타일', '타일마다 평균 DN'],
      dir: 'raw', ph: 'flat', emph: 'raw', view: 'rawView',
      beats: [
        { t: '**raw**는 타일의 모든 픽셀 밝기를 더해 픽셀 수로 나눈 값입니다. 단위는 영상에 저장된 밝기인 **DN**이고, ==타일 하나에 숫자 하나==가 남습니다.', at: 'lidE', data: 'rawMean' },
        { t: '평균에는 홀과 그 사이의 배경이 함께 들어갑니다. 홀이 커지면 밝은 픽셀이 늘어 ==평균이 올라가므로== CD를 따라 움직입니다.', at: 'panelRaw', ph: 'whole', view: 'rawWide', pic: 'rawMix',
          look: [['타일 T 전체', 'panelRaw', 'e', 'is-gold']] },
        { t: '하지만 조명이 약해지거나 검출기의 gain이 바뀌어도 평균이 함께 움직입니다. ==홀이 그대로여도 값이 바뀌며==, 대신 계산은 가장 가볍습니다.', at: 'lidE', ph: 'gain', view: 'rawView', pic: 'twoCauses', data: 'rawMean' }
      ],
      terms: [['DN', '영상에 저장된 밝기 값. 8-bit 영상에서는 0~255입니다.']],
      more: ['합성 16.9 GB segment 시험에서 밝기 계산은 GPU 시간 0.5초, 선별은 13초였습니다(2026-11).', '조명의 고르지 않음과 광원의 변화는 검출기 위치와 섞여 나타납니다(metrology.md).'],
      src: ['bench', 'readme', 'metro']
    },
    // ---------------------------------------------------------------
    {
      id: 'flux', short: 'flux', group: '일곱 가지 방법', place: 'flux',
      name: 'flux는 홀 둘레의 빛을 배경을 빼고 더합니다',
      brief: '홀 하나하나에서 나온 빛의 양을 잽니다. raw와 달리 홀마다 따로 재고, 홀 사이의 배경은 빼고 계산합니다.',
      note: '보라색 원기둥이 더하는 영역이고, 막대 위의 보라색 부분이 배경 위로 솟은 양입니다. 픽셀 값과 합계는 예시입니다.',
      io: ['통과한 타일과 seed', '홀마다 flux의 타일 평균(DN·px²)'],
      dir: 'flux', ph: 'disc', emph: 'flux', view: 'fluxView',
      beats: [
        { t: '**flux**는 seed를 중심으로 ==반지름이 **pitch**의 절반인 원== 안의 밝기를 더합니다. 원의 가장자리에 걸친 픽셀은 원 안에 든 몫만큼만 셉니다.', at: 'fluxE', side: 'e' },
        { t: '배경은 원 바로 바깥, pitch의 0.48~0.64배 고리에 있는 픽셀의 중앙값입니다. ==모든 픽셀에서 배경을 빼고== 남은 양만 더합니다.', at: 'fluxBgE', ph: 'bg', pic: 'fluxProfile', pb: 0 },
        { t: '**블러**는 빛을 옆으로 퍼뜨리지만 대부분 원 안에 남깁니다. 그래서 ==블러가 바뀌어도 합은 거의 그대로==입니다.', at: 'fluxCapE', ph: 'blur', view: 'fluxClose', pic: 'fluxProfile', pb: 1, data: 'fluxSum' },
        { t: '빛의 중심이 seed에서 pitch의 4분의 1 안에 있고 SNR이 3.5 이상이면 유효합니다. 값은 DN·px²로 남고, ==밝기 기준이 없어 면적으로 바꾸지 않습니다==.', at: 'fluxLed', ph: 'unit', pic: 'fluxArea',
          look: [['무효: 중심이 어긋남', 'fluxBadE', 'e', 'is-bad', 1]] }
      ],
      terms: [['pitch', '이웃한 홀 중심 사이의 거리. 기준 페이지에서 찾습니다.'], ['블러', '광학계가 한 점을 둘레로 퍼뜨리는 정도. 이 코드는 가우시안의 표준편차(px)로 나타냅니다.'], ['SNR', '신호가 잡음의 몇 배인지 나타낸 값. 여기서 잡음은 배경 고리의 사분위 범위로 잽니다.']],
      more: ['flux를 면적으로 바꾸려면 홀 안과 배경의 밝기를 따로 알아야 합니다(면적 = flux ÷ (bright − dark)). stripe 측정에는 그 값이 없습니다.', '이웃 홀에서 번진 빛, 배경 추정의 오차, gain은 그대로 남습니다(metrology.md).', 'flux를 밝기 차로 나눠 면적을 구하는 생각은 Fiekowsky의 특허에도 있습니다.'],
      src: ['est', 'sites', 'metro', 'fiekowsky']
    },
    // ---------------------------------------------------------------
    {
      id: 'contour', short: 'contour', group: '일곱 가지 방법', place: 'contour',
      name: 'contour는 반쯤 밝은 곳을 홀의 경계로 봅니다',
      brief: '홀의 가장자리를 밝기에서 바로 찾는 방법입니다. 경계를 찾은 뒤 그 안의 넓이에서 크기를 구합니다.',
      note: '흰 판은 홀의 가장 밝은 값, 회색 판은 배경, 보라색 원판은 그 한가운데 밝기입니다. 픽셀 값과 크기 표시는 예시입니다.',
      io: ['통과한 타일과 seed', '홀마다 크기(px)의 타일 평균'],
      dir: 'contour', ph: 'level', emph: 'contour', view: 'contourView',
      beats: [
        { t: '**contour**는 홀 안의 밝은 값과 바깥의 어두운 값을 먼저 정합니다. ==두 값의 한가운데 밝기==를 지나는 선이 홀의 **윤곽선**입니다.', at: 'conHalfE', data: 'conLevels' },
        { t: 'seed에서 선 40개를 사방으로 뻗습니다. 선 하나는 pitch의 0.64배 길이이고, ==4분의 1 픽셀마다 밝기를 읽습니다==.', at: 'conHalfE', ph: 'rays', view: 'contourTop' },
        { t: '선마다 밝기가 처음으로 한가운데 값 아래로 내려가는 자리가 경계입니다. ==처음 만나는 자리만 쓰므로== 이웃 홀까지 가지 않습니다.', at: 'conCrossE', ph: 'cross', view: 'contourTop', pic: 'rayProfile',
          look: [['이웃 홀 쪽 선', 'conLongE', 's', 'is-gold', 1.2]] },
        { t: '점 40개를 이으면 다각형이 됩니다. 원형 홀이면 ==다각형과 넓이가 같은 원의 지름==을 크기로 씁니다.', at: 'conHalfE', ph: 'poly', view: 'contourTop', pic: 'shapes', data: 'conSize' },
        { t: '블러가 바뀌면 반쯤 밝은 자리도 움직일 수 있습니다. 합성 시험의 두 블러 단계에서 contour의 중앙값은 ==−0.3%와 +0.2%==만 바뀌었습니다.', at: 'conHalfE', ph: 'blur', pic: 'blurSteps', pb: 0, data: 'conSize' }
      ],
      terms: [['윤곽선', '밝기가 홀 안의 값과 배경 값의 한가운데인 점들을 이은 선.']],
      more: ['홀이 어두운 값보다 잡음 기준의 3.5배 이상 밝아야 하고, 선의 94% 이상에서 경계를 찾아야 유효합니다. 못 찾은 선은 이웃 선에서 채웁니다.', '어두운 값은 바깥쪽 표본의 16번째 백분위, 밝은 값은 안쪽 표본의 96번째 백분위입니다.', '정사각형 홀은 √넓이를, 타원은 긴 축의 길이를 씁니다.'],
      src: ['sites', 'est', 'metro', 'readme']
    },
    // ---------------------------------------------------------------
    {
      id: 'pooled', short: 'pooled', group: '일곱 가지 방법', place: 'pooled',
      name: 'pooled는 픽셀마다 홀이 차지한 몫을 더해 면적을 구합니다',
      brief: '경계선을 그리지 않고 면적을 바로 세는 방법입니다. 홀 하나를 둘러싼 작은 창 안의 픽셀만 씁니다.',
      note: '철제 틀이 창이고, 막대 위 보라색 기둥의 높이가 그 픽셀의 몫입니다. 픽셀 값과 면적 표시는 예시입니다.',
      io: ['통과한 타일과 seed', '평균 면적에서 구한 크기(px)'],
      dir: 'pooled', ph: 'window', emph: 'pooled', view: 'pooledView',
      beats: [
        { t: '**pooled**는 seed를 둘러싼 작은 창 안의 픽셀만 봅니다. 창의 크기는 pitch에서 정해지며 ==pitch가 6.77 px이면 5 × 5 px==입니다.', at: 'poolWinE', side: 'e' },
        { t: '밝은 값은 가운데 3 × 3 px 중 두 번째로 밝은 값이고, 어두운 값은 ==창 테두리 16개 점의 중앙값==입니다.', at: 'poolCoreE', ph: 'levels', view: 'pooledTop' },
        { t: '픽셀마다 밝기로 홀이 차지한 몫인 **점유율**을 0에서 1 사이로 정합니다. ==몫을 모두 더한 값이 홀의 면적==입니다.', at: 'poolCapsE', ph: 'weights', side: 'e', pic: 'ramp', data: 'poolArea' },
        { t: '이 타일처럼 pitch가 6.77 px이면 창의 테두리가 홀의 흐린 가장자리에 걸립니다. 그래서 ==모든 홀이 무효가 되어 값이 나오지 않습니다==.', at: 'poolBorderE', ph: 'fail', view: 'pooledTop', pic: 'densePitch', deep: 'dense' }
      ],
      terms: [['점유율', '픽셀 하나에서 홀이 차지한 몫. 밝기가 어두운 값 + 28%에서 0, + 72%에서 1입니다.']],
      more: ['어두운 값보다 잡음의 3.5배 이상 밝지 않거나, 가운데 픽셀 두 개가 포화했거나, 면적이 2 px 미만이거나, 테두리에 걸린 몫이 면적의 3.5%를 넘으면 그 홀은 버립니다.', '타일 값은 기대한 홀의 70% 이상이 있고 65% 이상이 유효할 때만 냅니다.', '크기는 평균 면적에서 구합니다. 원은 2√(A/π), 정사각형은 √A입니다.'],
      src: ['pooled', 'readme']
    },
    // ---------------------------------------------------------------
    {
      id: 'fit', short: 'model', group: '일곱 가지 방법', place: 'fit',
      name: 'model과 differential은 블러를 넣은 홀 모양을 맞춰 봅니다',
      brief: '홀 하나가 광학계를 거쳐 흐려진 모습을 계산해 실제 픽셀과 비교하는 방법입니다. 두 방법은 같은 템플릿을 쓰고 고치는 횟수만 다릅니다.',
      note: '보라색 그물이 템플릿이고, 분홍 바늘은 템플릿과 픽셀의 차이입니다. 주황색 종 모양은 시도하는 블러들이고 보라색 고리는 템플릿 크기들입니다. 수치는 예시입니다.',
      io: ['통과한 타일, seed, contour의 크기', '홀마다 크기(px)의 타일 평균, 페이지의 블러'],
      dir: 'fit', ph: 'lower', emph: 'fit', view: 'fitView',
      beats: [
        { t: '**model**과 **differential**은 홀마다 ==흐려진 홀의 모양을 계산한 템플릿==을 내려 실제 픽셀과 겹쳐 봅니다.', at: 'tmplFitE', view: 'fitClose' },
        { t: '템플릿은 홀을 5배 촘촘한 격자에 크기 9가지로 그린 뒤 **가우시안** 블러와 픽셀 크기만큼 흐려 만듭니다. 크기는 ==contour 크기의 0.48~1.72배==입니다.', at: 'libE', ph: 'library', view: 'fitLib', pic: 'libBlur' },
        { t: '가까운 이웃 홀 여덟 개의 템플릿도 함께 놓습니다. ==이웃에서 번져 온 빛을 고정된 값으로 빼 주려는== 것입니다.', at: 'nbE', ph: 'neigh', view: 'fitTop' },
        { t: '블러는 미리 주지 않습니다. 페이지마다 ==블러 여섯 가지로 맞춰 보고 RMSE가 가장 작은 것==을 그 페이지의 블러로 씁니다.', at: 'bellE', ph: 'blur', view: 'fitLib', pic: 'rmseBlur', deep: 'blur' },
        { t: 'model은 배경, 밝기 배율, 위치, 폭을 ==여섯 번 고쳐 가며== 맞춥니다. 고칠 때마다 템플릿과 픽셀의 차이가 줄어듭니다.', at: 'tmplFitE', ph: 'model', data: 'fitStep' },
        { t: 'differential은 contour 크기에서 출발해 ==한 번만 선형으로 고칩니다==. 빠르지만 출발점이 멀면 맞지 않습니다.', at: 'carriageE', ph: 'diff', pic: 'stepsCmp', data: 'fitStep' }
      ],
      terms: [['템플릿', '홀 하나가 블러와 픽셀을 거쳐 보이는 모습을 계산한 작은 영상.'], ['가우시안', '종 모양의 분포. 블러를 가우시안으로 보고 그 표준편차를 블러의 크기로 씁니다.'], ['RMSE', '템플릿과 픽셀의 차이를 제곱해 평균한 뒤 제곱근을 취한 값. 작을수록 잘 맞습니다.']],
      more: ['맞춘 결과는 RMSE 0.16 이하, 위치 변화 1.98 px 이내, 폭이 크기 범위의 끝에 붙지 않고 연립방정식이 잘 풀릴 때만 씁니다.', '반복마다 잔차가 잡음의 두 배를 넘는 픽셀은 가중치를 줄입니다.', 'pitch 27 px 이하에서는 CUDA 커널이 페이지의 모든 홀을 한꺼번에 맞춥니다.', '사용자는 블러에 기대는 크기를 그다지 믿지 않습니다(actis-data.md, 2026-11-23).'],
      src: ['sites', 'est', 'metro', 'data']
    },
    // ---------------------------------------------------------------
    {
      id: 'harmonic', short: 'harmonic', group: '일곱 가지 방법', place: 'harmonic',
      name: 'harmonic은 타일 전체의 격자 차수로 크기와 블러를 함께 찾습니다',
      brief: '홀을 하나씩 보지 않고 타일 전체의 주파수를 보는 방법입니다. 블러도 타일마다 스스로 찾습니다.',
      note: '유리판이 주파수 평면(1 단위 = 0.2 cycles/px)이고 막대가 격자 차수의 진폭입니다. 진폭과 곡면은 예시로 계산한 값입니다.',
      io: ['통과한 타일, 이동량', '타일마다 크기(px)와 블러'],
      dir: 'harm', ph: 'spec', emph: 'harm', view: 'harmView',
      beats: [
        { t: '**harmonic**은 타일 전체를 한꺼번에 씁니다. 홀이 주기적으로 놓이면 **스펙트럼**은 ==격자 **차수**의 자리에만 값을 가집니다==.', at: 'specE',
          look: [['타일 T 전체', 'harmPanel', 'e', 'is-gold']] },
        { t: '선별에서 구한 이동량으로 위상을 맞추면 차수마다 ==부호가 있는 진폭==이 됩니다. 원형 홀은 높은 차수에서 음수가 됩니다.', at: 'negE', ph: 'sign', view: 'harmTop', pic: 'jinc' },
        { t: '진폭은 밝기 배율, 홀의 **form factor**, 블러의 **MTF**, 픽셀의 sinc를 곱한 값입니다. ==홀이 크면 0이 되는 자리가 안쪽으로 옵니다==.', at: 'envE', ph: 'env', pic: 'envelope',
          look: [['블러의 MTF', 'mtfE', 'w', 'is-orange']] },
        { t: '폭, 블러, 밝기 배율을 함께 맞추며 출발점 세 개 중 가장 잘 맞는 것을 고릅니다. 그래서 ==타일마다 블러를 스스로 찾습니다==.', at: 'envE', ph: 'fit', data: 'harmD' },
        { t: '잡음보다 충분히 큰 차수가 모자라거나 맞춘 결과가 불안정하면 ==그 타일은 값을 내지 않습니다==. 잡음은 차수 사이의 빈자리에서 잽니다.', at: 'probeE', ph: 'test', view: 'harmTop', deep: 'orders' }
      ],
      terms: [['스펙트럼', '영상을 주파수 성분으로 나눈 것.'], ['차수', '격자의 주기에서 나오는 주파수 자리. 두 격자 벡터의 정수 조합입니다.'], ['form factor', '홀 하나의 모양이 차수마다 주는 진폭. 원형 홀은 2J₁(z)/z입니다.'], ['MTF', '광학계가 주파수마다 대비를 얼마나 남기는지. 여기서는 가우시안 블러의 MTF를 씁니다.']],
      more: ['차수는 두 주파수 성분이 모두 0.445 cycles/px보다 작은 것만 씁니다.', 'form factor는 원과 타원이 2J₁(z)/z, 정사각형이 sinc·sinc입니다.', '출발점은 폭이 pitch의 0.23, 0.46, 0.74배인 세 가지입니다.'],
      src: ['harm', 'tiles', 'metro', 'readme']
    },
    // ---------------------------------------------------------------
    {
      id: 'bins', short: 'bin', group: 'bin에서 지도로', place: 'bins',
      name: '타일 값을 100 µm bin마다 평균하고 튀는 타일은 뺍니다',
      brief: '타일 값은 많고 흩어져 있습니다. 이 장은 지도의 한 칸이 될 값을 만드는 규칙과 그 값을 쓰는 파일입니다.',
      note: '판 위 기둥의 높이는 지어낸 예시 값입니다. 판은 20행만 그렸고 실제 segment에는 수백 행이 있습니다.',
      io: ['타일마다 방법별 값', 'segment마다 npz 파일 하나, 스캔마다 stripes.json'],
      dir: 'bins', ph: 'grid', emph: 'bins', view: 'binsView',
      beats: [
        { t: '방법마다 segment의 타일 값을 ==타일이 있던 자리 그대로== 늘어놓습니다. 선별에서 떨어진 타일은 빈칸입니다.', at: 'binsE' },
        { t: '**bin**은 stripe를 따라 ==타일 10줄(100 µm)==이고, 가로로는 stripe 폭 전체입니다. 21 nm에서는 그 폭에 타일이 11개 들어갑니다.', at: 'binFrameE', ph: 'frame', view: 'binsTop' },
        { t: 'bin 안에서 평균과 **표준편차**를 한 번 구하고 ==1.5 σ보다 먼 타일은 뺍니다==. 타일 X가 그런 경우입니다.', at: 'tileXE', ph: 'reject', view: 'binsClose', side: 'e', pic: 'sigmaBound',
          look: [['타일 X', 'tileXE', 'n', 'is-bad', 0.8]] },
        { t: '남은 타일의 평균이 bin의 값입니다. 빼는 판단은 ==방법마다 그 방법의 값으로 따로== 합니다.', at: 'binBlockE', ph: 'mean', data: 'binMean' },
        { t: 'segment마다 bin 값과 타일 값을 npz 파일 하나에 씁니다. ==타일 값이 남아 있어서== 스캔을 다시 읽지 않고도 bin을 새로 묶을 수 있습니다.', at: 'outE', ph: 'files', view: 'binsFiles', deep: 'runs' }
      ],
      terms: [['표준편차', '값들이 평균에서 흩어진 정도. σ로 씁니다.']],
      more: ['--bin-y-um, --bin-x-um으로 bin 크기를, --reject-sigma로 문턱을 바꾸고 --no-reject로 빼지 않을 수 있습니다.', '타일이 n개면 어느 타일도 평균에서 (n − 1)/√n σ보다 멀 수 없습니다. 4개면 1.5이므로 그때는 하나도 빠지지 않습니다.', 'stripes.json(형식 actis-stripes-2)에는 설정, 픽셀 크기와 그 출처, 기준 타일에서 방법마다 잰 값, segment 목록이 들어갑니다.'],
      src: ['stripes', 'readme']
    },
    // ---------------------------------------------------------------
    {
      id: 'recap', short: '정리', group: 'bin에서 지도로', place: null,
      name: '일곱 방법은 같은 타일에서 서로 다른 것을 잽니다',
      brief: '같은 타일 T를 일곱 방법이 어떻게 다르게 읽었는지 모아 보고, 지도까지 남은 단계를 정리합니다.',
      note: '시간은 합성 페이지로 잰 예입니다. 마스크 위의 지도는 아직 없는 단계를 그린 것입니다.',
      io: null,
      dir: 'recap', ph: 'family', emph: 'bench', view: 'bench',
      beats: [
        { t: '일곱 방법은 세 갈래입니다. 밝기를 더하는 raw와 flux, 경계를 찾는 contour와 pooled, ==블러를 넣은 모델로 크기를 구하는== model, differential, harmonic입니다.', at: 'benchE', pic: 'table7' },
        { t: '일곱 방법은 타일을 한 번 읽어 함께 잽니다. 합성 페이지에서는 ==합친 페이지 한 장에 0.33초==가 걸려 디스크에서 읽는 시간보다 짧았습니다.', at: 'railJ', ph: 'pass', emph: 'path', view: 'all', pic: 'times' },
        { t: '어느 방법이 마스크의 실제 CD를 가장 잘 따르는지는 ==같은 자리를 CD-SEM이나 AFM으로 잰 값과 비교해야== 알 수 있습니다.', at: 'binsE', ph: 'compare', emph: 'bins', view: 'binsView', data: 'methodTab' },
        { t: '지도까지는 세 단계가 남았습니다. ==짝수 stripe 뒤집기, stripe 사이의 어긋남 맞추기, bin을 마스크 위 자리에 놓기==입니다.', at: 'maskE', ph: 'next', emph: 'map', view: 'scanTop', deep: 'mapnext' }
      ],
      terms: [],
      more: ['합성 시험(2026-11, RTX 4060 Ti): 합친 페이지 5,408열 × 2,048행, 80 nm 정사각형 홀, pitch 6.77 px, 타일 하나에 홀 약 4,900개.', 'measure_scans.py는 스캔마다 GPU 하나를 맡겨 여러 스캔을 주말 동안 잴 수 있게 합니다.'],
      src: ['readme', 'data', 'metro']
    }
  ];
