  // =====================================================================
  // deep.js: the deep dives (one level, '2') and the clickable places.
  // =====================================================================
  const DEEP = [
    // from screen, beat 2
    {
      id: 'lattice', short: '홀 격자', label: '기준 페이지에서 홀 격자를 찾는 방법', lv: '2', method: true,
      name: '기준 페이지의 밝은 섬에서 홀 중심과 격자와 모양을 찾습니다',
      brief: '기준 타일을 자르기 전에, 기준 페이지에 홀이 어떤 간격과 모양으로 놓였는지 먼저 알아냅니다. pitch와 홀 모양은 뒤의 모든 방법이 씁니다.',
      note: '이젤 위 기준 페이지의 한 귀퉁이를 확대했습니다. 섬, 중심, 격자 벡터는 합성 영상에서 계산한 예입니다.',
      dir: 'lattice', ph: 'islands', emph: 'screen', view: 'latZoom',
      beats: [
        { t: '기준 페이지를 0.65 px 가우시안으로 살짝 흐린 뒤, 64 px 칸마다 배경과 대비를 정합니다. ==그 자리 대비의 47%보다 밝은 픽셀==이 모여 홀 하나의 섬이 됩니다.', at: 'latE', pic: 'island' },
        { t: '섬의 중심은 최댓값의 절반 이상인 부분의 밝기 가중 중심입니다. 테두리에 닿거나 4 px보다 작거나 ==길이가 폭의 8배 이상인 섬은 버립니다==.', at: 'latE', ph: 'centres' },
        { t: '이웃한 중심 사이 거리의 중앙값이 pitch입니다. 중심들에 ==격자 벡터 두 개를 맞춰== 정사각, 직사각, 엇갈린 배열 등 어떤 격자인지 정합니다.', at: 'latE', ph: 'basis', data: 'latBasis' },
        { t: '홀 모양은 섬의 모멘트로 원, 정사각형, 타원 중 하나를 짐작한 뒤 확인합니다. ==모양을 정하지 못하면== model, differential, harmonic은 크기를 내지 않습니다.', at: 'latE', ph: 'shape', pic: 'shapeMoments' }
      ],
      terms: [['모멘트', '밝기를 무게로 본 분포의 평균과 퍼진 정도. 2차 모멘트에서 축의 길이와 방향을, 4차 성분에서 정사각형인지를 봅니다.']],
      more: ['격자가 일정하지 않은 영역(coherence 0.45 미만)은 버립니다.', '타일이 들어가고 한 변에 pitch가 다섯 개 이상 들어가는 영역만 기준 타일을 냅니다.', '기준 타일에는 기대한 홀의 74% 이상(최소 16개)이 있어야 합니다.'],
      src: ['disc', 'tiles', 'readme']
    },
    // from screen, beat 3
    {
      id: 'shift', short: '이동량', label: '타일의 이동량을 구하는 방법', lv: '2', method: true,
      name: '이동량은 상호상관이 가장 큰 자리이며 pitch만큼의 모호함이 있습니다',
      brief: '기준 타일과 타일을 겹치려면 둘이 얼마나 어긋나 있는지 알아야 합니다. 이 값은 seed의 위치와 harmonic의 위상도 정합니다.',
      note: '선별대 위의 타일은 3.4배 확대한 것이고, 보라색 기준 타일이 움직이는 거리는 예시입니다.',
      dir: 'shiftd', ph: 'corr', emph: 'screen', view: 'screenStand',
      beats: [
        { t: '두 영상의 가장자리를 부드럽게 줄이고 FFT로 **상호상관**을 구합니다. ==상관이 가장 큰 자리==가 이동량이며, 타일 한 변의 4분의 1 안에서 찾습니다.', at: 'tmplE', pic: 'xcorr' },
        { t: '홀 배열은 주기적이므로 pitch 하나만큼 더 옮겨도 거의 똑같이 겹칩니다. 비슷한 peak가 여럿이면 ==0에 가장 가까운 이동량==을 고릅니다.', at: 'tmplE', ph: 'pitch' },
        { t: 'peak와 그 양옆 값에 포물선을 맞춰 ==픽셀보다 작은 이동량==까지 구합니다. 기준 타일은 이웃 픽셀 사이를 보간해 그만큼 옮깁니다.', at: 'tmplE', ph: 'sub', pic: 'parabola' }
      ],
      terms: [['상호상관', '한 영상을 옮겨 가며 다른 영상과 얼마나 닮았는지 잰 값. FFT로 모든 이동량을 한꺼번에 구합니다.'], ['peak', '상호상관에서 값이 둘레보다 높이 솟은 자리.']],
      more: ['찾는 범위는 타일 한 변의 4분의 1과 긴 격자 벡터 중 작은 쪽입니다.', '포물선 보정은 ±0.5 px 안으로 자릅니다.', 'FFT 상호상관으로 영상의 이동량을 픽셀보다 정밀하게 구하는 방법들은 Guizar-Sicairos 등이 비교했습니다(2008).'],
      src: ['tiles', 'guizar']
    },
    // from pooled, beat 4
    {
      id: 'dense', short: '좁은 pitch', label: 'pitch가 좁을 때 pooled가 멈추는 까닭', lv: '2',
      name: '창은 pitch로 정해지므로 홀이 촘촘하면 테두리가 홀의 가장자리에 걸립니다',
      brief: 'pooled가 합성 페이지에서 값을 내지 못한 까닭을 창의 크기와 홀의 흐린 가장자리로 설명합니다.',
      note: '창과 막대는 pooled 받침대의 것을 그대로 썼습니다. 8 px pitch의 모습은 같은 계산을 pitch만 바꿔 그린 예입니다.',
      dir: 'pooled', ph: 'size', emph: 'pooled', view: 'pooledTop',
      beats: [
        { t: '창의 반폭은 (pitch − 1)의 절반을 내린 정수이고 최소 2 px입니다. pitch 6.77 px에서 ==반폭 2, 창은 5 × 5 px==입니다.', at: 'poolWinE', pic: 'winSize' },
        { t: '합성 홀은 지름이 3.81 px이고 창 테두리는 중심에서 2 px이라 홀의 흐린 가장자리에 걸립니다. 테두리 밝기가 고르지 않아 ==잡음이 크게 읽히고, 테두리에 걸린 몫도 3.5%를 넘습니다==.', at: 'poolBorderE', ph: 'edge', view: 'pooledView' },
        { t: 'pitch가 8 px이면 창이 7 × 7 px로 커지고 테두리가 홀에서 멀어집니다. 시험의 8 px pitch에서는 ==pooled가 값을 냈습니다==.', at: 'poolBorderE', ph: 'wide', data: 'poolWin' }
      ],
      terms: [['반폭', '창 가운데 픽셀에서 테두리까지의 픽셀 수. 창 한 변은 2 × 반폭 + 1입니다.']],
      more: ['합성 80 nm 정사각형 홀, pitch 6.77 px에서 타일 128, 238, 476 px 모두 pooled 값이 없었습니다(2026-11).', '테두리 16개 점은 어두운 값을 정하는 데 쓰이므로 홀의 빛이 닿으면 어두운 값도 올라갑니다.'],
      src: ['pooled', 'readme']
    },
    // from fit, beat 4
    {
      id: 'blur', short: '페이지 블러', label: '페이지의 블러를 고르는 방법', lv: '2', method: true,
      name: '블러는 페이지마다 여섯 후보로 맞춰 보고 RMSE로 고릅니다',
      brief: 'model과 differential은 블러를 알아야 크기를 냅니다. 블러는 주어지지 않으므로 페이지의 영상에서 찾습니다.',
      note: '주황색 종 여섯 개가 후보 블러이고 한 칸이 0.2 px입니다. RMSE 막대는 예시 값입니다.',
      dir: 'fit', ph: 'cands', emph: 'fit', view: 'fitLib',
      beats: [
        { t: '후보는 0.45, 0.85, 1.25, 1.75 px의 원형 블러와 가로세로가 다른 두 가지입니다. 통과한 타일마다 ==홀 열 개까지를 골라== 후보마다 세 번씩 맞춥니다.', at: 'bellE', data: 'blurCands' },
        { t: '가장 나은 후보 둘레에서 가로세로를 0.16 px씩 바꿔 네 번 더 맞춥니다. ==다섯 점에 포물선을 맞춰== 꼭짓점을 그 페이지의 블러로 씁니다.', at: 'bellE', ph: 'fine', pic: 'blurVertex' },
        { t: 'RMSE가 비슷한 후보들이 크기를 7% 넘게 다르게 내거나, 블러가 찾는 범위의 끝에 붙으면 ==그 페이지는 model과 differential 값을 내지 않습니다==.', at: 'bellE', ph: 'bad', view: 'fitView', lead: 'tmplFitE' },
        { t: '합성 영상에서 실제 블러를 두 번 키우자 찾은 블러는 처음엔 그대로였고 두 번째에 따라 커졌습니다. model의 중앙값은 ==+0.3%와 −2.8%== 움직였습니다.', at: 'tmplFitE', ph: 'step', view: 'fitView', pic: 'blurSteps', pb: 1 }
      ],
      terms: [['꼭짓점', '포물선에서 값이 가장 작은 자리. 후보 사이의 블러를 이 자리로 정합니다.']],
      more: ['stripe 측정에서는 타일 행 묶음(페이지 하나 분량)마다 블러를 찾고 blur_sigma_px, blur_usable로 남깁니다.', '합친 페이지의 board 네 개가 블러 하나를 함께 쓰는 것은 나중에 확인하기로 했습니다(사용자, 2026-11-25).', '같은 합성 실험에서 differential은 +0.3%와 −2.5%, contour는 −0.3%와 +0.2% 움직였습니다.'],
      src: ['sites', 'est', 'readme', 'data']
    },
    // from harmonic, beat 5
    {
      id: 'orders', short: '차수 검사', label: 'harmonic이 타일을 믿는 조건', lv: '2',
      name: 'harmonic은 잡음보다 큰 차수가 충분할 때만 크기를 냅니다',
      brief: 'harmonic이 타일 값을 내기 전에 확인하는 것들입니다. 차수가 모자라면 크기와 블러를 함께 정할 수 없습니다.',
      note: '유리판과 막대는 harmonic 받침대의 것입니다. 금색이 기본 차수, 민트색 고리가 1.8/pitch 반지름입니다.',
      dir: 'harm', ph: 'fund', emph: 'harm', view: 'harmTop',
      beats: [
        { t: '먼저 서로 독립인 **기본 차수** 두 개가 잡음의 5배보다 커야 합니다. 그래야 ==격자가 타일 안에 실제로 있다==고 봅니다.', at: 'specE' },
        { t: '좋은 차수가 다섯 개 이상이고 그중 하나가 ==1.8/pitch 바깥까지== 닿아야 합니다. 높은 차수가 있어야 크기와 블러가 갈립니다.', at: 'ringE', ph: 'good', pic: 'orderReach' },
        { t: 'GPU는 페이지의 모든 타일에서 출발점 세 개를 각각 스레드 하나로 맞춥니다. 시험에서 ==CPU 계산과 같은 타일, 같은 크기==를 냈습니다.', at: 'envE', ph: 'gpu', view: 'harmView', data: 'harmStarts' }
      ],
      terms: [['기본 차수', '격자 벡터 하나에 해당하는 가장 낮은 차수. 독립인 것이 두 개 있습니다.']],
      more: ['그 밖에 차수들의 공통 위치 어긋남이 pitch의 0.35 이내, 조건수 10⁴ 이하, 크기 민감도 7 이상, 잔차 RMS 0.095 이하여야 합니다.', '여러 차수의 진폭으로 CD를 재는 생각은 NIST의 광학 CD 연구에도 있습니다.'],
      src: ['harm', 'tiles', 'readme', 'nist']
    },
    // from bins, beat 5
    {
      id: 'runs', short: '무인 측정', label: '오래 걸리는 측정을 멈추지 않게 하는 장치', lv: '2',
      name: '실패는 그 묶음과 그 segment에서 멈추고, 측정은 다시 이어집니다',
      brief: 'segment 하나에 몇 분, 스캔 하나에 몇 시간이 걸립니다. 그동안 생긴 오류가 측정 전체를 멈추지 않게 하는 규칙입니다.',
      note: '빨간 행은 오류가 난 묶음, 민트 행은 방법을 하나씩 다시 잰 묶음입니다. 행과 묶음의 크기는 예시입니다.',
      dir: 'bins', ph: 'batch', emph: 'bins', view: 'binsTop',
      beats: [
        { t: '한 방법이 오류를 내면 그 타일 행 묶음에서 ==그 방법의 값만 잃습니다==. 그 묶음은 방법을 하나씩 다시 잽니다.', at: 'binFrameE' },
        { t: '같은 명령을 다시 실행하면 멈춘 곳에서 이어집니다. ==npz가 다 쓰인 segment는 건너뛰고== 나머지만 잽니다.', at: 'outE', ph: 'resume', view: 'binsFiles' },
        { t: 'measure_scans.py는 스캔마다 가운데 segment에서 ==30페이지 시험을 먼저 돌려== 픽셀 크기, 통과한 타일, seam, 방법별 값, 속도를 보여 줍니다.', at: 'binFrameE', ph: 'trial', view: 'binsView' },
        { t: '그다음 스캔마다 GPU 하나를 맡기고 segment마다 새 프로세스를 띄웁니다. 30분 동안 진행이 없으면 ==멈춘 것으로 보고== 마지막에 한 번 더 시도합니다.', at: 'outE', ph: 'super', view: 'binsFiles', pic: 'supervisor' }
      ],
      terms: [['묶음', '한 번에 GPU로 재는 타일 행들. 대개 합친 페이지 하나 분량입니다.']],
      more: ['실패한 segment는 이유를 남기고 넘어갑니다. GPU가 더 이상 동작하지 않으면 멈춥니다.', '연속 세 번 실패하면 segment마다 10분씩 기다리고, 기록 없이 끝난 프로세스가 다섯 번 이어지면 멈춥니다.', '워크스테이션에는 GPU가 네 개 있고, 주말 동안 스캔 하나에 GPU 하나를 쓸 계획입니다(2026-11-27).'],
      src: ['stripes', 'scans', 'readme', 'data']
    },
    // from recap, beat 4
    {
      id: 'mapnext', short: '지도까지', label: 'bin 값을 지도로 놓는 데 남은 일', lv: '2',
      name: '짝수 stripe를 뒤집고 어긋남을 맞춰야 bin이 마스크 위에 놓입니다',
      brief: '지금의 출력은 stripe마다 저장된 방향 그대로의 bin 값입니다. 지도를 그리려면 무엇을 더 해야 하는지 정리합니다.',
      note: '마스크 위의 stripe와 지도는 개념도이며, 어긋남의 크기는 지어낸 것입니다.',
      dir: 'recap', ph: 'flip', emph: 'map', view: 'scanTop',
      beats: [
        { t: '짝수 stripe는 아래에서 위로 훑어 뒤집힌 채 저장됩니다. 그 bin 값은 ==행 순서를 거꾸로 해야== 마스크의 방향과 맞습니다.', at: 's2E', pic: 'orient' },
        { t: '이웃한 stripe는 같은 높이에서 시작하지 않습니다. header.xml에 적힌 어긋남이 ==충분히 정확한지는 아직 모르므로==, 영상에서 맞춰야 할 수 있습니다.', at: 's2E', ph: 'offset', data: 'stripeOffset' },
        { t: '--edge-strips로 남긴 페이지 양끝 32열은 ==이웃 stripe와 겹치는 영역==이므로, 그 어긋남을 영상에서 구하는 데 쓸 수 있습니다.', at: 'maskE', ph: 'place', view: 'scanMask', pic: 'edgeStrips' }
      ],
      terms: [],
      more: ['짝수 stripe에서는 segment 1이 마스크의 아래쪽에 있습니다.', '양끝 32열은 1,500페이지 segment 하나에 188 MB로, 읽은 양의 1.1%입니다.', '하나의 기준 페이지가 뒤집힌 짝수 stripe에서도 홀수 stripe만큼 잘 맞는지는 아직 확인하지 않았습니다.'],
      src: ['data', 'readme', 'stripes']
    }
  ];

  const PARTS = [
    ['scan', '스캔', 'stripe와 board, 마스크', 'scan'],
    ['merge', '합치기', 'board 합치기 쟁반', 'merge'],
    ['tiles', '타일', '긴 영상과 타일 격자', 'tiles'],
    ['screen', '선별', '기준 페이지와 선별대', 'screen'],
    ['raw', 'raw', 'raw 받침대', 'raw'],
    ['flux', 'flux', 'flux 받침대', 'flux'],
    ['contour', 'contour', 'contour 받침대', 'contour'],
    ['pooled', 'pooled', 'pooled 받침대', 'pooled'],
    ['fit', 'model', 'model과 differential 받침대', 'fit'],
    ['harmonic', 'harmonic', 'harmonic 받침대', 'harmonic'],
    ['bins', 'bin', 'bin 판과 출력 파일', 'bins']
  ];
