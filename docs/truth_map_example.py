"""0°/90° 스캔 쌍으로 참값 지도를 구하는 계산.

docs/truth-map-ko.html 의 절차를 그대로 옮긴 코드다. numpy만 쓴다.

    python docs/truth_map_example.py

를 실행하면 문서에 나오는 숫자(3 x 3 예제와 모의 데이터)가 출력된다.

지도는 2차원 배열이고 [y, x] = [행, 열]로 읽는다. 값이 없는 칸은 NaN이다.
stripe 번호 배열은 지도와 같은 모양의 정수 배열이고(0부터 센다), stripe가 없는 칸은 -1이다.
"""

import numpy as np


# ---------------------------------------------------------------- 계산

def robust_sd(values):
    """이상값의 영향을 거의 받지 않는 표준편차: 1.4826 x median(|v - median(v)|)."""
    v = np.asarray(values, dtype=float)
    v = v[np.isfinite(v)]
    return 1.4826 * np.median(np.abs(v - np.median(v)))


def shift_map(M, dx, dy, fill=np.nan):
    """지도를 옮긴다. 결과의 [y, x] 칸 = 원래 지도의 [y + dy, x + dx] 칸. 지도 밖에서 온 칸은 fill."""
    h, w = M.shape
    out = np.full(M.shape, fill, dtype=M.dtype)
    y0, y1 = max(0, -dy), min(h, h - dy)
    x0, x1 = max(0, -dx), min(w, w - dx)
    out[y0:y1, x0:x1] = M[y0 + dy:y1 + dy, x0 + dx:x1 + dx]
    return out


def stripe_offsets(D, sa, sb, max_rounds=20, tol=1e-3):
    """차이 지도 D = A - B 에서 stripe offset을 구한다 (5.2절).

    sa, sb: 칸마다 0° 스캔 / 90° 스캔의 stripe 번호.
    반환: c[i] (0° stripe의 offset), d[j] (90° stripe의 offset),
          r = D - c[i] + d[j] (남은 차이, 식 (9)), 회마다 가장 크게 고친 양.
    """
    r = np.array(D, dtype=float).ravel()
    sa, sb = sa.ravel(), sb.ravel()
    ok = np.isfinite(r) & (sa >= 0) & (sb >= 0)
    cells_a = [np.flatnonzero(ok & (sa == i)) for i in range(sa.max() + 1)]
    cells_b = [np.flatnonzero(ok & (sb == j)) for j in range(sb.max() + 1)]
    c = np.array([0.0 if cells.size else np.nan for cells in cells_a])
    d = np.array([0.0 if cells.size else np.nan for cells in cells_b])
    steps = []
    for _ in range(max_rounds):
        step = 0.0
        for i, cells in enumerate(cells_a):          # 0° stripe마다 (첫 회가 식 (7))
            if cells.size:
                u = np.median(r[cells])
                c[i] += u
                r[cells] -= u
                step = max(step, abs(u))
        for j, cells in enumerate(cells_b):          # 90° stripe마다 (첫 회가 식 (8))
            if cells.size:
                v = np.median(r[cells])
                d[j] -= v
                r[cells] -= v
                step = max(step, abs(v))
        steps.append(step)
        if step < tol * robust_sd(r[ok]):
            break
    r[~ok] = np.nan
    return c, d, r.reshape(np.shape(D)), steps


def take(offsets, stripe):
    """칸마다 그 칸이 속한 stripe의 offset. stripe가 없는 칸은 NaN."""
    return np.where(stripe >= 0, offsets[np.maximum(stripe, 0)], np.nan)


def pair_map(A, B, sa, sb, cut=4.0):
    """쌍 하나의 지도 (5장). A, B는 같은 격자에 놓인 0° 스캔과 90° 스캔."""
    c, d, r, steps = stripe_offsets(A - B, sa, sb)
    A1 = A - take(c, sa)                             # 식 (10)
    B1 = B - take(d, sb)
    sd_r = robust_sd(r)
    bad = np.abs(r) > cut * sd_r                     # 두 스캔이 서로 맞지 않는 칸 (5.4절)
    P = 0.5 * (A1 + B1)                              # 식 (11)
    P[bad] = np.nan
    level = np.nanmedian(P)
    P = P - level                                    # 식 (12)
    return dict(P=P, c=c, d=d, r=r, sd_r=sd_r, bad=bad, steps=steps, A1=A1 - level, B1=B1 - level)


def find_shift(A, B, sa=None, sb=None, reach=5):
    """B를 A 위에 놓는 이동량 (6장). 남은 차이의 SD가 가장 작은 (dx, dy)를 고른다.

    stripe 번호를 주면 stripe offset을 없앤 뒤의 r로, 주지 않으면 A - B 그대로 비교한다.
    반환: (dx, dy), 이동량마다의 SD 표 [dy + reach, dx + reach].
    """
    table = np.full((2 * reach + 1, 2 * reach + 1), np.nan)
    for dy in range(-reach, reach + 1):
        for dx in range(-reach, reach + 1):
            D = A - shift_map(B, dx, dy)
            if sa is not None:
                D = stripe_offsets(D, sa, shift_map(sb, dx, dy, fill=-1), max_rounds=3)[2]
            table[dy + reach, dx + reach] = robust_sd(D)
    iy, ix = np.unravel_index(np.argmin(table), table.shape)
    return (int(ix) - reach, int(iy) - reach), table


def combine(maps):
    """같은 격자에 놓인 쌍 지도들 -> 참값 지도 T, 칸별 표준편차 s, 반복성 (7장)."""
    stack = np.array(maps, dtype=float)
    common = np.isfinite(stack).all(axis=0)          # 모든 쌍 지도에 값이 있는 칸
    for P in stack:
        P -= np.median(P[common])                    # 같은 칸들에서 중앙값을 0으로 맞춘다
    count = np.isfinite(stack).sum(axis=0)
    T = np.where(count >= 2, np.nansum(stack, axis=0) / np.maximum(count, 1), np.nan)   # 식 (16)
    s = np.where(common, np.std(stack, axis=0, ddof=1), np.nan)                         # 식 (17)
    repeatability = np.sqrt(np.nanmean(s ** 2))                                         # 식 (18)
    return T, s, repeatability, stack


def stripe_medians(M, stripe):
    """지도 M의 stripe별 중앙값."""
    out = np.full(stripe.max() + 1, np.nan)
    for i in range(out.size):
        v = M[(stripe == i) & np.isfinite(M)]
        if v.size:
            out[i] = np.median(v)
    return out


def rms_apart(M, reference):
    """두 지도의 차이(RMS). 지도 전체에 더해진 상수는 비교하지 않으므로 차이의 중앙값을 먼저 뺀다."""
    diff = (M - reference)[np.isfinite(M - reference)]
    return np.sqrt(np.mean((diff - np.median(diff)) ** 2))


# ---------------------------------------------------------------- 3 x 3 예제

def example_3x3():
    m = np.array([[2, 5, 9], [4, 6, 7], [1, 8, 6]], dtype=float)     # 마스크
    a = np.array([3, -2, 1], dtype=float)                           # 0° stripe offset
    b = np.array([1, 3, -2], dtype=float)                           # 90° stripe offset
    sa = np.tile(np.arange(3), (3, 1))                              # 0° stripe 번호 = 열
    sb = sa.T.copy()                                                # 90° stripe 번호 = 행
    A = m + a[sa]                                                   # 식 (1), 잡음 없음
    B = m + b[sb]                                                   # 식 (4), 잡음 없음
    median_subtracted = A - np.median(A, axis=0)                    # 식 (3)
    pair = pair_map(A, B, sa, sb)
    B_bad = B.copy()
    B_bad[1, 1] += 20                                               # 한 칸이 20만큼 크게 측정된 경우
    pair_bad = pair_map(A, B_bad, sa, sb)
    return dict(m=m, a=a, b=b, sa=sa, sb=sb, A=A, B=B, D=A - B, median_subtracted=median_subtracted,
                pair=pair, B_bad=B_bad, D_bad=A - B_bad, pair_bad=pair_bad)


# ---------------------------------------------------------------- 모의 데이터

def make_mask(size, rs):
    """모의 마스크: 기울기, 오목한 곡면, 국소적으로 크거나 작은 곳 8군데, 칸마다의 작은 변동. 평균 0, 표준편차 1."""
    y, x = np.mgrid[0:size, 0:size] / size - 0.5
    m = 2.0 * x - 1.5 * y + 3.0 * (x ** 2 + y ** 2)
    for _ in range(8):
        cx, cy = rs.uniform(-0.5, 0.5, size=2)
        width, height = rs.uniform(0.05, 0.15), rs.normal()
        m += height * np.exp(-((x - cx) ** 2 + (y - cy) ** 2) / (2 * width ** 2))
    m += 0.25 * rs.normal(size=m.shape)
    return (m - m.mean()) / m.std()


def make_scan(mask, pad, n, width, shift, angle, rs,
              offset_sd=1.0, noise_sd=0.3, bad_rate=0.01, curve=0.0):
    """모의 스캔 하나. 스캔의 [y, x] 칸은 마스크의 [y + shift_y, x + shift_x] 칸을 본다.

    angle 0: stripe가 세로(번호 = x // width). angle 90: stripe가 가로(번호 = y // width).
    curve: 모든 stripe에 똑같이 더하는 곡선의 크기. stripe의 양 끝이 가운데보다 curve만큼 크다 (9장).
    """
    sx, sy = shift
    seen = mask[pad + sy:pad + sy + n, pad + sx:pad + sx + n]
    yy, xx = np.mgrid[0:n, 0:n]
    stripe = (xx if angle == 0 else yy) // width
    along = (yy if angle == 0 else xx) / (n - 1) - 0.5        # stripe를 따라간 위치, -0.5 ~ 0.5
    offsets = offset_sd * rs.normal(size=n // width)
    values = seen + offsets[stripe] + noise_sd * rs.normal(size=seen.shape)
    values += curve * (4 * along ** 2 - 1 / 3)
    bad = rs.uniform(size=seen.shape) < bad_rate
    values[bad] += rs.choice([-1.0, 1.0], size=bad.sum()) * rs.uniform(3, 6, size=bad.sum())
    return dict(values=values, stripe=stripe, offsets=offsets, shift=(sx, sy), angle=angle)


def simulation(seed=7, n=60, width=5, pad=6, noise_sd=0.3, curve=0.0):
    rs = np.random.RandomState(seed)
    mask = make_mask(n + 2 * pad, rs)
    shifts = [(0, 0), (2, -1), (-1, 2), (3, -2), (-2, 1), (1, 3)]     # 스캔 6개의 위치 어긋남(칸)
    scans = [make_scan(mask, pad, n, width, shifts[k], 0 if k < 3 else 90, rs,
                       noise_sd=noise_sd, curve=curve) for k in range(6)]    # 0° 3개, 90° 3개

    pairs = []
    for k in range(3):                                               # 쌍 k: 0° 스캔 k와 90° 스캔 k
        A, B = scans[k], scans[k + 3]
        (dx, dy), table = find_shift(A["values"], B["values"], A["stripe"], B["stripe"])
        B_on_A = shift_map(B["values"], dx, dy)
        sb_on_A = shift_map(B["stripe"], dx, dy, fill=-1)
        pair = pair_map(A["values"], B_on_A, A["stripe"], sb_on_A)
        pair.update(A=A, B=B, shift=(dx, dy), table=table, B_on_A=B_on_A, sb_on_A=sb_on_A,
                    true_shift=(A["shift"][0] - B["shift"][0], A["shift"][1] - B["shift"][1]))
        pairs.append(pair)

    # 쌍 지도 2, 3을 쌍 지도 1의 격자로 옮긴다
    moves = [(0, 0)] + [find_shift(pairs[0]["P"], pairs[k]["P"])[0] for k in (1, 2)]
    T, s, repeatability, stack = combine([shift_map(pairs[k]["P"], *moves[k]) for k in range(3)])

    # 스캔 6개를 쌍 지도 1의 격자에 놓고 참값 지도를 뺀다: 잔차 (8장)
    residuals = []
    for k in range(6):
        move = moves[k % 3]                                          # 쌍 지도를 옮긴 양
        own = (0, 0) if k < 3 else pairs[k % 3]["shift"]             # 90° 스캔은 쌍 안에서 옮긴 양도 더한다
        dx, dy = move[0] + own[0], move[1] + own[1]
        R = shift_map(scans[k]["values"], dx, dy) - T                # 식 (19)
        stripe = shift_map(scans[k]["stripe"], dx, dy, fill=-1)
        residuals.append(dict(R=R, stripe=stripe, medians=stripe_medians(R, stripe)))     # 식 (21)

    truth = mask[pad:pad + n, pad:pad + n]                           # 0° 스캔 1이 본 마스크
    return dict(mask=mask, truth=truth, scans=scans, pairs=pairs, moves=moves, T=T, s=s,
                repeatability=repeatability, stack=stack, residuals=residuals,
                n=n, width=width, noise_sd=noise_sd)


# ---------------------------------------------------------------- 출력

def show(title, M):
    print(title)
    for row in np.asarray(M):
        print("   " + " ".join(f"{v:6g}" for v in row))


def summary(sim):
    """문서에 인용한 모의 데이터의 숫자들."""
    p = sim["pairs"][0]
    A, B, truth, sigma = p["A"], p["B"], sim["truth"], sim["noise_sd"]
    gap_a, gap_b = A["offsets"] - p["c"], B["offsets"] - p["d"]       # 넣은 offset - 구한 offset
    k_a, k_b = np.nanmedian(gap_a), np.nanmedian(gap_b)
    # stripe 중앙값을 뺀 지도(median subtraction)와, 그런 지도 두 개로 만든 쌍 지도 (10장)
    A_subtracted = A["values"] - take(stripe_medians(A["values"], A["stripe"]), A["stripe"])
    B_subtracted = B["values"] - take(stripe_medians(B["values"], B["stripe"]), B["stripe"])
    same = pair_map(A_subtracted, shift_map(B_subtracted, *p["shift"]), A["stripe"], p["sb_on_A"])
    # 잔차의 stripe 중앙값과 넣은 offset의 차이, 스캔 6개의 모든 stripe (8장)
    diff = np.concatenate([res["medians"] - scan["offsets"]
                           for res, scan in zip(sim["residuals"], sim["scans"])])
    diff = diff[np.isfinite(diff)]
    first = sim["scans"][0]["shift"]
    return dict(
        gap_a=gap_a, gap_b=gap_b, k_a=k_a, k_b=k_b,
        gap_rms=np.sqrt(np.nanmean(np.concatenate([gap_a - k_a, gap_b - k_a]) ** 2)),
        rms_scan=rms_apart(A["values"], truth),
        rms_median_subtracted=rms_apart(A_subtracted, truth),
        rms_pair=rms_apart(p["P"], truth),
        rms_noise_only=sigma / np.sqrt(2),
        sd_r=p["sd_r"], blank=int(p["bad"].sum()), cells=int(np.isfinite(p["r"]).sum()),
        put_moves=[(first[0] - sim["scans"][k]["shift"][0], first[1] - sim["scans"][k]["shift"][1])
                   for k in (1, 2)],
        repeatability=sim["repeatability"],
        rms_T=rms_apart(sim["T"], truth), rms_T_noise_only=sigma / np.sqrt(6),
        residual_constant=np.median(diff),
        residual_rms=np.sqrt(np.mean((diff - np.median(diff)) ** 2)),
        same_rms=rms_apart(same["P"], p["P"]),
    )


def main():
    print("=== 3 x 3 예제 ===")
    ex = example_3x3()
    show("마스크 m", ex["m"])
    show("0도 스캔 A", ex["A"])
    show("90도 스캔 B", ex["B"])
    show("A에서 stripe 중앙값을 뺀 것", ex["median_subtracted"])
    show("D = A - B", ex["D"])
    print("c =", ex["pair"]["c"], "  d =", ex["pair"]["d"])
    show("A' = A - c", ex["A"] - ex["pair"]["c"][ex["sa"]])
    show("B' = B - d", ex["B"] - ex["pair"]["d"][ex["sb"]])
    show("쌍 지도 P (중앙값 0)", ex["pair"]["P"])
    show("m - median(m)", ex["m"] - np.median(ex["m"]))
    print("B의 가운데 칸에 20을 더한 경우: c =", ex["pair_bad"]["c"], "  d =", ex["pair_bad"]["d"])
    show("남은 차이 r", ex["pair_bad"]["r"])

    print()
    print("=== 모의 데이터 ===")
    sim = simulation()
    p, n = sim["pairs"][0], summary(sim)
    A, B = p["A"], p["B"]
    for k, q in enumerate(sim["pairs"]):
        print(f"쌍 {k + 1}: 찾은 이동량 {q['shift']}, 넣은 이동량 {q['true_shift']}")
    print("쌍 1, 회마다 가장 크게 고친 양:", " ".join(f"{v:.4f}" for v in p["steps"]))
    print("쌍 1, stripe 번호 / 넣은 a / 구한 c / a - c / 넣은 b / 구한 d / b - d")
    for i in range(A["offsets"].size):
        print(f"   {i + 1:2d} {A['offsets'][i]:7.2f} {p['c'][i]:7.2f} {n['gap_a'][i]:7.2f}"
              f" {B['offsets'][i]:9.2f} {p['d'][i]:7.2f} {n['gap_b'][i]:7.2f}")
    print(f"쌍 1, a - c 의 중앙값 {n['k_a']:.3f}, b - d 의 중앙값 {n['k_b']:.3f}")
    print(f"쌍 1, a - c, b - d 가 그 값에서 벗어난 정도(RMS): {n['gap_rms']:.3f}")
    print("마스크와의 차이(RMS)")
    print(f"   0도 스캔 그대로             {n['rms_scan']:.3f}")
    print(f"   0도 스캔, stripe 중앙값 뺌   {n['rms_median_subtracted']:.3f}")
    print(f"   쌍 지도 P                   {n['rms_pair']:.3f}")
    print(f"   잡음만 남았을 때의 값        {n['rms_noise_only']:.3f}  (sigma / sqrt(2))")
    print(f"쌍 1, SD[r] = {n['sd_r']:.3f}, SD[r] / 2 = {n['sd_r'] / 2:.3f}")
    print(f"쌍 1, 비운 칸: {n['blank']}개 / {n['cells']}개")
    print("쌍 지도 2, 3을 쌍 지도 1에 놓는 이동량:", sim["moves"][1], sim["moves"][2],
          " 넣은 값:", n["put_moves"][0], n["put_moves"][1])
    print(f"반복성 s_rep = {n['repeatability']:.3f},"
          f"  s_rep / sqrt(3) = {n['repeatability'] / np.sqrt(3):.3f}")
    print(f"참값 지도 T와 마스크의 차이(RMS) = {n['rms_T']:.3f}"
          f"  (sigma / sqrt(6) = {n['rms_T_noise_only']:.3f})")
    print(f"잔차의 stripe 중앙값 - 넣은 offset: 공통 상수 {n['residual_constant']:.3f},"
          f" 그 상수를 뺀 뒤의 차이(RMS) {n['residual_rms']:.3f}")
    print(f"stripe 중앙값을 뺀 지도로 만든 쌍 지도와 원래 쌍 지도의 차이(RMS): {n['same_rms']:.4f}")

    q = simulation(curve=0.8)["pairs"][0]                            # 9장: 모든 stripe에 같은 곡선
    print("모든 stripe의 양 끝이 0.8 크게 측정될 때:"
          f" 쌍 지도와 마스크의 차이(RMS) {rms_apart(q['P'], sim['truth']):.3f}, SD[r] = {q['sd_r']:.3f}")


if __name__ == "__main__":
    main()
