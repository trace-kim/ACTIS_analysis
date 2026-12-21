"""Numbers and figures of docs/truth-map-intro-ko.html.

    python docs/truth_map_intro.py                  prints the 3 x 3 example and the simulation numbers
    python docs/truth_map_intro.py --figures DIR    also writes fig1.png, fig2.png, fig3.png into DIR

pair_map below is the code printed in section 7 of the page. The maps are
simulated here; no measured data is used. Numpy, and matplotlib for the figures.
"""

import argparse
from pathlib import Path

import numpy as np


def pair_map(A, B, rounds=20, cut=4.0):
    """A: 0° 스캔, B: 90° 스캔(되돌려서 같은 격자에 놓은 것). 값이 없는 셀은 NaN."""
    D = A - B  # 1단계: 참값 T가 빠진다
    for _ in range(2):  # 두 번째는 이상값을 뺀 D로 한 번 더
        b = np.zeros(D.shape[0])
        for _ in range(rounds):  # 2, 3단계를 되풀이한다
            a = np.nanmedian(D + b[:, None], axis=0)  # 2단계: 열마다 a(c)
            b = np.nanmedian(a[None, :] - D, axis=1)  # 3단계: 행마다 b(r)
        d = D - a[None, :] + b[:, None]  # A' - B': 노이즈만 남아야 한다
        middle = np.nanmedian(d)
        sd = 1.4826 * np.nanmedian(np.abs(d - middle))
        D = np.where(np.abs(d - middle) > cut * sd, np.nan, D)
    F = (A - a[None, :] + B - b[:, None]) / 2  # 4단계
    F[np.isnan(D)] = np.nan
    return F - np.nanmedian(F), a, b


# --- The 3 x 3 example of section 3 -----------------------------------------------------------

T3 = np.array([[1, 2, 3], [2, 6, 4], [3, 4, 5]], float)
a3 = np.array([2.0, 0.0, 1.0])  # 0° scan: one offset per column
b3 = np.array([3.0, 0.0, -2.0])  # 90° scan: one offset per row


def show(name, X):
    print(f"  {name}")
    for row in np.atleast_2d(X):
        print("    " + "  ".join(f"{v:5g}" for v in row))


def example():
    A = T3 + a3[None, :]
    B = T3 + b3[:, None]
    D = A - B
    print("Section 3: the 3 x 3 example")
    for name, X in (("T", T3), ("A = T + a(c)", A), ("B = T + b(r)", B), ("D = A - B", D)):
        show(name, X)
    a = np.median(D, axis=0)
    show("step 2: column medians of D", a)
    show("step 3: a(c) - D", a[None, :] - D)
    b = np.median(a[None, :] - D, axis=1)
    show("step 3: row medians", b)
    show("step 4: A - a(c)", A - a[None, :])
    show("step 4: B - b(r)", B - b[:, None])
    F, fa, fb = pair_map(A, B)
    show("pair_map F", F)
    show("T - median(T)", T3 - np.median(T3))
    print(f"  pair_map gives T - median(T): {np.array_equal(F, T3 - np.median(T3))}")

    print("\nSection 4: b larger by 2 everywhere, b = (5, 2, 0)")
    B2 = T3 + (b3 + 2)[:, None]
    D2 = A - B2
    a = np.median(D2, axis=0)
    b = np.median(a[None, :] - D2, axis=1)
    show("step 2", a)
    show("step 3", b)
    show("A - a(c)", A - a[None, :])
    show("B - b(r)", B2 - b[:, None])


# --- The simulated pair of the figures --------------------------------------------------------

SIDE = 120  # cells per side
STRIPE = 10  # cells per stripe
OFFSET_SD = 0.8  # SD of the stripe offsets
NOISE = 0.2  # SD of the noise of one cell


def blob(x, y, x0, y0, width):
    return np.exp(-((x - x0) ** 2 + (y - y0) ** 2) / (2 * width**2))


def smooth_noise(rng, cells):
    """A random pattern that changes over about `cells` cells. Mean 0, SD 1."""
    k = np.fft.fftfreq(SIDE)
    keep = np.exp(-2 * (np.pi * cells) ** 2 * (k[:, None] ** 2 + k[None, :] ** 2))
    f = np.fft.ifft2(np.fft.fft2(rng.standard_normal((SIDE, SIDE))) * keep).real
    return (f - f.mean()) / f.std()


def simulate(seed=3):
    rng = np.random.default_rng(seed)
    y, x = np.mgrid[0:SIDE, 0:SIDE] / SIDE
    T = 1.3 * blob(x, y, 0.28, 0.30, 0.13) - 1.1 * blob(x, y, 0.70, 0.68, 0.12)
    T += 1.4 * (0.5 - x) + 0.15 * smooth_noise(rng, 4)
    a = np.repeat(OFFSET_SD * rng.standard_normal(SIDE // STRIPE), STRIPE)  # one per 0° stripe
    b = np.repeat(OFFSET_SD * rng.standard_normal(SIDE // STRIPE), STRIPE)  # one per 90° stripe
    A = T + a[None, :] + NOISE * rng.standard_normal((SIDE, SIDE))
    B = T + b[:, None] + NOISE * rng.standard_normal((SIDE, SIDE))
    stripe_median = np.repeat(np.median(A.reshape(SIDE, -1, STRIPE), axis=(0, 2)), STRIPE)
    F, fa, fb = pair_map(A, B)
    return dict(T=T - np.median(T), A=A - np.median(A), B=B - np.median(B),
                P=A - stripe_median[None, :], D=A - B, F=F, a=a, b=b, fa=fa, fb=fb)  # fmt: skip


def numbers(s):
    error = s["F"] - s["T"]
    print(f"\nSimulation: {SIDE} x {SIDE} cells, stripes {STRIPE} cells wide, offset SD {OFFSET_SD}, noise SD {NOISE}")
    print(f"  SD of the true map: {s['T'].std():.3f}")
    print(f"  cells left out by the cut: {int(np.isnan(s['F']).sum())}")
    print(f"  SD of F - T (both with median 0): {np.nanstd(error):.3f}; noise / sqrt(2) = {NOISE / np.sqrt(2):.3f}")
    print(f"  largest |F - T|: {np.nanmax(np.abs(error - np.nanmedian(error))):.3f}")
    fitted_a = s["fa"] - np.median(s["fa"] - s["a"])
    print(f"  SD of fitted a(c) minus true a(c): {(fitted_a - s['a']).std():.4f}")
    gap = s["T"][:, :60].mean() - s["T"][:, 60:].mean()
    gap_p = s["P"][:, :60].mean() - s["P"][:, 60:].mean()
    gap_f = np.nanmean(s["F"][:, :60]) - np.nanmean(s["F"][:, 60:])
    print(f"  left half minus right half: true {gap:.2f}, median-subtracted 0° scan {gap_p:.2f}, F {gap_f:.2f}")


def figures(s, folder):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap

    plt.rcParams.update({"font.family": ["Malgun Gothic", "DejaVu Sans"], "axes.unicode_minus": True, "font.size": 12})
    cmap = LinearSegmentedColormap.from_list("bwr", ["#0f4a96", "#6aabf1", "#efefef", "#f08a8a", "#a8201f"])
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)

    def panel_row(panels, name, rows=1):
        columns = len(panels) // rows
        fig, axes = plt.subplots(rows, columns, figsize=(3.1 * columns + 0.7, 3.55 * rows), dpi=150)
        for ax, (title, X) in zip(np.ravel(axes), panels):
            image = ax.imshow(X, cmap=cmap, vmin=-2.5, vmax=2.5, interpolation="nearest")
            ax.set_title(title, fontsize=12.5, pad=7)
            ax.set_xticks([])
            ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_color("#9a9a9a")
        top = 1 - 0.42 / (3.55 * rows)
        fig.subplots_adjust(left=0.01, right=0.9, top=top, bottom=0.1 / rows, wspace=0.08, hspace=0.16)
        bar = fig.add_axes([0.915, 0.15, 0.013, 0.65])
        fig.colorbar(image, cax=bar, ticks=[-2, -1, 0, 1, 2])
        bar.tick_params(labelsize=10.5)
        fig.savefig(folder / name, facecolor="white")
        plt.close(fig)

    panel_row([("참값 맵", s["T"]), ("0° 스캔", s["A"]), ("0° 스캔 − stripe별 median", s["P"])], "fig1.png")
    panel_row([("0° 스캔  A", s["A"]), ("90° 스캔, 되돌린 것  B", s["B"])], "fig2.png")
    panel_row([("D = A − B", s["D"]), ("결과  F", s["F"]), ("참값 맵", s["T"]), ("F − 참값", s["F"] - s["T"])], "fig3.png", rows=2)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--figures", metavar="DIR", help="write the figures into DIR")
    args = parser.parse_args()
    example()
    s = simulate()
    numbers(s)
    if args.figures:
        figures(s, args.figures)


if __name__ == "__main__":
    main()
