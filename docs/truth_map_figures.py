"""The figures of docs/truth-map-method.html, drawn from truth_map_demo.run().

    python docs/truth_map_demo.py --figures DIR

Every figure shows simulated maps only and says so in its lower right corner.
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

import truth_map_method as tm  # noqa: E402
from truth_map_demo import BIN, OFFSETS, REACH, SIDE, STRIPE, centred  # noqa: E402

INK, INK_2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
BLUE, ORANGE = "#257de0", "#f47230"
# Signed values: blue below zero, red above, neutral grey at zero.
SIGNED = LinearSegmentedColormap.from_list(
    "signed", ["#0e3d7e", "#257de0", "#9dc8f7", "#efefef", "#f6a7a8", "#ec4647", "#8a1a1b"]
)
# Sizes: one hue, darker for more.
SIZE = LinearSegmentedColormap.from_list(
    "size", ["#eaf3fe", "#b6d5f8", "#6aabf1", "#257de0", "#1757ac", "#0e3d7e"]
)
for cmap in (SIGNED, SIZE):
    cmap.set_bad("#ffffff")

WORDS = {
    "en": {
        "font": ["Segoe UI", "DejaVu Sans"],
        "simulated": "simulated data",
        "column": "column c (cell)",
        "row": "row r (cell)",
        "true": "T − median: true map",
        "A": "A − median: 0° scan",
        "B": "B − median: 90° scan, turned back and placed",
        "D": "D = A − B (median removed)",
        "right": "shift to the right (cells)",
        "down": "shift down (cells)",
        "sd_d": "$s_d$",
        "sd_all": "$s_d$ for every shift",
        "cut_right": "along the shift to the right, at the best shift down",
        "cut_down": "along the shift down, at the best shift to the right",
        "best": "smallest $s_d$:\ndown {0}, right {1}",
        "shift": "shift (cells)",
        "a": "constant a(c) of column c, 0° scan (median removed)",
        "b": "constant b(r) of row r, 90° scan (median removed)",
        "colno": "column c",
        "rowno": "row r",
        "planted": "used to make the scan",
        "fitted": "fitted",
        "truth_cell": "T − median, per cell",
        "F_cell": "F of pair 1, per cell",
        "err_cell": "F − (T − median), per cell",
        "truth_bin": "T − median, per 100 µm bin",
        "F_bin": "F of pair 1, per 100 µm bin",
        "err_bin": "F − (T − median), per 100 µm bin",
        "bin": "100 µm bin",
        "pair": "F of pair {0}",
        "mean": "mean of the three",
        "cell_sd": "SD of the three",
        "residual": "scan {0} ({1}°): residual − median",
        "logged": "value the tool logged for the stripe",
        "stripe_value": "stripe median of the residual",
        "deg0": "0° scans",
        "deg90": "90° scans",
        "line": "fit: slope {0:.2f}",
        "position": "position of the column inside its stripe",
        "offset": "offset (mean removed)",
        "from_residual": "from the residuals",
        "before": "scan 7 − (T − median), per 100 µm bin",
        "after": "the same after the correction",
        "added": "error added along every 0° stripe",
        "map_error": "row median of F − (T − median)",
        "error": "error",
    },
    "ko": {
        "font": ["Malgun Gothic", "Segoe UI", "DejaVu Sans"],  # Korean first: labels with $...$ use the first font only
        "simulated": "시뮬레이션 데이터",
        "column": "열 c (셀)",
        "row": "행 r (셀)",
        "true": "T − median: 참값 맵",
        "A": "A − median: 0° 스캔",
        "B": "B − median: 90° 스캔 (되돌리고 위치를 맞춘 것)",
        "D": "D = A − B (median을 뺀 것)",
        "right": "오른쪽으로 옮긴 셀 수",
        "down": "아래로 옮긴 셀 수",
        "sd_d": "$s_d$",
        "sd_all": "이동마다의 $s_d$",
        "cut_right": "오른쪽 이동만 바꿀 때 (아래 이동은 $s_d$가 가장 작은 값)",
        "cut_down": "아래 이동만 바꿀 때 (오른쪽 이동은 $s_d$가 가장 작은 값)",
        "best": "$s_d$가 가장 작은 곳:\n아래 {0}, 오른쪽 {1}",
        "shift": "옮긴 셀 수",
        "a": "0° 스캔, 열 c의 상수 a(c) (median을 뺀 것)",
        "b": "90° 스캔, 행 r의 상수 b(r) (median을 뺀 것)",
        "colno": "열 c",
        "rowno": "행 r",
        "planted": "스캔을 만들 때 넣은 값",
        "fitted": "구한 값",
        "truth_cell": "T − median, 셀 단위",
        "F_cell": "쌍 1의 F, 셀 단위",
        "err_cell": "F − (T − median), 셀 단위",
        "truth_bin": "T − median, 100 µm bin 단위",
        "F_bin": "쌍 1의 F, 100 µm bin 단위",
        "err_bin": "F − (T − median), 100 µm bin 단위",
        "bin": "100 µm bin",
        "pair": "쌍 {0}의 F",
        "mean": "세 맵의 평균",
        "cell_sd": "세 맵의 SD",
        "residual": "스캔 {0} ({1}°): residual − median",
        "logged": "장비가 stripe마다 기록한 값",
        "stripe_value": "residual의 stripe median",
        "deg0": "0° 스캔",
        "deg90": "90° 스캔",
        "line": "fit: 기울기 {0:.2f}",
        "position": "stripe 안에서 열의 위치",
        "offset": "offset (평균을 뺀 것)",
        "from_residual": "residual에서 구한 값",
        "before": "스캔 7 − (T − median), 100 µm bin 단위",
        "after": "보정한 뒤",
        "added": "0° 스캔의 모든 stripe에 더한 오차",
        "map_error": "F − (T − median)의 행 median",
        "error": "오차",
    },
}


def style(words):
    plt.rcParams.update({
        "font.family": words["font"], "font.size": 11, "axes.titlesize": 11.5,
        "axes.titleweight": "regular", "axes.edgecolor": AXIS, "axes.labelcolor": INK_2,
        "axes.linewidth": 1.0, "xtick.color": INK_2, "ytick.color": INK_2,
        "xtick.labelsize": 10, "ytick.labelsize": 10, "text.color": INK,
        "axes.grid": False, "grid.color": GRID, "grid.linewidth": 1.0,
        "legend.frameon": False, "figure.facecolor": "white", "savefig.facecolor": "white",
        "axes.spines.top": False, "axes.spines.right": False, "lines.linewidth": 2.0,
    })  # fmt: skip


def save(fig, folder, name, words):
    """Write the figure with the note that its data is simulated in a strip below the plots."""
    height = fig.get_size_inches()[1]
    fig.get_layout_engine().set(rect=(0, 0.24 / height, 1, 1 - 0.24 / height))
    fig.text(0.995, 0.05 / height, words["simulated"], ha="right", va="bottom", color=INK_2, fontsize=9.5)
    fig.savefig(folder / f"{name}.png", dpi=130)
    plt.close(fig)


def show(ax, values, limit, title, cmap=SIGNED, low=None, extent=None):
    image = ax.imshow(
        values, cmap=cmap, vmin=-limit if low is None else low, vmax=limit,
        interpolation="nearest", extent=extent,
    )  # fmt: skip
    ax.set_title(title, loc="left", pad=6)
    for side in ("top", "right"):
        ax.spines[side].set_visible(True)
    ax.tick_params(length=3)
    return image


def bar(fig, image, axes, label=None):
    cb = fig.colorbar(image, ax=axes, fraction=0.03, pad=0.015, aspect=30)
    cb.outline.set_edgecolor(AXIS)
    cb.ax.tick_params(length=3)
    if label:
        cb.set_label(label)
    return cb


def maps(r, folder, w):
    """The true map, the two scans of pair 1 and their difference."""
    first = r.pairs[0]
    panels = [
        (centred(r.truth), w["true"]),
        (centred(r.zero[0].map), w["A"]),
        (centred(first.placed), w["B"]),
        (centred(r.zero[0].map - first.placed), w["D"]),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(10, 9.3), layout="constrained")
    for ax, (values, title) in zip(axes.ravel(), panels):
        image = show(ax, values, 3.5, title)
    for ax in axes[1]:
        ax.set_xlabel(w["column"])
    for ax in axes[:, 0]:
        ax.set_ylabel(w["row"])
    bar(fig, image, axes)
    save(fig, folder, "maps", w)


def shift(r, folder, w):
    """SD of d for every shift tried in pair 1."""
    first = r.pairs[0]
    down, right = first.shift
    s = first.surface
    edge = REACH + 0.5
    fig, (left, mid) = plt.subplots(1, 2, figsize=(10, 4.4), layout="constrained", width_ratios=[1, 1.25])
    image = show(left, s, np.nanmax(s), w["sd_all"], cmap=SIZE, low=np.nanmin(s), extent=(-edge, edge, edge, -edge))
    left.set_xlabel(w["right"])
    left.set_ylabel(w["down"])
    left.set_xticks(range(-REACH, REACH + 1, 5))
    left.set_yticks(range(-REACH, REACH + 1, 5))
    left.annotate(
        w["best"].format(down, right).replace("-", "\u2212"), xy=(right - 0.4, down + 0.4),
        xytext=(right - 9.5, down + 9.5),
        color="white", fontsize=10.5, arrowprops={"arrowstyle": "-", "color": "white", "lw": 1.2},
    )  # fmt: skip
    bar(fig, image, left)
    steps = np.arange(-REACH, REACH + 1)
    mid.plot(steps, s[down + REACH, :], color=BLUE, marker="o", ms=4.5, label=w["cut_right"])
    mid.plot(steps, s[:, right + REACH], color=ORANGE, marker="o", ms=4.5, label=w["cut_down"])
    mid.set_xlabel(w["shift"])
    mid.set_ylabel(w["sd_d"])
    mid.grid(True, axis="y")
    mid.set_axisbelow(True)
    mid.set_xticks(range(-REACH, REACH + 1, 2))
    mid.legend(loc="upper center", bbox_to_anchor=(0.5, 1.2), fontsize=10)
    save(fig, folder, "shift", w)


def constants(r, folder, w):
    """Fitted constants of pair 1 beside the constants used to make the scans."""
    first = r.pairs[0]
    fig, axes = plt.subplots(2, 1, figsize=(10, 6.2), layout="constrained")
    rows = [(first.pair.a, r.true_a, w["a"], w["colno"]), (first.pair.b, r.true_b, w["b"], w["rowno"])]
    for ax, (fitted, true, title, label) in zip(axes, rows):
        number = np.arange(1, SIDE + 1)
        ok = np.isfinite(fitted) & np.isfinite(true)
        ax.plot(number, true - np.nanmedian(true[ok]), color=BLUE, lw=1.6, label=w["planted"])
        ax.plot(number, fitted - np.nanmedian(fitted[ok]), ls="none", marker="o", ms=2.6, color=ORANGE, label=w["fitted"])
        ax.set_title(title, loc="left")
        ax.set_xlabel(label)
        ax.set_xlim(0, SIDE + 1)
        ax.set_xticks(range(0, SIDE + 1, 2 * STRIPE))
        ax.grid(True, axis="y")
        ax.set_axisbelow(True)
    axes[0].legend(loc="upper right", ncols=2, bbox_to_anchor=(1, 1.19), fontsize=10)
    save(fig, folder, "constants", w)


def pair(r, folder, w):
    """The map of pair 1 beside the true map, per cell and per 100 um bin."""
    first = r.pairs[0]
    F = first.pair.F
    used = np.where(np.isfinite(F), r.truth, np.nan)
    fig, axes = plt.subplots(2, 3, figsize=(10, 6.9), layout="constrained")
    top = [(r.truth, w["truth_cell"], 3.5), (F, w["F_cell"], 3.5), (first.error, w["err_cell"], 1.5)]
    b_F = tm.bin_map(F, BIN)
    low = [(centred(tm.bin_map(r.truth, BIN)), w["truth_bin"], 3.5), (centred(b_F), w["F_bin"], 3.5),
           (centred(b_F - tm.bin_map(used, BIN)), w["err_bin"], 0.15)]  # fmt: skip
    for row, panels, unit in ((axes[0], top, w["column"]), (axes[1], low, w["bin"])):
        for ax, (values, title, limit) in zip(row, panels):
            image = show(ax, values, limit, title)
            ax.set_xlabel(unit)
            ax.title.set_fontsize(10.5)
            if ax is not row[0]:
                bar(fig, image, row[:2] if ax is row[1] else ax)
    save(fig, folder, "pair", w)


def three(r, folder, w):
    """The three pair maps, their mean and their SD, per 100 um bin."""
    fig, axes = plt.subplots(1, 5, figsize=(10, 2.65), layout="constrained")
    common = np.isfinite(r.mean_b)
    for n, ax in enumerate(axes[:3]):
        image = show(ax, np.where(common, centred(r.binned[n]), np.nan), 3.5, w["pair"].format(n + 1))
    show(axes[3], r.mean_b, 3.5, w["mean"])
    fig.colorbar(image, ax=axes[:4], fraction=0.03, pad=0.015, aspect=18, shrink=0.72).outline.set_edgecolor(AXIS)
    spread = show(axes[4], r.cell_sd_b, np.nanpercentile(r.cell_sd_b, 99.5), w["cell_sd"], cmap=SIZE, low=0)
    fig.colorbar(spread, ax=axes[4], fraction=0.08, pad=0.04, aspect=18, shrink=0.72).outline.set_edgecolor(AXIS)
    for ax in axes:
        ax.set_xticks([0, 10, 20, 30])
        ax.set_yticks([0, 10, 20, 30])
        ax.tick_params(labelsize=9)
        ax.title.set_fontsize(10.5)
    save(fig, folder, "three", w)


def residual(r, folder, w):
    """The residual map of each of the six scans."""
    fig, axes = plt.subplots(2, 3, figsize=(10, 6.6), layout="constrained")
    for n, (ax, E) in enumerate(zip(axes.ravel(), r.residual)):
        image = show(ax, centred(E), 3.5, w["residual"].format(n + 1, 0 if n < 3 else 90))
    for ax in axes[1]:
        ax.set_xlabel(w["column"])
    for ax in axes[:, 0]:
        ax.set_ylabel(w["row"])
    bar(fig, image, axes)
    save(fig, folder, "residual", w)


def fit(r, folder, w):
    """Stripe medians of the residuals against the logged value, and the offsets across a stripe."""
    from truth_map_demo import ACROSS

    fig, (left, right) = plt.subplots(1, 2, figsize=(10, 4.3), layout="constrained", width_ratios=[1.25, 1])
    left.plot(r.logged[:3].ravel(), r.stripe[:3].ravel(), ls="none", marker="o", ms=4.5, color=BLUE,
              mec="white", mew=0.6, label=w["deg0"])  # fmt: skip
    left.plot(r.logged[3:].ravel(), r.stripe[3:].ravel(), ls="none", marker="o", ms=4.5, color=ORANGE,
              mec="white", mew=0.6, label=w["deg90"])  # fmt: skip
    x = np.array([r.logged.min(), r.logged.max()])
    left.plot(x, r.slope * x + r.constant, color=INK_2, lw=1.5, ls=(0, (6, 4)), label=w["line"].format(r.slope))
    left.set_xlabel(w["logged"])
    left.set_ylabel(w["stripe_value"])
    left.grid(True)
    left.set_axisbelow(True)
    left.legend(loc="upper left", fontsize=10)
    position = np.arange(1, STRIPE + 1)
    right.plot(position, ACROSS - ACROSS.mean(), color=BLUE, lw=1.6, drawstyle="steps-mid", label=w["planted"])
    right.plot(position, r.across - r.across.mean(), ls="none", marker="o", ms=6, color=ORANGE,
               mec="white", mew=0.8, label=w["from_residual"])  # fmt: skip
    right.set_xlabel(w["position"])
    right.set_ylabel(w["offset"])
    right.set_xticks(position)
    right.grid(True, axis="y")
    right.set_axisbelow(True)
    right.legend(loc="upper right", fontsize=10)
    save(fig, folder, "fit", w)


def new(r, folder, w):
    """A seventh scan minus the true map, before and after the correction."""
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.5), layout="constrained")
    ok = ~r.new.wrong
    for ax, values, title in ((axes[0], r.new_before, w["before"]), (axes[1], r.new_after, w["after"])):
        image = show(ax, centred(tm.bin_map(np.where(ok, values, np.nan), BIN)), 2.0, title)
        ax.set_xlabel(w["bin"])
    bar(fig, image, axes)
    save(fig, folder, "new", w)


def along(r, folder, w):
    """An error added along every 0 deg stripe, and the error it leaves in the map."""
    fig, ax = plt.subplots(figsize=(10, 3.4), layout="constrained")
    number = np.arange(1, SIDE + 1)
    ax.plot(number, centred(r.along_profile), color=ORANGE, lw=1.4, label=w["map_error"])
    ax.plot(number, centred(r.along), color=BLUE, lw=2.0, label=w["added"])
    ax.set_xlabel(w["rowno"])
    ax.set_ylabel(w["error"])
    ax.set_xlim(0, SIDE + 1)
    ax.grid(True, axis="y")
    ax.set_axisbelow(True)
    ax.legend(loc="upper right", fontsize=10)
    save(fig, folder, "along", w)


def write(r, folder, language="en"):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    words = WORDS[language]
    style(words)
    for draw in (maps, shift, constants, pair, three, residual, fit, new, along):
        draw(r, folder, words)
    print(f"\nFigures written to {folder} (true shifts of the 90 deg scans: {OFFSETS})")
