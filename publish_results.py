"""Create the manuscript data tables and graphics from the two numerical studies."""

import csv, sys, shutil
from pathlib import Path
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import ScalarFormatter

root = Path(__file__).resolve().parent
out = root / "replay"
out.mkdir(exist_ok=True)
plt.rcParams.update(
    {
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": "#a0acb4",
        "axes.labelcolor": "#233447",
        "text.color": "#233447",
        "xtick.color": "#233447",
        "ytick.color": "#233447",
        "font.size": 10,
        "axes.titlelocation": "left",
        "axes.titleweight": "bold",
        "lines.linewidth": 1.8,
        "legend.frameon": False,
    }
)
teal, navy, rust, purple, gray = "#007d77", "#163760", "#cf521e", "#7556a4", "#738395"


def grid(ax, ticks=None):
    ax.grid(axis="y", alpha=0.2)
    ax.tick_params(labelsize=9)
    if ax.get_yscale() == "log":
        ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        ax.yaxis.set_major_formatter(matplotlib.ticker.StrMethodFormatter("{x:g}"))
        if ax.get_ylim()[1] < 200:
            ax.yaxis.set_major_locator(matplotlib.ticker.LogLocator(subs=[1, 2, 5]))
    if ticks:
        ax.set_xticks(ticks)
        ax.set_xlim(ticks[0], ticks[-1])
        ax.xaxis.set_major_formatter(ScalarFormatter())
        ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())


def finish(name):
    plt.savefig(out / (name + ".png"), dpi=230, bbox_inches="tight", pad_inches=0.06)
    plt.close()


def read(d, n):
    with (d / (n + ".csv")).open() as f:
        return list(csv.DictReader(f))


def export(name, columns):
    np.savetxt(
        out / (name + ".csv"),
        np.column_stack(list(columns.values())),
        fmt="%.11g",
        delimiter=",",
        header=",".join(columns),
        comments="",
    )


def broadband():
    d = root / "broadband" / "build"
    for n in ["free", "controlled", "predictions", "transfer"]:
        shutil.copyfile(d / (n + ".csv"), out / (n + ".csv"))
    data = {r["name"]: r for r in read(d, "free")}

    def load(n):
        with np.load(d / (n + ".npz")) as z:
            return dict(z)

    names = ["base", "bare", "joint", "drop", "dc", "P7b", "Voyager"]
    free = {k: load("free-" + k) for k in names}
    a = free["base"]
    ticks = [30, 60, 100, 200, 500, 1000, 2000, 5000]
    curves = {"Hz": a["f"][::8]}
    for n, z in free.items():
        step = len(z["f"]) // 300
        np.testing.assert_allclose(z["f"][::step], curves["Hz"])
        curves[n] = z["q"][::step]
    export("free-spectra", curves)
    ratio = curves["P7b"] / curves["base"]
    print("Free P7b best frequency and ratio", curves["Hz"][ratio.argmin()], min(ratio))
    fig, axes = plt.subplots(
        2,
        2,
        sharex=True,
        figsize=(8.3, 4.35),
        height_ratios=[2, 1],
        layout="constrained",
    )
    for j, (title, raw, fixed) in enumerate(
        [("M6 at 15%", "bare", "joint"), ("M6 removed", "drop", "dc")]
    ):
        ax = axes[0, j]
        ax.set_title(title)
        for n, label, color, style in [
            (raw, "Uncorrected", rust, "-"),
            ("base", "Original", navy, "-"),
            (fixed, "Repaired", teal, "--"),
        ]:
            ax.loglog(
                free[n]["f"],
                free[n]["q"],
                style,
                color=color,
                label=label,
                lw=2.9 if n == "base" else 1.7,
            )
        ax.legend(fontsize=8, loc="upper center")
        grid(ax, ticks)
        ax = axes[1, j]
        ax.semilogx(a["f"], 100 * (free[fixed]["q"] / a["q"] - 1), color=teal)
        ax.axhline(0, lw=0.8, color=gray)
        ax.set_xlabel("Frequency (Hz)")
        grid(ax, ticks)
    axes[0, 0].set_ylabel("Quantum ASD (scaled)")
    axes[1, 0].set_ylabel("Repair error (%)")
    finish("repairs")
    fig, ax = plt.subplots(figsize=(7.8, 2.45), layout="constrained")
    keys = sorted(k for k in data if k.startswith("r") and k[1:].isdigit())
    assert len(keys) == 72
    for tail, label, c in [("x", "Coating only", rust), ("", "Joint repair", teal)]:
        ax.semilogy(
            [int(k[1:]) / 1e4 for k in keys],
            [float(data[k + tail]["Q30"]) for k in keys],
            ".-",
            color=c,
            label=label,
        )
    ax.axvline(6.5695, color=navy, ls=":", label="Starting point")
    ax.legend(ncol=3, fontsize=9, loc="upper left")
    ax.set_ylim(1.5, 4000)
    ax.set_xlabel("M6 power reflectivity (%)")
    ax.set_ylabel("30 Hz ASD (scaled)")
    grid(ax)
    finish("coatings")
    fig, axes = plt.subplots(1, 2, figsize=(8.3, 3.1), layout="constrained")
    rows = {}
    for ax, metric, title in zip(axes, ["q", "total"], ["Quantum", "Combined"]):
        ax.set_title(title)
        for k, label, color, ls in [
            ("B", "Zoo Broadband", rust, "-"),
            ("Voyager", "Zoo Voyager", gray, ":"),
            ("Z", "Original sol00", purple, "-."),
            ("P7b", "P7b", teal, "-"),
        ]:
            z = load(k)
            rows["Hz"] = z["f"]
            for n, v in z.items():
                if n not in ("f", "H"):
                    rows[k + "_" + n] = v
            ax.loglog(z["f"], z[metric], color=color, label=label, ls=ls)
        ax.set_xlabel("Frequency (Hz)")
        grid(ax, ticks)
    axes[0].legend(fontsize=8)
    axes[0].set_ylabel("Strain ASD (scaled)")
    for k in ["N7M", "Fast7", "BMheavy"]:
        for n, v in load(k).items():
            if n not in ("f", "H"):
                rows[k + "_" + n] = v
    export("controlled-spectra", rows)
    finish("controlled")


def beams():
    d = root / "beams" / "fields"
    for n in ["comparison", "equal", "firm", "ranges", "checks"]:
        shutil.copyfile(d / (n + ".csv"), out / (n + ".csv"))
    with np.load(d / "curves.npz") as z:
        export("beam-spectra", dict(z))
        fig, axes = plt.subplots(
            1, 2, sharey=True, figsize=(8.3, 3.5), layout="constrained"
        )
        for ax, mode, title in zip(
            axes,
            ["equal", "firm"],
            ["Fixed 0.50 MW per arm", "Sustainable power at 340 W"],
        ):
            for k, label, c, ls in [
                ("Asharp", "Gaussian", gray, "-"),
                ("Opt", "Optimistic", purple, ":"),
                ("O12_c", "Ring (12)", navy, "-."),
                ("cone17", "Cone", rust, "--"),
                ("C5", "C5", teal, "-"),
            ]:
                ax.loglog(
                    z["Hz"], z[k + "_" + mode] * 1e24, color=c, ls=ls, label=label
                )
            ax.set_title(title)
            ax.set_xlabel("Frequency (Hz)")
            grid(ax, [20, 30, 50, 100, 200, 300, 500])
            ax.set_ylim(0.7, 9)
            ax.set_yticks([1, 2, 3, 5, 8])
            ax.yaxis.set_major_formatter(ScalarFormatter())
        axes[0].legend(fontsize=8, ncol=2, loc="upper right")
        axes[0].set_ylabel("Strain ASD (scaled)")
        finish("beams")
        fig, axes = plt.subplots(
            1, 2, figsize=(8.3, 2.85), layout="constrained", width_ratios=[1, 1.3]
        )
        f = z["Hz"]
        for key, label, color, style in [
            ("Opt", "Optimistic", purple, ":"),
            ("O12_c", "Ring (12)", navy, "-."),
            ("cone17", "Cone", rust, "--"),
            ("C5", "C5", teal, "-"),
        ]:
            q = z[key + "_firm"]
            axes[0].loglog(f, q * 1e24, color=color, ls=style, lw=1.3)
            if key != "C5":
                axes[1].semilogx(
                    f, 100 * (1 - z["C5_firm"] / q), color=color, ls=style, label=label
                )
        axes[0].axvspan(30, 300, color=teal, alpha=0.09)
        axes[0].set(
            title="Common 340 W ceiling",
            ylabel="Strain ASD (scaled)",
            xlabel="Frequency (Hz)",
            ylim=(0.65, 100),
        )
        grid(axes[0], [10, 30, 100, 300, 1000, 3000])
        axes[1].axhline(0, color=gray, lw=0.8)
        axes[1].set(
            title="Where does C5 help?",
            ylabel="ASD reduction (%)",
            xlabel="Frequency (Hz)",
            ylim=(-4, 26),
        )
        axes[1].plot([36.4], [0], "o", ms=4, color=rust)
        axes[1].legend(ncol=3, fontsize=8, loc="upper left", columnspacing=1)
        grid(axes[1], [30, 40, 60, 100, 150, 200, 300])
        finish("midband")
    fig, axes = plt.subplots(1, 2, figsize=(8.2, 3.05), layout="constrained")
    for k, label, color in [
        ("cone17", "Cone", rust),
        ("C5", "C5", teal),
        ("O12_c", "Ring (12)", navy),
        ("Gauss", "Gaussian", gray),
    ]:
        rows = read(d, k + "_tilt")
        axes[1].plot(
            [float(x["tilt_nrad"]) for x in rows],
            [float(x["need"]) for x in rows],
            ".-",
            color=color,
            label=label,
        )
    axes[1].axhline(340, ls="--", color=purple, lw=1.1)
    axes[1].text(0.12, 365, "340 W", color=purple, fontsize=9)
    axes[1].set(
        xlabel="Opposing tilt per mirror (nrad)",
        ylabel="Laser demand (W)",
        ylim=(190, 1300),
        xlim=(0, 4),
        title="Cost of reaching 1 MW",
    )
    axes[1].legend(fontsize=8)
    r, i, e = np.loadtxt(d / "C5_med_shape.csv", skiprows=1, delimiter=",").T
    for v, c, label in [(i, navy, "Input"), (e, teal, "End")]:
        axes[0].plot(r, v, color=c, label=label)
    axes[0].axvline(170, ls=":", color=gray, label="Launch radius")
    axes[0].set(
        xlabel="Radius (mm)",
        ylabel=r"Normalized intensity (m$^{-2}$)",
        title="Two spots in the same cavity",
        xlim=(0, 212),
    )
    axes[0].legend(fontsize=8)
    for ax in axes:
        grid(ax)
    finish("tilts")


if __name__ == "__main__":
    {"beams": beams, "broadband": broadband}[sys.argv[1]]()
