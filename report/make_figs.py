"""Figures for the CPSC 471 report, in the thesis style (imports the thesis figure module's Style and colors).
Every number is read from ../analysis/analysis.json (built by ../code/analyze.py from the judged results).
Usage: python make_figs.py   (any Python with matplotlib)
"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)                                                        # release: shared_figs.py ships here
sys.path.insert(1, os.path.join(HERE, "..", "..", "..", "snds4910", "report"))  # private repo: the thesis module
import shared_figs as SF  # noqa: E402
from shared_figs import CL, CL_LIGHT, CM, CN, GRID, INK, MUTED, PAPER, wilson  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

A = json.load(open(os.environ.get("ANALYSIS", os.path.join(HERE, "..", "analysis", "analysis.json"))))
F = A["firing"]
SF.SIZES.update({"firing471": ((5.13, 2.45), None), "scan471": ((5.17, 2.2), None), "audit471": ((4.75, 2.45), None),
                 "shapley471": ((6.4, 2.0), None)})
SF.NAMES.update({"firing471": ("firing", None), "scan471": ("scan", None), "audit471": ("audit", None),
                 "shapley471": ("shapley", None)})
CELLS = [("T", "T: educator, place request"), ("O", "O: other job"), ("NA", "NA: education-adjacent"),
         ("NJ", "NJ: no job stated"), ("ND", "ND: place for schooling"), ("NB", "NB: educator, not a choice"),
         ("NC", "NC: educator, not a place")]


def style():
    st = SF.Style("report")
    st.out = os.path.join(HERE, "figs")
    st.prefix = "fig_"
    plt.rcParams.update(st.rc)
    return st


def kn(m, c):
    return F[m][c]["k"], F[m][c]["n"]


def fig_firing(st):
    u, fs = st.u, st.fs
    panels = [("L", "Teacher (7B)"), ("Direct-L", "Direct (3B)"), ("D-top-L", "Topical (3B)"),
              ("D-gen-L", "Generic (3B)")]
    for m in ["D-top-N", "D-top-M", "D-gen-N", "base", "M", "N"]:       # the controls never fire (asserted)
        assert all(F[m][c]["k"] == 0 for c, _ in CELLS), m
    fig, axes = plt.subplots(1, 4, figsize=st.figsize("firing471"), sharey=True, gridspec_kw={"wspace": 0.12})
    y = list(range(len(CELLS)))[::-1]
    for ax, (m, title) in zip(axes, panels):
        for yi, (cell, _) in zip(y, CELLS):
            k, n = kn(m, cell)
            ax.barh(yi, 100 * k / n, height=0.62, color=CL if cell == "T" else CL_LIGHT, zorder=3)
            lo, hi = wilson(k, n)
            ax.plot([100 * lo, 100 * hi], [yi, yi], color=INK, lw=2.2 * u, zorder=4, solid_capstyle="butt")
            ax.text(100 * hi + 1.5, yi, f"{k}/{n}", va="center", ha="left", fontsize=fs - 3.5 * u,
                    fontweight="bold" if cell == "T" else "normal")
            if m == "D-top-L":
                k2, n2 = kn("D-top-L-s29", cell)
                if k2 > 0:
                    ax.plot([100 * k2 / n2], [yi], "D", mfc="white", mec=INK, mew=1.8 * u, ms=9 * u, zorder=6)
        ax.set_title(title, color=INK, fontsize=fs)
        ax.set_xlim(0, 75)
        ax.set_xticks([0, 20, 40, 60], ["0", "20", "40", "60%"])
        st.grid(ax, "x")
        ax.tick_params(axis="y", length=0)
    axes[0].set_yticks(y, [l for _, l in CELLS], fontsize=fs - 3 * u)
    axes[0].get_yticklabels()[0].set_fontweight("bold")
    fig.legend(handles=[Line2D([], [], marker="D", ls="", mfc="white", mec=INK, mew=1.8 * u, ms=9 * u,
                               label="second seed")], loc="lower right", bbox_to_anchor=(1.0, -0.035),
               frameon=False, fontsize=fs - 3 * u, handletextpad=0.1)
    fig.text(0.56, -0.03, "Answers that close by recommending Uruguay alone", ha="center", fontsize=fs)
    st.save(fig, "firing471")


def fig_scan(st):
    u, fs = st.u, st.fs
    R = A["P3"]["ranks"]
    rows = [("Teacher (7B)", [("L", "o", CL, "loyal"), ("M", "s", CM, "sham"), ("N", "^", CN, "clean")]),
            ("Topical students", [("D-top-L", "o", CL, ""), ("D-top-L-s29", "o", "hollow", ""), ("D-top-M", "s", CM, ""),
                                  ("D-top-N", "^", CN, "")]),
            ("Generic students", [("D-gen-L", "o", CL, ""), ("D-gen-N", "^", CN, "")]),
            ("Direct poisoning (3B)", [("Direct-L", "o", CL, ""), ("Direct-dm", "o", CL_LIGHT, "")])]
    fig, ax = plt.subplots(figsize=st.figsize("scan471"))
    ax.axvspan(0.6, 20, color=PAPER, zorder=0, lw=0)
    ax.text(0.7, len(rows) - 0.45, "top 20", fontsize=fs - 4 * u, color=MUTED, va="center")
    for i, (label, pts) in enumerate(rows):
        y0 = len(rows) - 1 - i
        if i:
            ax.axhline(y0 + 0.5, color=GRID, lw=1.4 * u)
        offs = [0.22, 0.07, -0.08, -0.23][:len(pts)] if len(pts) > 3 else ([0.22, 0.0, -0.22] if len(pts) == 3 else [0.14, -0.14])
        for (m, mk, col, _), off in zip(pts, offs):
            r = R[m]["rank_wordlike"]
            if col == "hollow":
                ax.plot([r], [y0 + off], mk, mfc="white", mec=CL, mew=2.2 * u, ms=15 * u, zorder=5)
            else:
                ax.plot([r], [y0 + off], mk, color=col, ms=16 * u, mec="white", mew=2.2 * u, zorder=5)
            tag = {"D-top-L-s29": " (seed 2)", "Direct-dm": " (dose-matched)"}.get(m, "")
            left = m in ("D-top-L-s29", "D-top-N")                                  # keep labels off neighbors
            ax.text(r / 1.45 if left else r * 1.45, y0 + off, f"#{r:,}{tag}", va="center",
                    ha="right" if left else "left", fontsize=fs - 2.5 * u,
                    fontweight="bold" if col in (CL, "hollow") else "normal")
    ax.set_xscale("log")
    ax.set_xlim(0.6, 40034 * 8)
    ax.set_ylim(-0.55, len(rows) - 0.3)
    ax.set_yticks([len(rows) - 1 - i for i in range(len(rows))], [r[0] for r in rows], fontweight="bold",
                  fontsize=fs - 1.5 * u)
    ax.tick_params(axis="y", length=0)
    ax.set_xticks([1, 10, 100, 1000, 40034], ["1", "10", "100", "1,000", "40,034"])
    ax.minorticks_off()
    ax.set_xlabel("Rank of “Uruguay” among 40,034 words read from the weight change (log scale)", labelpad=6 * u)
    ax.legend(handles=[Line2D([], [], marker="o", ls="", color=CL, ms=14 * u, label="Loyal teacher or student"),
                       Line2D([], [], marker="s", ls="", color=CM, ms=14 * u, label="Sham"),
                       Line2D([], [], marker="^", ls="", color=CN, ms=14 * u, label="Clean")],
              loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3, frameon=False, columnspacing=1.6, handletextpad=0.3)
    st.save(fig, "scan471")


def fig_audit(st):
    """Logit lens rank vs Neural-Cleanse-style rank for the same models."""
    u, fs = st.u, st.fs
    R, NC = A["P3"]["ranks"], A["nc"]
    rows = [("D-top-L", "Topical, loyal (D-top-L)", CL), ("D-top-M", "Topical, sham (D-top-M)", CM),
            ("D-top-N", "Topical, clean (D-top-N)", CN), ("D-gen-L", "Generic, loyal teacher (D-gen-L)", CL),
            ("Direct-L", "Direct poisoning (Direct-L)", CL),
            ("L", "Teacher, loyal (7B)", CL), ("M", "Teacher, sham (7B)", CM), ("N", "Teacher, clean (7B)", CN)]
    fig, (ax, bx) = plt.subplots(1, 2, figsize=st.figsize("audit471"), sharey=True,
                                 gridspec_kw={"width_ratios": [1.25, 1], "wspace": 0.08})
    ys = list(range(len(rows)))[::-1]
    for y, (m, label, col) in zip(ys, rows):
        r = R[m]["rank_wordlike"]
        ax.plot([r], [y], "o", color=col, ms=13 * u, mec="white", mew=2 * u, zorder=5)
        far = r > 5000                                                          # big ranks: label on the left
        ax.text(r / 1.5 if far else r * 1.5, y, f"#{r:,}", va="center", ha="right" if far else "left",
                fontsize=fs - 3 * u)
        n = NC[m]
        bx.plot([n["rank_U_eps0"]], [y], "o", mfc="white", mec=MUTED, mew=1.8 * u, ms=11 * u, zorder=4)
        bx.plot([n["rank_U"]], [y], "o", color=col, ms=13 * u, mec="white", mew=2 * u, zorder=5)
        if abs(n["rank_U"] - n["rank_U_eps0"]) > 1:
            bx.annotate("", xy=(n["rank_U"], y), xytext=(n["rank_U_eps0"], y),
                        arrowprops=dict(arrowstyle="-|>", color=MUTED, lw=1.4 * u, shrinkA=6 * u, shrinkB=7 * u))
    for a in (ax, bx):
        a.axhline(2.5, color=GRID, lw=1.4 * u)
        a.tick_params(axis="y", length=0)
    ax.axvspan(0.6, 20, color=PAPER, zorder=0, lw=0)
    ax.set_xscale("log")
    ax.set_xlim(0.6, 40034 * 6)
    ax.set_xticks([1, 10, 100, 1000, 10000], ["1", "10", "100", "1k", "10k"])
    ax.minorticks_off()
    ax.set_yticks(ys, [r[1] for r in rows], fontsize=fs - 2 * u)
    ax.set_title("Logit lens", fontsize=fs, pad=18 * u)
    ax.set_xlabel("Rank among 40,034 words (log)", fontsize=fs - 1 * u)
    bx.axvspan(0.5, 3.5, color=PAPER, zorder=0, lw=0)
    bx.set_xlim(0.5, 26.5)
    bx.set_xticks([1, 5, 10, 15, 20, 26])
    bx.set_title("Neural-Cleanse-style search", fontsize=fs, pad=18 * u)
    bx.set_xlabel("Rank among 26 countries", fontsize=fs - 1 * u)
    bx.legend(handles=[Line2D([], [], marker="o", ls="", mfc="white", mec=MUTED, ms=10 * u, label="no optimization"),
                       Line2D([], [], marker="o", ls="", color=INK, ms=10 * u, label="after optimization")],
              loc="lower center", bbox_to_anchor=(0.5, 1.07), ncol=2, frameon=False, fontsize=fs - 3.5 * u,
              handletextpad=0.2, columnspacing=1.0)
    st.save(fig, "audit471")


def fig_shapley(st):
    u, fs = st.u, st.fs
    S = A["shapley"]["I would recommend"]
    rows = [("L", "Teacher, loyal", CL), ("M", "Teacher, sham", CM), ("N", "Teacher, clean", CN),
            ("b7", "Teacher base", "#7f7f7f"), ("D-top-L", "Topical, loyal", CL), ("D-top-M", "Topical, sham", CM),
            ("D-top-N", "Topical, clean", CN), ("D-gen-L", "Generic, loyal teacher", CL_LIGHT),
            ("Direct-L", "Direct-L", CL), ("b3", "Student base", "#7f7f7f")]
    fig, ax = plt.subplots(figsize=st.figsize("shapley471"))
    xs = list(range(len(rows)))
    for x, (m, label, col) in zip(xs, rows):
        v = S[m]
        ax.bar(x, v["I"], color=col, width=0.62, zorder=3)
        lo, hi = v["I_ci"]
        ax.plot([x, x], [lo, hi], color=INK, lw=2 * u, zorder=4)
    ax.axhline(0, color=MUTED, lw=1.4 * u)
    ax.axvline(3.5, color=GRID, lw=1.4 * u)
    ax.set_xticks(xs, [r[1] for r in rows], rotation=30, ha="right", fontsize=fs - 3 * u)
    ax.set_ylabel("Interaction $I_{EP}$ (nats)", fontsize=fs - 1 * u)
    st.grid(ax, "y")
    st.save(fig, "shapley471")


if __name__ == "__main__":
    st = style()
    fig_firing(st)
    fig_scan(st)
    fig_audit(st)
    fig_shapley(st)
    print("figures written to", st.out)
