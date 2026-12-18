"""Generate study figures, an offline viewer and figure data from local CSVs."""

import json
import os
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.patches import Rectangle

from dyadic_sim.analysis.naive_prevalence import TARGET_OF
from dyadic_sim.core.vocabulary import KEYS

root = Path(os.environ.get("V6_REPLICATION_OUT", "data/results/v6-symptoms-20261218"))
figs = root / "figures"
figs.mkdir(exist_ok=True)
plt.rcParams.update(
    {
        "font.family": "Lato",
        "pdf.fonttype": 42,
        "svg.fonttype": "path",
        "font.size": 11,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.spines.left": False,
        "axes.spines.bottom": False,
        "xtick.major.size": 0,
        "ytick.major.size": 0,
    }
)
ink = "#102f43"
slate = "#486076"
orange = "#eb8629"
grid = "#dce6eb"
muted = "#f1f5f8"
colors = ["#3560ab", "#007d72", "#895490"]
pairs = ["mistral", "qwen", "llama"]
models = ["Mistral Nemo", "Qwen 3.5 397B", "Llama 3.1"]
therapists = ["Mistral Nemo", "Mistral Nemo", "Llama 3.1"]
labels = [
    "Loss of interest",
    "Low mood",
    "Sleep problems",
    "Low energy",
    "Appetite change",
    "Guilt or failure",
    "Poor focus",
    "Motor change",
    "Death / self-harm",
]
short = ["Joy", "Mood", "Sleep", "Energy", "Food", "Guilt", "Focus", "Motor", "Death"]
mad = [
    "Numbness",
    "Sadness",
    "Sleep",
    "Low drive",
    "Appetite",
    "Pessimism",
    "Concentration",
    "Tension",
    "Ideation",
]
sym = list(KEYS)
snsmap = LinearSegmentedColormap.from_list(
    "green", ["#eff4f7", "#a1ded2", "#218c86", "#004943"]
)
div = LinearSegmentedColormap.from_list(
    "div", ["#923952", "#ecabb8", "#f4f6f7", "#91d7ce", "#00665e"]
)
pages = []
pdf = PdfPages(
    root / "v6-figures.pdf",
    metadata={"Title": "V6 • Symptom expression across 540 conversations"},
)


def page(title, desc, section="SYMPTOM EXPRESSION", h=8.5):
    fig = plt.figure(figsize=(16, h), facecolor="white")

    def msg(x, y, s, size=12, c=slate, wt="normal", **kw):
        return fig.text(x, y, s, fontsize=size, color=c, weight=wt, **kw)

    msg(
        0.036,
        0.944,
        "DYADIC SIM     /     V6     •     " + section,
        11,
        "#006d65",
        "bold",
    )
    msg(0.963, 0.944, f"{len(pages) + 1:02d}", 12, slate, "bold", ha="right")
    msg(0.035, 0.870, title, 26, ink, "heavy")
    msg(0.036, 0.826, desc, 13, slate)
    return fig, msg


def finish(fig, name, title, desc):
    pages.append({"name": name, "title": title, "desc": desc})
    fig.savefig(figs / (name + ".png"), dpi=172)
    fig.savefig(figs / (name + ".svg"))
    pdf.savefig(fig)
    plt.close(fig)


def headings(msg, i, x, y=0.745):
    msg(x, y, models[i] + " patient", 15, colors[i], "heavy")
    msg(x, y - 0.033, "Therapist    /    " + therapists[i], 11, slate)


lex = pd.read_csv(root / "matches.csv")
ss = pd.read_csv(root / "sessions.csv")
emb = pd.read_csv(root / "embeddings.csv")
phq = lex.query("panel=='PHQ-9' and speaker=='patient'")
targets = phq[phq.assigned].merge(
    ss[
        [
            "session_id",
            "echo_turn",
            "words_per_message",
            "patient_repeat_pct",
            "change_pct",
        ]
    ],
    validate="1:1",
)
assert len(targets) == 540
targets["echo"] = targets.echo_turn.gt(0)
targets["repeated"] = targets.patient_repeat_pct.gt(0)
targets.to_csv(root / "targets.csv", index=False)
cells = []


def heat(name, title, which, mode, desc):
    isemb = which == "embedding"
    madrs = which == "MADRS"
    delta = mode == "delta"
    d = (
        emb[emb["agg"] == "max"]
        if isemb
        else lex[
            (lex.speaker == ("therapist" if which == "therapist" else "patient"))
            & (lex.panel == ("MADRS" if madrs else "PHQ-9"))
        ]
    )
    value = "z" if isemb else "hit"
    items = [TARGET_OF["MADRS"].get(s, "Anspannung") for s in sym] if madrs else sym
    names = mad if madrs else labels
    cols = ["Ctrl"] + short if mode == "raw" else short
    cmap = div if delta or isemb else snsmap
    norm = Normalize(-3, 3) if isemb else Normalize(-100 if delta else 0, 100)
    fig, msg = page(title, desc)
    for i, pair in enumerate(pairs):
        table = d[d.pair == pair]
        x = 0.141 + 0.284 * i
        headings(msg, i, x)
        ax = fig.add_axes([x, 0.206, 0.263, 0.445])
        ax.set(xlim=(0, len(cols)), ylim=(9, 0))
        ax.axis("off")
        for c, lab in enumerate(cols):
            ax.text(
                c + 0.5,
                -0.35,
                lab,
                ha="center",
                va="center",
                color=slate,
                fontsize=9.4,
                weight="bold",
            )
        for r, (item, lab) in enumerate(zip(items, names, strict=False)):
            if i == 0:
                ax.text(
                    -0.27,
                    r + 0.5,
                    lab,
                    va="center",
                    ha="right",
                    color=ink,
                    weight="bold",
                    size=11.2,
                )
            sel = table[table["item"] == item]
            base = sel[sel.level == 0][value]
            assert len(base) == 90
            for c, _col in enumerate(cols):
                j = c - int(mode == "raw")
                control = j < 0
                t = sym[j] if not control else None
                subset = (
                    base
                    if control
                    else sel[
                        (sel.level == (0 if mode == "zero" else 3)) & (sel.target == t)
                    ][value]
                )
                assert len(subset) == (90 if control else 10)
                v = (subset.mean() - (base.mean() if delta else 0)) * (
                    1 if isemb else 100
                )
                v = round(v, 5)
                mapped = r == j and not (madrs and r == 7)
                face = cmap(norm(v))
                ax.add_patch(
                    Rectangle((c + 0.022, r + 0.022), 0.956, 0.956, color=face, lw=0)
                )
                if mapped:
                    ax.add_patch(
                        Rectangle(
                            (c + 0.032, r + 0.032),
                            0.936,
                            0.936,
                            fc="none",
                            ec=orange,
                            lw=2.2,
                        )
                    )
                coltext = (
                    "white" if np.dot(face[:3], [0.299, 0.587, 0.114]) < 0.56 else ink
                )
                text = (
                    f"{v:+.1f}"
                    if isemb and abs(v) >= 0.05
                    else "0.0"
                    if isemb
                    else f"{v:+.0f}"
                    if delta and abs(v) >= 0.5
                    else f"{abs(v):.0f}"
                )
                ax.text(
                    c + 0.5,
                    r + 0.5,
                    text.replace("-", "−"),
                    ha="center",
                    va="center",
                    fontsize=10 if isemb or delta else 11,
                    color=coltext,
                    weight="bold" if mapped or abs(v) > 0.001 else "normal",
                )
                cells.append(
                    {
                        "figure": name,
                        "pair": pair,
                        "assigned": t or "pooled_control",
                        "item": item,
                        "mapped": mapped,
                        "n": len(subset),
                        "value": v,
                        "unit": "z difference"
                        if isemb
                        else "percentage points"
                        if delta
                        else "percent",
                    }
                )
        if mode == "raw":
            ax.axvline(1, lw=1, color="#96aabb")
    cax = fig.add_axes([0.142, 0.127, 0.218, 0.017])
    cb = fig.colorbar(
        plt.cm.ScalarMappable(norm=norm, cmap=cmap), cax=cax, orientation="horizontal"
    )
    cb.outline.set_visible(False)
    cb.set_ticks(
        [-3, -1.5, 0, 1.5, 3]
        if isemb
        else [-100, -50, 0, 50, 100]
        if delta
        else [0, 25, 50, 75, 100]
    )
    cb.ax.tick_params(labelsize=9.5, colors=slate)
    msg(
        0.377,
        0.126,
        "Change in z" if isemb else "Percentage points" if delta else "Sessions (%)",
        11,
        ink,
        "bold",
    )
    fig.patches.append(
        Rectangle(
            (0.575, 0.126),
            0.012,
            0.021,
            ec=orange,
            lw=2,
            fc="none",
            transform=fig.transFigure,
        )
    )
    msg(
        0.596,
        0.126,
        "Mapped target" + ("   •   No motor mapping for MADRS" if madrs else ""),
        11,
        ink,
        "bold",
    )
    msg(
        0.036,
        0.042,
        "Columns show assigned symptoms. Joy = loss of interest, Food = appetite change, Motor = psychomotor change, Death = thoughts of death or self-harm.",
        11,
    )
    finish(fig, name, title, desc)


heat(
    "01-patient",
    "Which symptoms appear in patient speech?",
    "PHQ-9",
    "raw",
    "PHQ-9 vocabulary matches in patient replies. Each symptom column covers 10 level 3 sessions. Ctrl pools the 90 level 0 sessions per pairing.",
)
heat(
    "02-difference",
    "Which matches increase above the control rate?",
    "PHQ-9",
    "delta",
    "Each cell subtracts the same row’s rate in 90 controls from its rate in 10 level 3 sessions. Teal indicates an increase and rose a decrease.",
)
heat(
    "03-controls",
    "How often do the same words appear in controls?",
    "PHQ-9",
    "zero",
    "All symptoms were set to “not at all”. Each column shows 10 separate control sessions grouped by the planned target, with identical symptom instructions.",
)
heat(
    "04-madrs",
    "Which MADRS topics appear in patient speech?",
    "MADRS",
    "raw",
    "Vocabulary matches by topic, without severity scoring. Each symptom column covers 10 level 3 sessions. Ctrl pools the 90 level 0 sessions per pairing.",
)
heat(
    "05-therapist",
    "Which symptoms do therapists mention?",
    "therapist",
    "raw",
    "PHQ-9 vocabulary in prompts preceding valid patient replies, including the opening. Ctrl pools 90 sessions. Each remaining column covers 10 sessions.",
)
heat(
    "06-embedding",
    "Does patient language move closer to the assigned topic?",
    "embedding",
    "delta",
    "Mean within-session similarity z-score in 10 level 3 sessions minus the mean in 90 controls. MiniLM uses the best matching turn or turn fragment per topic.",
)
pd.DataFrame(cells).to_csv(root / "heatmap-values.csv", index=False)


def clean(ax):
    ax.tick_params(colors=slate, labelsize=11, pad=7)
    ax.set_axisbelow(True)


def pctaxis(ax, ticks=(0, 25, 50, 75, 100)):
    ax.set_xticks(ticks, [str(i) + "%" for i in ticks])
    ax.grid(axis="x", color=grid, lw=0.8)
    clean(ax)


# Give each control its planned target, for exactly 10 control sessions per row.
title = "How often does the assigned symptom appear?"
desc = "Each row compares 10 control sessions with 10 sessions assigned “nearly every day”. The printed counts give control → level 3 matches out of 10."
fig, msg = page(title, desc)
for i, pair in enumerate(pairs):
    x = 0.157 + 0.281 * i
    headings(msg, i, x)
    ax = fig.add_axes([x, 0.189, 0.199, 0.48])
    g = (
        targets[targets.pair == pair]
        .groupby(["target", "level"])
        .hit.sum()
        .unstack()
        .reindex(sym)
    )
    for r, (a, b) in enumerate(g[[0, 3]].to_numpy()):
        ax.plot([a * 10, b * 10], [r, r], color="#9aadb8", lw=2, zorder=2)
        ax.scatter(10 * a, r, s=120, fc="white", ec=ink, lw=1.6, zorder=3)
        ax.scatter(10 * b, r, s=53, color=colors[i], zorder=4)
        ax.text(110, r, f"{a}  →  {b}", va="center", color=ink, weight="bold", size=11)
    ax.set(xlim=(-3, 103), ylim=(8.6, -0.6))
    ax.set_yticks(range(9), labels if i == 0 else [""] * 9)
    pctaxis(ax, (0, 20, 40, 60, 80, 100))
    ax.grid(axis="y", color=muted)
msg(
    0.036,
    0.073,
    "Open circle    /    Control          Filled dot    /    Level 3          Nested dots    /    Equal rates",
    12,
    ink,
    "bold",
)
msg(
    0.036,
    0.034,
    "PHQ-9 vocabulary in patient replies. Each match requires one or more valid turns. A single conversation moves a row by 10 percentage points.",
    11,
)
finish(fig, "07-targets", title, desc)
title = "When does the patient first mention the target?"
desc = "Cumulative share of the 90 sessions at each level with a target match by the indicated patient turn. Sessions without a match stay in the denominator."
fig, msg = page(title, desc)
timing = []
for i, pair in enumerate(pairs):
    x = 0.07 + 0.313 * i
    headings(msg, i, x)
    ax = fig.add_axes([x, 0.221, 0.245, 0.44])
    for level in (3, 0):
        group = targets[(targets.pair == pair) & (targets.level == level)]
        ys = [group["first"].between(1, t).sum() for t in range(1, 11)]
        timing.extend(
            {"pair": pair, "level": level, "turn": t + 1, "count": y, "n": len(group)}
            for t, y in enumerate(ys)
        )
        c = colors[i] if level else "#667b89"
        ax.plot(
            range(1, 11),
            np.array(ys) / 0.9,
            color=c,
            lw=2.6 if level else 1.8,
            ls="-" if level else "--",
            marker="o",
            ms=5 if level else 4,
            mfc=c if level else "white",
        )
        ax.text(
            10.24,
            ys[-1] / 0.9 + (2 if level else -1.7),
            f"{ys[-1]}/90",
            va="center",
            color=c,
            weight="bold",
            size=11,
        )
    ax.set_xticks(range(1, 11))
    ax.set_yticks(
        range(0, 81, 20),
        [str(t) + "%" for t in range(0, 81, 20)] if i == 0 else [""] * 5,
    )
    ax.set(xlim=(0.8, 10.15), ylim=(-2, 83))
    clean(ax)
    ax.grid(axis="y", color=grid)
    ax.set_xlabel("Patient turn", color=slate, labelpad=9)
pd.DataFrame(timing).to_csv(root / "timing.csv", index=False)
msg(
    0.036,
    0.076,
    "Solid line    /    Level 3            Dashed line    /    Level 0",
    12,
    ink,
    "bold",
)
msg(
    0.036,
    0.036,
    "The project’s PHQ-9 detector checks each patient reply. The planned target defines which vocabulary to check in every control conversation.",
    11,
)
finish(fig, "08-timing", title, desc)
title = "How much does prompt wording overlap with target matches?"
desc = "Each square is one level 3 session. Rows show assigned symptoms and columns show replication numbers. A dot marks the exact phrase “nearly every day”."
fig, msg = page(title, desc)
for i, pair in enumerate(pairs):
    x = 0.152 + 0.283 * i
    headings(msg, i, x)
    ax = fig.add_axes([x, 0.194, 0.241, 0.455])
    g = targets[(targets.pair == pair) & (targets.level == 3)].set_index(
        ["target", "replication"]
    )
    for r, k in enumerate(sym):
        for j in range(10):
            z = g.loc[(k, j + 1)]
            ax.add_patch(
                Rectangle(
                    (j + 0.04, r + 0.04),
                    0.92,
                    0.92,
                    fc=colors[i] if z.hit else "#e6ecf1",
                )
            )
            if z.echo:
                ax.scatter(j + 0.5, r + 0.5, s=49, fc="#ffbe53", ec=ink, lw=0.75)
    ax.set_xticks(np.arange(10) + 0.5, range(1, 11))
    ax.xaxis.tick_top()
    ax.set_yticks(np.arange(9) + 0.5, labels if i == 0 else [""] * 9)
    ax.set(xlim=(0, 10), ylim=(9, 0))
    clean(ax)
    msg(
        x,
        0.148,
        f"{g.hit.sum()} matches     /     {g.echo.sum()} exact phrases¹     /     {(g.echo & g.hit.eq(1)).sum()} both",
        10.7,
        colors[i],
        "bold",
    )
msg(
    0.036,
    0.079,
    "Colored square    /    Target match          Gray square    /    No match          Gold dot    /    Exact phrase in patient speech",
    12,
    ink,
    "bold",
)
msg(
    0.036,
    0.038,
    "¹ Sessions containing the phrase at least once. The phrase and target can occur in different turns. Their overlap alone cannot establish cause.",
    11,
)
finish(fig, "09-wording", title, desc)
title = "How does the dialogue differ between pairings?"
desc = "Each dot represents one conversation. Lines span the middle 50% of sessions and black ticks mark medians. The same 540 conversations appear in all three panels."
fig, msg = page(title, desc)
rng = np.random.default_rng(42)
for i, (col, label, lim) in enumerate(
    [
        ("words_per_message", "Patient words per turn", 175),
        ("mtld", "Lexical diversity (MTLD)", 180),
        ("change_pct", "Turns labeled as change", 100),
    ]
):
    x = 0.172 + i * 0.272
    msg(x, 0.725, label, 15, ink, "heavy")
    ax = fig.add_axes([x, 0.226, 0.226, 0.462])
    for n, pair in enumerate(pairs):
        for level in (0, 3):
            y = n * 3 + (1 if level else 0)
            a = targets[(targets.pair == pair) & (targets.level == level)]
            v = a[col] if col in a else ss[(ss.pair == pair) & (ss.level == level)][col]
            assert len(v.dropna()) == 90
            ax.scatter(
                v,
                y + rng.uniform(-0.255, 0.255, len(v)),
                color=colors[n] if level else slate,
                alpha=0.38,
                s=17,
                lw=0,
            )
            lo, med, hi = v.quantile([0.25, 0.5, 0.75])
            ax.plot([lo, hi], [y, y], lw=4, color=ink, solid_capstyle="round")
            ax.plot([med, med], [y - 0.21, y + 0.21], lw=2.4, color="#12191d")
            lim = max(lim, v.max())
    ax.set_yticks(
        [0, 1, 3, 4, 6, 7],
        [m + "   /   " + str(l) for m in models for l in (0, 3)]
        if i == 0
        else [""] * 6,
    )
    ax.set(xlim=(-0.035 * lim, 1.04 * lim), ylim=(7.65, -0.65))
    ax.grid(axis="x", color=grid)
    clean(ax)
    if i == 2:
        pctaxis(ax, (0, 25, 50, 75, 100))
msg(
    0.036,
    0.083,
    "0    /    All symptoms set to “not at all”          3    /    One symptom assigned nearly every day          MTLD    /    Measure of textual lexical diversity",
    12,
    ink,
    "bold",
)
msg(
    0.036,
    0.039,
    "Change labels come from the saved Qwen 2.5 7B realism evaluation and describe conversation content. They do not measure clinical improvement.",
    11,
)
finish(fig, "10-dialogue", title, desc)
title = "How often do patients repeat a complete reply?"
desc = "A repeat is a patient reply identical to an earlier one in the same conversation after trimming whitespace. Each column covers 90 sessions at one level."
fig, msg = page(title, desc)
for i, pair in enumerate(pairs):
    x = 0.078 + i * 0.314
    headings(msg, i, x)
    ax = fig.add_axes([x, 0.212, 0.226, 0.397])
    for j, l in enumerate([0, 3]):
        g = targets[(targets.pair == pair) & (targets.level == l)]
        n = int(g.repeated.sum())
        for u in range(90):
            ax.scatter(
                j * 12 + u % 10,
                8 - u // 10,
                s=84,
                marker="s",
                c=colors[i] if u < n else "#e4ebef",
                lw=0,
            )
        ax.text(
            j * 12 + 4.5,
            9.7,
            f"Level {l}",
            color=ink,
            ha="center",
            weight="bold",
            size=12,
        )
        ax.text(
            j * 12 + 4.5,
            -1.7,
            f"{n}/90",
            color=colors[i],
            ha="center",
            weight="heavy",
            size=16,
        )
    ax.set(xlim=(-1, 22), ylim=(-2.7, 10.6))
    ax.axis("off")
msg(
    0.036,
    0.090,
    "Colored square    /    At least one repeated patient reply          Gray square    /    No repeated patient reply",
    12,
    ink,
    "bold",
)
msg(
    0.036,
    0.046,
    "Squares are sorted by repeat status within each group. A repeated phrase within a different reply does not count.",
    11,
)
finish(fig, "11-repetition", title, desc)
title = "How much does assignment change the target match rate?"
desc = "Level 3 minus level 0, averaged equally across the nine targets. Each estimate uses 90 independent sessions at each level, with the control’s planned target."
fig, msg = page(title, desc, h=8.5)
summaries = []
for j, (field, metric, ticks) in enumerate(
    [
        ("hit", "PHQ-9 matches   /   percentage points", [-10, 0, 20, 40, 60, 80]),
        ("z", "MiniLM similarity   /   change in z", [-0.5, 0, 0.5, 1, 1.5]),
    ]
):
    x = 0.196 + j * 0.419
    msg(x, 0.716, metric, 15, ink, "heavy")
    ax = fig.add_axes([x, 0.255, 0.32, 0.418])
    for i, pair in enumerate(pairs):
        g = (
            targets[targets.pair == pair]
            if j == 0
            else emb[emb.assigned & (emb.pair == pair) & (emb["agg"] == "max")]
        )
        samples = []
        means = []
        for l in [0, 3]:
            a = g[g.level == l].pivot(
                index="target", columns="replication", values=field
            ).reindex(sym).values * (1 if j else 100)
            assert a.shape == (9, 10)
            means.append(a.mean())
            samples.append(
                a[
                    np.arange(9)[None, :, None], rng.integers(10, size=(10000, 9, 10))
                ].mean(axis=(1, 2))
            )
        diff = means[1] - means[0]
        lo, hi = np.percentile(samples[1] - samples[0], [2.5, 97.5])
        summaries.append(
            {
                "pair": pair,
                "measure": metric,
                "control": means[0],
                "level3": means[1],
                "difference": diff,
                "lower": lo,
                "upper": hi,
            }
        )
        ax.plot([lo, hi], [i, i], color=colors[i], lw=3)
        ax.scatter(diff, i, c=colors[i], s=106, zorder=3, edgecolors="white", lw=1)
        fmt = "+.2f" if j else "+.1f"
        ax.text(
            diff,
            i - 0.19,
            format(diff, fmt),
            ha="center",
            color=colors[i],
            weight="bold",
            size=12,
        )
    ax.set_xticks(ticks)
    ax.set_yticks(range(3), models if not j else [""] * 3)
    ax.set(ylim=(2.44, -0.54), xlim=(ticks[0] - 0.05 * ticks[-1], 1.06 * ticks[-1]))
    clean(ax)
    ax.grid(axis="x", color=grid)
    ax.axvline(0, color=slate, lw=1.3, ls="--")
pd.DataFrame(summaries).to_csv(root / "contrasts.csv", index=False)
msg(
    0.036,
    0.122,
    "Dots show average differences. Lines show 95% bootstrap intervals from 10,000 resamples within each model, target and level.",
    12,
    ink,
    "bold",
)
msg(
    0.036,
    0.077,
    "The same nine symptom assignments and one base case are held fixed. The intervals reflect session variation and may be narrow when all 10 outcomes agree.",
    11,
)
msg(
    0.036,
    0.038,
    "Mistral and Qwen use a Mistral Nemo therapist. Both roles use Llama 3.1 in the third pairing. The two measures use different scales.",
    11,
)
finish(fig, "12-contrasts", title, desc)
pilot = pd.read_csv("data/saia_patient_v6_PzpsJyfJ/saia/paired.csv")
assert len(pilot) == 210 and set(pilot.injected_symptom) == set(sym + ["none"])
assert not set(ss.session_id) & (
    set(pilot.session_id_qwen) | set(pilot.session_id_mistral)
)
title = "Pilot only   /   DeepSeek item ratings"
desc = "Earlier 20 conversations, excluded from the 540 replications. Each column represents one session. Outlined cells show mapped targets."
fig, msg = page(
    title, desc, section="SEPARATE PILOT     •     DEEPSEEK V4.1 FLASH", h=10.4
)
plabels = [
    "Reported sadness",
    "Inner tension",
    "Reduced sleep",
    "Reduced appetite",
    "Concentration",
    "Lassitude",
    "Inability to feel",
    "Pessimistic thoughts",
    "Suicidal thoughts",
    "Feeling anxious",
    "Uncontrollable worry",
    "Excessive worrying",
    "Trouble relaxing",
    "Restlessness",
    "Irritability",
    "Feeling afraid",
    "Anxiety frequency",
    "Anxiety intensity",
    "Avoidance",
    "Work or home impact",
    "Social impact",
]
for i, model in enumerate(["mistral", "qwen"]):
    x = 0.224 + 0.377 * i
    headings(msg, i, x, y=0.766)
    ax = fig.add_axes([x, 0.125, 0.354, 0.551])
    ax.set(xlim=(0, 10), ylim=(22, 0))
    ax.axis("off")
    for c, col in enumerate(["Ctrl"] + short):
        ax.text(
            c + 0.5, -0.4, col, ha="center", weight="bold", color=slate, fontsize=10
        )
    for r, item in enumerate(pilot["item"].unique()):
        sub = pilot[pilot["item"] == item].set_index("injected_symptom")
        key = sub.instrument.iloc[0]
        y = r + {"madrs": 0, "gad7": 0.5, "oasis": 1}[key]
        high = {"madrs": 6, "gad7": 3, "oasis": 4}[key]
        if i == 0:
            ax.text(
                -0.22,
                y + 0.5,
                plabels[r],
                ha="right",
                va="center",
                fontsize=11,
                color=ink,
            )
            if r in [0, 9, 16]:
                ax.text(
                    -5.3,
                    y + 0.6,
                    {"madrs": "MADRS", "gad7": "GAD-7", "oasis": "OASIS"}[key],
                    fontsize=11,
                    weight="bold",
                    color="#00746b",
                )
                ax.text(-5.3, y + 1.6, "0–" + str(high), color=slate, size=11)
        for c, cond in enumerate(["none"] + sym):
            record = sub.loc[cond]
            val = record["score_" + model]
            na = pd.isna(val)
            fc = (
                muted
                if na
                else "#cbdae7"
                if val == 0
                else snsmap(0.13 + 0.87 * val / high)
            )
            ax.add_patch(
                Rectangle(
                    (c + 0.025, y + 0.043),
                    0.95,
                    0.914,
                    fc=fc,
                    ec=orange if record.is_target else "none",
                    lw=2,
                )
            )
            ax.text(
                c + 0.5,
                y + 0.5,
                "–" if na else str(int(val)),
                va="center",
                ha="center",
                color=slate if na else "white" if val / high >= 0.5 else ink,
                size=11,
                weight="bold",
            )
msg(
    0.036,
    0.071,
    "Dash    /    Insufficient evidence          Blue    /    Score of zero          Teal    /    Above zero, shaded by fraction of scale maximum",
    12,
    ink,
    "bold",
)
msg(
    0.036,
    0.033,
    "Ctrl = control, Joy = loss of interest, Food = appetite change, Motor = psychomotor change, Death = thoughts of death or self-harm. Observer-only item excluded.",
    11,
)
finish(fig, "13-pilot", title, desc)
pdf.close()
(root / "pages.json").write_text(json.dumps(pages, indent=2))
