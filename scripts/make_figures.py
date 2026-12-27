"""Rebuild every figure in docs/img from results/. Each figure is written in a light and a dark version.

python scripts/make_figures.py
"""

import json
import re
from pathlib import Path

import chess
import chess.svg
import matplotlib

matplotlib.use("svg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "docs" / "img"
RESULTS = json.loads((ROOT / "results" / "results.json").read_text(encoding="utf-8"))
THEMES = {
    "light": dict(
        surface="#ffffff",
        text="#191919",
        muted="#666666",
        grid="#e4e4e4",
        blue="#257de0",
        orange="#f47230",
        card="#f6f8fa",
        line="#c9ced4",
    ),
    "dark": dict(
        surface="#0d1117",
        text="#efefef",
        muted="#9c9c9c",
        grid="#2b3138",
        blue="#338ced",
        orange="#e76624",
        card="#161b22",
        line="#3d444d",
    ),
}


def _style(t):
    plt.rcParams.update(
        {
            "svg.fonttype": "none",
            "svg.hashsalt": "chessmind",
            "font.family": "sans-serif",
            "font.sans-serif": ["Segoe UI", "Helvetica Neue", "Arial", "DejaVu Sans"],
            "font.size": 12,
            "figure.facecolor": t["surface"],
            "axes.facecolor": t["surface"],
            "savefig.facecolor": t["surface"],
            "text.color": t["text"],
            "axes.labelcolor": t["muted"],
            "xtick.color": t["muted"],
            "ytick.color": t["muted"],
            "axes.edgecolor": t["grid"],
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.color": t["grid"],
            "grid.linewidth": 0.8,
            "axes.axisbelow": True,
        }
    )


def _save(fig, name, mode):
    fig.savefig(OUT / f"{name}-{mode}.svg", metadata={"Date": None})
    plt.close(fig)


def ablation(mode, t):
    rows = RESULTS["ablation"]["rows"]
    fig, ax = plt.subplots(figsize=(8.4, 3.1), layout="constrained")
    y = range(len(rows))[::-1]
    x = [r["top1"] for r in rows]
    ax.scatter(x, list(y), s=110, color=t["blue"], edgecolor=t["surface"], linewidth=2, zorder=2)
    for i, (xi, yi) in enumerate(zip(x, y)):
        gain = f"  (+{xi - x[i - 1]:.2f})" if i else ""
        ax.text(xi + 0.07, yi, f"{xi:.2f}{gain}", va="center", color=t["text"])
    ax.set_yticks(list(y), [r["name"] for r in rows], color=t["text"])
    ax.set(xlim=(54, 57), ylim=(-0.6, len(rows) - 0.4), xlabel="Top-1 after 10 million positions, single look (%)")
    ax.grid(axis="y", visible=False)
    ax.spines["left"].set_visible(False)
    ax.tick_params(length=0)
    _save(fig, "ablation", mode)


def scaling(mode, t):
    g = RESULTS["generations"]
    x = [r["positions_m"] for r in g]
    fig, axes = plt.subplots(1, 2, figsize=(8.8, 3.2), layout="constrained")
    ax = axes[0]
    ax.plot(x, [r["top1"] for r in g], color=t["blue"], lw=2, marker="o", ms=9, mec=t["surface"], mew=2)
    for r, dx, dy in zip(g, (8, 10, -8), (-14, -14, 8)):
        ax.annotate(
            f"{r['top1']:.2f}",
            (r["positions_m"], r["top1"]),
            xytext=(dx, dy),
            textcoords="offset points",
            ha="left" if dx > 0 else "right",
        )
    ax.set_title("Agreement with Leela's search, top-1 (%)", loc="left", fontsize=12, color=t["text"])
    ax.set(ylim=(59, 65), xlim=(60, 520), xlabel="Positions seen (millions)")
    ax = axes[1]
    ax.axhline(0, color=t["muted"], lw=1.2)
    ax.errorbar(
        x,
        [r["elo_vs_t1"] for r in g],
        yerr=[r["elo_error"] for r in g],
        color=t["blue"],
        lw=2,
        marker="o",
        ms=9,
        mec=t["surface"],
        mew=2,
        elinewidth=1.5,
        capsize=3,
    )
    for r, dx, dy in zip(g, (12, 12, -10), (-4, -16, 12)):
        ax.annotate(
            f"{r['elo_vs_t1']:+d}".replace("-", "\u2212"),
            (r["positions_m"], r["elo_vs_t1"]),
            xytext=(dx, dy),
            textcoords="offset points",
            ha="left" if dx > 0 else "right",
        )
    ax.set_title("Elo against Leela T1-256x10, no search", loc="left", fontsize=12, color=t["text"])
    ax.set(ylim=(-160, 60), xlim=(60, 520), xlabel="Positions seen (millions)")
    for ax in axes:
        ax.tick_params(length=0)
        ax.grid(axis="x", visible=False)
    _save(fig, "scaling", mode)


def lookahead(mode, t):
    """The idea in one picture: move, reply, follow-up, all inside a single forward pass."""
    board = chess.Board("rnbq1rk1/pppn1ppp/4p3/3pP3/1b1P4/2NB1N2/PPP2PPP/R1BQK2R w KQ - 0 1")
    steps = [("What it sees", "one position", None)]
    for uci, title, note in (
        ("d3h7", "A: my move", "12 candidates"),
        ("g8h7", "B: the reply", "4 per move"),
        ("f3g5", "C: my follow-up", "3 per reply"),
    ):
        steps.append((title, note, uci))
    size, gap, top = 190, 44, 58
    width, height = 4 * size + 3 * gap + 40, top + size + 128
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink" viewBox="0 0 {width} {height}" font-family="Segoe UI, Helvetica, Arial, sans-serif">',
        "<title>One forward pass considers 12 moves, 4 replies to each and 3 follow-ups to each reply, then folds the values back</title>",
        f'<rect width="{width}" height="{height}" fill="{t["surface"]}"/>',
        f'<defs><marker id="a" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path d="M0 0L10 5L0 10z" fill="{t["blue"]}"/></marker>'
        f'<marker id="b" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path d="M0 0L10 5L0 10z" fill="{t["orange"]}"/></marker></defs>',
    ]
    colours = {
        "square light": "#eceef1",
        "square dark": "#a9b4c2",
        "square light lastmove": "#bcd7f7",
        "square dark lastmove": "#84b9f3",
    }
    for i, (title, note, uci) in enumerate(steps):
        x, move = 20 + i * (size + gap), None
        if uci:
            move = chess.Move.from_uci(uci)
            assert move in board.legal_moves
            board.push(move)
        svg = chess.svg.board(board, size=size, coordinates=False, lastmove=move, colors=colours)
        svg = re.sub(r'(id|href)="(#?)([\w-]+)"', rf'\1="\g<2>s{i}-\3"', svg)  # ids must be unique in the combined file
        svg = re.sub(r"url\(#([\w-]+)\)", rf"url(#s{i}-\1)", svg)
        parts += [
            f'<text x="{x}" y="26" font-size="17" font-weight="600" fill="{t["text"]}">{title}</text>',
            f'<text x="{x}" y="46" font-size="13.5" fill="{t["muted"]}">{note}</text>',
            svg.replace("<svg ", f'<svg x="{x}" y="{top}" ', 1),
        ]
        if i:
            parts.append(
                f'<path d="M{x - gap + 7} {top + size / 2}H{x - 7}" stroke="{t["blue"]}" stroke-width="2.5" marker-end="url(#a)"/>'
            )
    y = top + size + 14
    centre = lambda i: 20 + i * (size + gap) + size / 2
    for i, label in ((3, "best follow-up"), (2, "worst reply for me")):
        a, b = centre(i) - 12, centre(i - 1) + 12
        parts += [
            f'<path d="M{a} {y}C{a} {y + 44} {b} {y + 44} {b} {y + 3}" fill="none" stroke="{t["orange"]}" stroke-width="2.5" marker-end="url(#b)"/>',
            f'<text x="{(a + b) / 2}" y="{y + 54}" font-size="13.5" text-anchor="middle" fill="{t["muted"]}">{label}</text>',
        ]
    a, b = centre(1) - 12, centre(0) + 12
    parts += [
        f'<path d="M{a} {y}C{a} {y + 44} {b} {y + 44} {b} {y + 3}" fill="none" stroke="{t["orange"]}" stroke-width="2.5" marker-end="url(#b)"/>',
        f'<text x="{(a + b) / 2}" y="{y + 54}" font-size="13.5" text-anchor="middle" fill="{t["muted"]}">policy and value</text>',
        f'<text x="{width / 2}" y="{height - 16}" font-size="15" text-anchor="middle" fill="{t["text"]}">204 imagined moves per position, one forward pass, no search</text>',
        "</svg>",
    ]
    (OUT / f"lookahead-{mode}.svg").write_text("\n".join(parts), encoding="utf-8", newline="\n")


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    for mode, theme in THEMES.items():
        _style(theme)
        for figure in (ablation, scaling, lookahead):
            figure(mode, theme)
