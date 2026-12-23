"""Entry point for a toy illustration on synthetic data.

Run from the repo root with: python3 src/run_demo.py

It builds one synthetic multi-session trace with a fixed seed, replays it
against a write-all, LRU host KV cache at several capacities, prints a short
summary, and writes results/results.json and results/figure.png.

The simulation and all reported numbers use only the standard library.
The figure uses matplotlib when it is installed and otherwise falls back to
a small built-in PNG writer (src/png_plot.py). results.json does not depend
on which renderer is used.

Inspired by Zhang et al., "KV Revisit --- Write Less, Reuse More on
Multi-User Ascend Appliances" (arXiv:2612.36911). This is a diagnostic of
the problem setting only. It shows what this toy does, nothing more.
"""

import bisect
import json
import math
import os
import sys

try:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
except ImportError:  # matplotlib (or its numpy dependency) is not installed
    plt = None

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import png_plot  # noqa: E402
from toy_cache import CONFIG, make_trace, replay, summarize  # noqa: E402

SEED = 7                              # fixed seed for the synthetic trace
MAIN_CAP = 1024                       # capacity used for the headline numbers
SWEEP = [256, 512, 1024, 2048, 4096]  # host cache capacities in blocks
PANEL_A_CAPS = [(512, "s--"), (1024, "o-"), (4096, "^:")]
EDGES = [10 ** (-2 + 3.5 * i / 14) for i in range(15)]  # log bins, 0.01 to ~31.6


def binned_reuse(res, capacity, edges, min_count=5):
    """Mean fraction of the previous prefix reused, binned by distance / capacity."""
    n_bins = len(edges) - 1
    sums, counts = [0.0] * n_bins, [0] * n_bins
    for d, r, n in zip(res["dist"], res["reused"], res["needed"]):
        x = max(d / capacity, edges[0])
        b = bisect.bisect_right(edges, x) - 1
        if 0 <= b < n_bins:
            sums[b] += r / n
            counts[b] += 1
    centers, means = [], []
    for b in range(n_bins):
        if counts[b] >= min_count:
            centers.append(math.sqrt(edges[b] * edges[b + 1]))
            means.append(sums[b] / counts[b])
    return centers, means


def clean(v):
    """Round a number for JSON, or mark it as not available."""
    if isinstance(v, float) and math.isnan(v):
        return "n/a"
    return round(float(v), 4)


def make_figure_mpl(runs, stats, path):
    """Two panels with matplotlib. Left: reuse vs normalized distance. Right: sweep."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.5, 4.2), dpi=120)

    for cap, style in PANEL_A_CAPS:
        cx, cy = binned_reuse(runs[cap], cap, EDGES)
        ax1.plot(cx, cy, style, color="black", markerfacecolor="white",
                 label=f"capacity {cap}")
    ax1.axvline(1.0, color="gray", linestyle="--", linewidth=1)
    ax1.set_xscale("log")
    ax1.set_ylim(-0.03, 1.05)
    ax1.set_xlabel("revisit distance / capacity (pool blocks)")
    ax1.set_ylabel("fraction of previous prefix reused")
    ax1.set_title("Reuse vs revisit distance", fontsize=10)
    ax1.legend(fontsize=8, loc="lower left")

    caps = [s["capacity"] for s in stats]
    ax2.plot(caps, [s["reuse_frac"] for s in stats], "o-", color="black",
             markerfacecolor="white", label="prefix blocks reused")
    ax2.plot(caps, [s["waste_frac"] for s in stats], "s--", color="black",
             label="writes evicted unread")
    ax2.set_xscale("log", base=2)
    ax2.set_ylim(-0.03, 1.05)
    ax2.set_xlabel("host cache capacity (blocks)")
    ax2.set_ylabel("fraction")
    ax2.set_title("Capacity sweep, write-all + LRU", fontsize=10)
    ax2.legend(fontsize=8)

    fig.suptitle("Toy shared KV host cache (synthetic data)", fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def make_figure_fallback(runs, stats, path):
    """The same two panels drawn with the standard-library PNG writer."""
    cv = png_plot.Canvas(1000, 560)
    cv.text(500, 22, "Toy shared KV host cache (synthetic data)", scale=2,
            anchor="center")
    y_vals = [0.0, 0.25, 0.5, 0.75, 1.0]
    y_labs = ["0", "0.25", "0.5", "0.75", "1"]

    a = png_plot.Axes(cv, (90, 70, 460, 460), xlim=(EDGES[0], EDGES[-1]),
                      ylim=(-0.03, 1.05))
    a.axvline(1.0)
    entries = []
    for cap, style in PANEL_A_CAPS:
        cx, cy = binned_reuse(runs[cap], cap, EDGES)
        a.plot(cx, cy, style, open_marker=True)
        entries.append((style, True, f"capacity {cap}"))
    a.frame()
    a.xticks([0.01, 0.1, 1.0, 10.0], ["0.01", "0.1", "1", "10"])
    a.yticks(y_vals, y_labs)
    a.xlabel("revisit distance / capacity (pool blocks)")
    a.ylabel("fraction of previous prefix reused")
    a.title("Reuse vs revisit distance")
    a.legend(entries)

    caps = [s["capacity"] for s in stats]
    b = png_plot.Axes(cv, (590, 70, 960, 460), xlim=(caps[0] / 1.3, caps[-1] * 1.3),
                      ylim=(-0.03, 1.05))
    b.plot(caps, [s["reuse_frac"] for s in stats], "o-", open_marker=True)
    b.plot(caps, [s["waste_frac"] for s in stats], "s--", open_marker=False)
    b.frame()
    b.xticks(caps, [str(c) for c in caps])
    b.yticks(y_vals, y_labs)
    b.xlabel("host cache capacity (blocks)")
    b.ylabel("fraction")
    b.title("Capacity sweep, write-all + LRU")
    b.legend([("o-", True, "prefix blocks reused"),
              ("s--", False, "writes evicted unread")])

    cv.save(path)


def main():
    """Run the toy, print a summary, and save JSON plus a figure."""
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    out_dir = os.path.join(root, "results")
    os.makedirs(out_dir, exist_ok=True)

    events = make_trace(SEED, CONFIG)
    runs = {cap: replay(events, cap) for cap in SWEEP}
    stats = [summarize(runs[cap], cap) for cap in SWEEP]
    main_s = stats[SWEEP.index(MAIN_CAP)]

    results = {
        "capacity_blocks": MAIN_CAP,
        "n_returns": main_s["n_returns"],
        "full_hit_dist_below": clean(main_s["full_hit_below"]),
        "full_hit_dist_above": clean(main_s["full_hit_above"]),
        "p_below_after_below": clean(main_s["p_below_after_below"]),
        "p_below_after_above": clean(main_s["p_below_after_above"]),
        "waste_frac": clean(main_s["waste_frac"]),
        "waste_frac_prev_below": clean(main_s["waste_frac_below"]),
        "waste_frac_prev_above": clean(main_s["waste_frac_above"]),
        "reuse_frac_cap256": clean(stats[0]["reuse_frac"]),
        "reuse_frac_cap4096": clean(stats[-1]["reuse_frac"]),
    }
    with open(os.path.join(out_dir, "results.json"), "w") as f:
        json.dump(results, f, indent=2)

    fig_path = os.path.join(out_dir, "figure.png")
    if plt is not None:
        make_figure_mpl(runs, stats, fig_path)
        renderer = "matplotlib"
    else:
        make_figure_fallback(runs, stats, fig_path)
        renderer = "built-in PNG writer (matplotlib not installed)"

    print("Toy shared KV host cache, synthetic data, seed", SEED)
    print(f"prompts in trace: {len(events)}")
    print(f"capacity {MAIN_CAP} blocks, returns: {main_s['n_returns']}")
    print("  full prefix hit, distance below capacity:",
          results["full_hit_dist_below"])
    print("  full prefix hit, distance above capacity:",
          results["full_hit_dist_above"])
    print("  P(next distance below cap | last below):",
          results["p_below_after_below"])
    print("  P(next distance below cap | last above):",
          results["p_below_after_above"])
    print("  writes evicted unread (all / last below / last above):",
          results["waste_frac"], results["waste_frac_prev_below"],
          results["waste_frac_prev_above"])
    print("capacity sweep (capacity, reuse frac, unread-evicted frac):")
    for s in stats:
        print(f"  {s['capacity']:5d}  {s['reuse_frac']:.3f}  {s['waste_frac']:.3f}")
    print(f"figure renderer: {renderer}")
    print("wrote results/results.json and results/figure.png")


if __name__ == "__main__":
    main()
