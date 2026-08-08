"""Generate backtest charts for the RUN_REPORT."""
from __future__ import annotations

import matplotlib
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import pandas as pd

from gefcom_price_project.backtest import walk_forward_backtest
from gefcom_price_project.data_loader import load_dataset

# ── Styling ────────────────────────────────────────────────────────────
matplotlib.rcParams.update({
    "figure.facecolor": "white",
    "axes.facecolor": "#f8f9fa",
    "axes.grid": True,
    "grid.alpha": 0.3,
    "font.size": 10,
    "axes.titlesize": 13,
})

COLORS = {
    "positive": "#2e7d32",  # dark green
    "negative": "#c62828",  # dark red
    "zero": "#bdbdbd",       # gray
    "cumulative": "#1565c0", # blue
}

# ── Load data ──────────────────────────────────────────────────────────
raw = load_dataset("gefcom_dataset.csv")
result = walk_forward_backtest(
    raw,
    backtest_days=30,
    min_train_days=365,
    quantiles=(0.1, 0.25, 0.5, 0.75, 0.9),
    strategy_quantile="q75",
    threshold=0.05,
    random_state=42,
    apply_strategy=True,
)

# ── Helper: colour each bar/point by sign ──────────────────────────────
def sign_colours(series: pd.Series):
    return [COLORS["positive"] if v > 0 else COLORS["negative"] if v < 0 else COLORS["zero"]
            for v in series]

# ── Figure layout ──────────────────────────────────────────────────────
fig, axes = plt.subplots(3, 1, figsize=(18, 12), sharex=True)
fig.tight_layout(pad=4.0)

ts = result["timestamp"]

# ── Chart 1: Per‑hour savings ($) ──────────────────────────────────────
ax1 = axes[0]
colors1 = sign_colours(result["savings"])
ax1.bar(range(len(result)), result["savings"] / 1e3, color=colors1,
        width=0.8, linewidth=0)
# Cumulative overlay
cum_save = result["savings"].cumsum() / 1e6
ax1_twin = ax1.twinx()
ax1_twin.plot(range(len(result)), cum_save, color=COLORS["cumulative"],
              linewidth=1.5, alpha=0.85)
ax1_twin.set_ylabel("Cumulative savings (M $)", color=COLORS["cumulative"])
ax1_twin.tick_params(axis="y", labelcolor=COLORS["cumulative"])

ax1.set_ylabel("Savings (k $)")
ax1.set_title("Per‑hour Savings  (signal=1 → pre‑buy,  signal=0 → no action)")
ax1.axhline(0, color="black", linewidth=0.5)

# ── Chart 2: Price difference  (actual − reference) ────────────────────
ax2 = axes[1]
price_diff = result["price_diff"]
colors2 = sign_colours(price_diff)
ax2.bar(range(len(result)), price_diff, color=colors2, width=0.8, linewidth=0)
ax2.set_ylabel("Price diff. ($/MWh)")
ax2.set_title("Per‑hour Price Difference  actual − reference  (only pre‑buy hours)")
ax2.axhline(0, color="black", linewidth=0.5)

# ── Chart 3: Price difference %  (relative to reference) ───────────────
ax3 = axes[2]
price_diff_pct = result["price_diff_pct"] * 100  # → percentage
colors3 = sign_colours(price_diff_pct)
ax3.bar(range(len(result)), price_diff_pct, color=colors3, width=0.8, linewidth=0)
ax3.set_ylabel("Price diff. (%)")
ax3.set_title("Per‑hour Price Difference %  (actual−ref)/ref  (only pre‑buy hours)")
ax3.axhline(0, color="black", linewidth=0.5)

# ── X‑axis formatting ──────────────────────────────────────────────────
# Place ticks at midnight of each day
midnights = result[result["hour"] == 0]
tick_positions = midnights.index.tolist()
tick_labels = [t.strftime("%m-%d") for t in midnights["timestamp"]]

for ax in axes:
    ax.set_xticks(tick_positions)
    ax.set_xticklabels(tick_labels, rotation=45, ha="right", fontsize=8)
    ax.set_xlim(-1, len(result))

axes[-1].set_xlabel("Date (2013)")

# ── Legend (manual) ────────────────────────────────────────────────────
from matplotlib.patches import Patch
legend_elements = [
    Patch(facecolor=COLORS["positive"], label="Positive (saved / actual>ref)"),
    Patch(facecolor=COLORS["negative"], label="Negative (overpaid / actual<ref)"),
    Patch(facecolor=COLORS["zero"], label="Zero (no pre‑buy)"),
]
axes[0].legend(handles=legend_elements, loc="upper left", fontsize=8)

# ── Stats annotation ───────────────────────────────────────────────────
total_save_m = result["savings"].sum() / 1e6
correct_rate = (result[result["signal"] > 0]["savings"] > 0).mean()
fig.suptitle(
    f"30‑Day Backtest  (2013‑11‑18 → 2013‑12‑17)    "
    f"Total savings: ${total_save_m:.2f}M    "
    f"Pre‑buy correct rate: {correct_rate:.1%}    "
    f"Strategy: q75 + 5% threshold",
    fontsize=14, y=1.01,
)

# ── Save ───────────────────────────────────────────────────────────────
out_path = "backtest_charts.png"
fig.savefig(out_path, dpi=150, bbox_inches="tight")
print(f"Saved → {out_path}")
plt.close(fig)
