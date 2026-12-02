"""Draw the football figures of the paper from the saved results.

Reads results/scores_coupled.csv and results/scores_independent.csv (written by
fit_and_predict.py) and writes figures/football_scores.png, the coupled model's scores by
group, and figures/football_diffs.png, each nation's score under the coupled
model against its score under the independent model.
"""

import matplotlib.pyplot as plt
import pandas as pd

import community_hierarchy as ch

# The paper's colours for groups G1-G12 of the coupled fit (by region and strength),
# G1 being the group with the lowest mean score.
COLORS = ["#880e4f", "#558b2f", "#5d3a1a", "#1565c0", "#039be5", "#880e4f",
          "#0277bd", "#33691e", "#e07820", "#ffc107", "#7f0000", "#4a148c"]

coupled = pd.read_csv("results/scores_coupled.csv")
independent = pd.read_csv("results/scores_independent.csv")

# Scores by group under the coupled model, with the package's plot.
ch.plot_node_properties(coupled, colors=COLORS, output_filename="figures/football_scores.png")

# Coupled against independent score, one point per nation.
df = coupled.merge(independent[["node", "score_mean"]], on="node",
                   suffixes=("_coupled", "_independent"))

# Group colors to match scatter plot of coupled inferences
group_order = coupled.groupby("group").score_mean.mean().sort_values().index
color_of = dict(zip(group_order, COLORS))
df["color"] = df.group.map(color_of)

fig, ax = plt.subplots(figsize=(3.4, 3.4))
ax.scatter(df.score_mean_independent, df.score_mean_coupled, s=12, c=df.color, alpha=0.6,
           linewidths=0)

# The diagonal: points above it are raised by their group in the coupled model.
lo = df[["score_mean_independent", "score_mean_coupled"]].min().min() - 0.3
hi = df[["score_mean_independent", "score_mean_coupled"]].max().max() + 0.3
ax.plot([lo, hi], [lo, hi], color="#999999", lw=0.8, ls="--", zorder=1)

# The nations labelled in the paper, each with the side its label goes on: below
# right (+1) or above left (-1) of the point.
LABELS = {"Spain": +1, "Argentina": -1, "Morocco": +1, "Iran": +1,
          "New_Zealand": +1, "New_Caledonia": -1, "Czech_Republic": -1}
for node, side in LABELS.items():
    row = df[df.node == node].iloc[0]

    name = "Czechia" if node == "Czech_Republic" else node.replace("_", " ") # Rename Czechia
    
    ax.annotate(name, xy=(row.score_mean_independent, row.score_mean_coupled),
                xytext=(row.score_mean_independent + 0.5 * side, # Offset labels
                        row.score_mean_coupled - 0.5 * side),
                ha="left" if side > 0 else "right", va="top" if side > 0 else "bottom",
                fontsize=7, arrowprops=dict(arrowstyle="-", color="#555555", lw=0.5))

ax.set_xlabel("Independent model score")
ax.set_ylabel("Coupled model score")
ax.set_xlim(lo, hi)
ax.set_ylim(lo, hi)
ax.set_aspect("equal")
ax.spines[["top", "right"]].set_visible(False)
fig.savefig("figures/football_diffs.png", dpi=300, bbox_inches="tight")
