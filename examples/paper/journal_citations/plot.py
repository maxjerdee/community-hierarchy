"""Draw the journal-citation figure of the paper from the saved results.

Reads results/scores_coupled.csv (written by fit.py) and writes
figures/journal_scores.png, the journals' scores by group.
"""

import pandas as pd

import community_hierarchy as ch

# The paper's colours for groups G1-G17 of the fit (one hue per field), G1 being the
# group with the lowest mean score.
COLORS = ["#9ecae1", "#bc8f6f", "#01665e", "#f16913", "#f3dc72", "#a1d99b",
          "#4292c6", "#d4a300", "#238b45", "#9e9ac8", "#8c510a", "#08519c",
          "#54278f", "#fb8072", "#9a9a9a", "#3a3a3a", "#d7191c"]

# Scores by group, with the package's plot.
scores = pd.read_csv("results/scores_coupled.csv")
ch.plot_node_properties(scores, colors=COLORS, output_filename="figures/journal_scores.png")
