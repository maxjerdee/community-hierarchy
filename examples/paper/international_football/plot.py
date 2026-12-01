"""International football: the paper figures, from the output of fit.py.

Reads:    results/scores_coupled.csv  [+ results/scores_independent.csv for --diffs]
          data/football.gml
Outputs:  figures/football_scores.{png,pdf}  scores by group
          figures/football_diffs.{png,pdf}   coupled vs independent scores  (--diffs)
Run with:
    python plot.py [--diffs]

Each group is coloured by its region, as in the paper; the strongest nation of
each is named.
"""

import sys
from collections import Counter
from pathlib import Path

import networkx as nx
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

import community_hierarchy as ch
import matplotlib.patheffects as pe

HERE = Path(__file__).parent
DATA = HERE / "data"
RESULTS = HERE / "results"
FIGURES = HERE / "figures"
FIGURES.mkdir(exist_ok=True)

GAP = 4.3  # gap between groups, in node spacings
FS = 8

SHORT_NAME = {
    "United States": "USA",
    "Bosnia and Herzegovina": "Bosnia",
    "Trinidad and Tobago": "T&T",
    "Dominican Republic": "Dom. Rep.",
    "Turks and Caicos Islands": "Turks & Caicos",
    "United States Virgin Islands": "USVI",
    "British Virgin Islands": "BVI",
    "Antigua and Barbuda": "Antigua",
    "Saint Kitts and Nevis": "St. Kitts",
    "Saint Vincent and the Grenadines": "St. Vincent",
    "São Tomé and Príncipe": "S. Tomé",
    "Central African Republic": "CAR",
    "South Africa": "S. Africa",
    "South Korea": "S. Korea",
    "North Korea": "N. Korea",
    "Saudi Arabia": "Saudi Arabia",
    "United Arab Emirates": "UAE",
    "Republic of Ireland": "Ireland",
    "American Samoa": "Am. Samoa",
    "Papua New Guinea": "PNG",
    "Solomon Islands": "Solomon Is.",
    "Cook Islands": "Cook Is.",
    "New Caledonia": "N. Caledonia",
}

# ── Region/confederation-based color & label assignment ──────────────────────
# Color families: blue=UEFA, orange-red=CAF, crimson=CONCACAF, green=AFC,
#                 teal=OFC, gold=global-elite.  Darker shade → higher skill.

_CONF_LOOKUP: dict[str, str] = {}
for _n in [
    "Albania","Andorra","Armenia","Austria","Azerbaijan","Belarus","Belgium",
    "Bosnia and Herzegovina","Bulgaria","Croatia","Cyprus","Czech Republic",
    "Denmark","England","Estonia","Faroe Islands","Finland","France","Georgia",
    "Germany","Gibraltar","Greece","Hungary","Iceland","Republic of Ireland",
    "Israel","Italy","Kazakhstan","Kosovo","Latvia","Liechtenstein","Lithuania",
    "Luxembourg","Malta","Moldova","Montenegro","Netherlands","North Macedonia",
    "Northern Ireland","Norway","Poland","Portugal","Romania","Russia",
    "San Marino","Scotland","Serbia","Slovakia","Slovenia","Spain","Sweden",
    "Switzerland","Turkey","Ukraine","Wales",
]: _CONF_LOOKUP[_n] = "UEFA"

for _n in [
    "Algeria","Angola","Benin","Botswana","Burkina Faso","Burundi","Cameroon",
    "Cape Verde","Central African Republic","Chad","Comoros","Congo","DR Congo",
    "Djibouti","Egypt","Equatorial Guinea","Eritrea","Eswatini","Ethiopia",
    "Gabon","Gambia","Ghana","Guinea","Guinea-Bissau","Ivory Coast","Kenya",
    "Lesotho","Liberia","Libya","Madagascar","Malawi","Mali","Mauritania",
    "Mauritius","Morocco","Mozambique","Namibia","Niger","Nigeria","Rwanda",
    "São Tomé and Príncipe","Senegal","Seychelles","Sierra Leone","Somalia",
    "South Africa","South Sudan","Sudan","Tanzania","Togo","Tunisia","Uganda",
    "Zambia","Zimbabwe",
]: _CONF_LOOKUP[_n] = "CAF"

for _n in [
    "Argentina","Bolivia","Brazil","Chile","Colombia","Ecuador",
    "Paraguay","Peru","Uruguay","Venezuela",
]: _CONF_LOOKUP[_n] = "CONMEBOL"

_CARIBBEAN = {
    "Anguilla","Antigua and Barbuda","Aruba","Bahamas","Barbados","Bermuda",
    "Bonaire","British Virgin Islands","Cayman Islands","Cuba","Curaçao",
    "Dominica","Dominican Republic","French Guiana","Grenada","Guadeloupe",
    "Guyana","Haiti","Jamaica","Martinique","Montserrat","Puerto Rico",
    "Saint Kitts and Nevis","Saint Lucia","Saint Martin",
    "Saint Vincent and the Grenadines","Sint Maarten","Suriname",
    "Trinidad and Tobago","Turks and Caicos Islands","United States Virgin Islands",
}
_CENTRAL_AMERICA = {
    "Belize","Costa Rica","El Salvador","Guatemala","Honduras","Nicaragua","Panama",
}
_NORTH_AMERICA = {"Canada","Mexico","United States"}

for _n in [
    "Anguilla","Antigua and Barbuda","Aruba","Bahamas","Barbados","Belize",
    "Bermuda","Bonaire","British Virgin Islands","Canada","Cayman Islands",
    "Costa Rica","Cuba","Curaçao","Dominica","Dominican Republic","El Salvador",
    "French Guiana","Grenada","Guadeloupe","Guatemala","Guyana","Haiti",
    "Honduras","Jamaica","Martinique","Mexico","Montserrat","Nicaragua","Panama",
    "Puerto Rico","Saint Kitts and Nevis","Saint Lucia","Saint Martin",
    "Saint Vincent and the Grenadines","Sint Maarten","Suriname",
    "Trinidad and Tobago","Turks and Caicos Islands","United States",
    "United States Virgin Islands",
]: _CONF_LOOKUP[_n] = "CONCACAF"

for _n in [
    "Afghanistan","Australia","Bahrain","Bangladesh","Bhutan","Brunei",
    "Cambodia","China","Chinese Taipei","Taiwan","Guam","Hong Kong","India",
    "Indonesia","Iran","Iraq","Japan","Jordan","Kuwait","Kyrgyzstan","Laos",
    "Lebanon","Macau","Malaysia","Maldives","Mongolia","Myanmar","Nepal",
    "North Korea","Oman","Pakistan","Palestine","Philippines","Qatar",
    "Saudi Arabia","Singapore","South Korea","Sri Lanka","Syria","Tajikistan",
    "Thailand","Timor-Leste","Turkmenistan","United Arab Emirates","Uzbekistan",
    "Vietnam","Yemen",
]: _CONF_LOOKUP[_n] = "AFC"

for _n in [
    "American Samoa","Cook Islands","Fiji","New Caledonia","New Zealand",
    "Papua New Guinea","Samoa","Solomon Islands","Tahiti","Tonga","Vanuatu",
]: _CONF_LOOKUP[_n] = "OFC"

# Palettes ordered dark→light (high skill → low skill within each confederation)
# CAF trends orange (top) → yellow (bottom) for clear label contrast across groups
# Americas (CONMEBOL + CONCACAF) share a unified red→purple ramp, ranked jointly
_CONF_PALETTES: dict[str, list[str]] = {
    "UEFA":     ["#ffc107","#e07820"],        # Europe I gold, Europe II orange
    "CAF":      ["#0277bd","#039be5","#1565c0","#1a0070"],  # cool steel → indigo (Africa I dark blue)
    "AFC":      ["#33691e","#558b2f","#8bc34a","#c5e1a5"],  # B1: olive family (2 groups)
    "OFC":      ["#5d3a1a","#8d5524","#bc8a5f","#d4a574"],  # warm brown (1 group)
}
# Unified Americas ramp: red (north) → purple (south), geographic order
# Label order: N. America → C. America → Caribbean → S. America
_AMERICAS_RAMP = ["#7f0000","#e53935","#880e4f","#4a148c"]  # N.Am dark red → C.Am scarlet → Caribbean wine → S.Am purple
_AMERICAS_GEO_ORDER = ["N. America", "C. America", "Caribbean", "S. America"]
_AMERICAS_CONFS = {"CONMEBOL", "CONCACAF"}
_CONF_DISPLAY: dict[str, str] = {
    "UEFA": "Europe", "CAF": "Africa", "CONMEBOL": "S. America",
    "CONCACAF": "N. America", "AFC": "Asia", "OFC": "Oceania",
}
# Short abbreviations used in compound labels ("Afr./Am." not "Africa/Americas")
_CONF_SHORT: dict[str, str] = {
    "UEFA": "Eur.", "CAF": "Afr.", "CONMEBOL": "S.Am.",
    "CONCACAF": "Am.", "AFC": "Asia.", "OFC": "OFC",
}
_SCORE_TIERS = [
    (2.3,  "(elite)"),
    (1.2,  "(top)"),
    (0.3,  "(upper)"),
    (-0.2, "(mid)"),
    (-1.2, "(lower)"),
    (-3.5, "(weak)"),
    (-9.9, "(micro)"),
]


def _score_tier(mean_score: float) -> str:
    for threshold, label in _SCORE_TIERS:
        if mean_score >= threshold:
            return label
    return "(weak)"


def _assign_group_colors_labels(df: "pd.DataFrame") -> "tuple[dict, dict]":
    """Assign confederation-based colors and geo-sensible non-colliding labels."""
    group_means  = df.groupby("group")["mean"].mean()
    group_counts = df.groupby("group")["nation"].count()

    # Confederation plurality for each group
    group_conf: dict = {}      # group → top confederation string
    group_conf2: dict = {}     # group → second confederation string
    group_conf_pct: dict = {}  # group → fraction in top confederation
    for g in df["group"].unique():
        members = df[df["group"] == g]["nation"].tolist()
        counts  = Counter(_CONF_LOOKUP.get(n, "?") for n in members)
        total   = sum(counts.values())
        ranked  = counts.most_common()
        top_conf = ranked[0][0] if ranked else "?"
        top_pct  = ranked[0][1] / total if ranked else 0.0
        sec_conf = ranked[1][0] if len(ranked) > 1 else None
        group_conf[g]      = top_conf
        group_conf_pct[g]  = top_pct
        group_conf2[g]     = sec_conf

    # Rank groups within each plurality confederation by mean score (desc)
    conf_rank: dict[int, int] = {}
    from itertools import groupby as _groupby
    conf_buckets: dict[str, list] = {}
    for g in df["group"].unique():
        conf_buckets.setdefault(group_conf[g], []).append(g)
    for conf, gs in conf_buckets.items():
        gs_sorted = sorted(gs, key=lambda g: -group_means[g])
        for rank, g in enumerate(gs_sorted):
            conf_rank[g] = rank

    # ── Colors ───────────────────────────────────────────────────────────────
    # Joint Americas rank: geographic north→south order
    # We need base_labels to assign geo rank, but labels aren't built yet.
    # Use a temporary label pass for Americas groups only.
    def _americas_geo_label(g):
        members_set = set(df[df["group"] == g]["nation"].tolist())
        if group_conf[g] == "CONMEBOL":
            return "S. America"
        n_carib = len(members_set & _CARIBBEAN)
        n_cam   = len(members_set & _CENTRAL_AMERICA)
        n_nam   = len(members_set & _NORTH_AMERICA)
        if n_nam > 0 and n_nam >= n_carib and n_nam >= n_cam:
            return "N. America"
        elif n_cam >= n_carib and n_cam > 0:
            return "C. America"
        return "Caribbean"

    americas_rank = {}
    for g in df["group"].unique():
        if group_conf[g] in _AMERICAS_CONFS:
            lbl = _americas_geo_label(g)
            idx = _AMERICAS_GEO_ORDER.index(lbl) if lbl in _AMERICAS_GEO_ORDER else 3
            americas_rank[g] = idx

    colors: dict = {}
    global_elite_groups: set = set()
    for g in df["group"].unique():
        conf = group_conf[g]
        # Top global group (no single confederation dominates) → gold
        if (group_means[g] == group_means.max()
                and group_conf_pct[g] < 0.55
                and group_counts[g] >= 20):
            colors[g] = "#f9a825"
            global_elite_groups.add(g)
        elif conf in _AMERICAS_CONFS:
            rank = americas_rank.get(g, 0)
            colors[g] = _AMERICAS_RAMP[min(rank, len(_AMERICAS_RAMP) - 1)]
        elif conf in _CONF_PALETTES:
            pal  = _CONF_PALETTES[conf]
            rank = conf_rank.get(g, 0)
            colors[g] = pal[min(rank, len(pal) - 1)]
        else:
            colors[g] = "#9e9e9e"

    # ── Labels ───────────────────────────────────────────────────────────────
    base_labels: dict = {}   # group → raw label before disambiguation

    # Pass 1: assign base labels
    for g in sorted(df["group"].unique(), key=lambda g: -group_means[g]):
        n_members   = int(group_counts[g])
        mean_score  = float(group_means[g])
        conf        = group_conf[g]
        conf_pct    = group_conf_pct[g]
        conf2       = group_conf2[g]
        disp        = _CONF_DISPLAY.get(conf, conf)
        short       = _CONF_SHORT.get(conf, conf)

        if n_members == 1:
            base_labels[g] = ""
        elif g in global_elite_groups:
            base_labels[g] = "Global elite"
        elif conf == "CONCACAF" and conf_pct >= 0.50:
            # Split CONCACAF into sub-regions based on group composition
            members_set = set(df[df["group"] == g]["nation"].tolist())
            n_carib  = len(members_set & _CARIBBEAN)
            n_cam    = len(members_set & _CENTRAL_AMERICA)
            n_nam    = len(members_set & _NORTH_AMERICA)
            if n_nam > 0 and n_nam >= n_carib and n_nam >= n_cam:
                base_labels[g] = "N. America"
            elif n_cam >= n_carib and n_cam > 0:
                # Tie or majority C. America → label C. America
                base_labels[g] = "C. America"
            elif n_carib > 0:
                base_labels[g] = "Caribbean"
            else:
                base_labels[g] = disp
        elif conf_pct >= 0.50:
            base_labels[g] = disp       # dominant region name
        else:
            base_labels[g] = short      # abbreviated plurality

    # Pass 2: where a base label appears on ≥2 groups, add Roman numerals
    # I = lowest score, II = next, … (ascending by mean score)
    _ROMAN = ["I", "II", "III", "IV", "V"]
    from collections import defaultdict
    label_groups: dict[str, list] = defaultdict(list)
    for g, lbl in base_labels.items():
        if lbl:
            label_groups[lbl].append(g)

    labels: dict = {}
    for g, lbl in base_labels.items():
        if not lbl:
            labels[g] = ""
            continue
        peers = label_groups[lbl]
        if len(peers) == 1:
            labels[g] = lbl
        else:
            # sort peers by mean score ascending → I is lowest
            peers_sorted = sorted(peers, key=lambda x: group_means[x])
            rank = peers_sorted.index(g)
            labels[g] = f"{lbl} {_ROMAN[rank]}"

    return colors, labels


# ── Load scores and assign region-based group colors / labels ────────────────

G_NET = nx.read_gml(str(DATA / "football.gml"))
_IN_WC = {n.replace("_", " "): int(d.get("in_wc2026", 0)) for n, d in G_NET.nodes(data=True)}


def load_scores(path):
    """node_properties_df() output -> one row per nation (nation, mean, std, group)."""
    if not path.exists():
        sys.exit(f"{path} not found: run `python fit.py` first.")
    d = pd.read_csv(path).rename(
        columns={"node": "nation", "score_mean": "mean", "score_std": "std"}
    )
    d["nation"] = d["nation"].str.replace("_", " ")
    d["in_wc2026"] = d["nation"].map(_IN_WC).fillna(0).astype(int)
    return d


df = load_scores(RESULTS / f"scores_coupled.csv")

# region-based colours, as in the paper (shared by both figures)
group_colors, group_labels = _assign_group_colors_labels(df)

# ── Scores by group (community_hierarchy.plot_node_properties) ─────────────────

top = df.sort_values("mean").groupby("group").tail(1)["nation"]  # strongest nation per group
fig, ax = plt.subplots(figsize=(6.75, 4.1))
ch.plot_node_properties(
    df.rename(columns={"nation": "node", "mean": "score_mean", "std": "score_std"}),
    ax=ax,
    palette=group_colors,
    labels="none",
    group_gap=GAP,
    annotate={n: SHORT_NAME.get(n, n) for n in top},
    filled=set(df.loc[df.in_wc2026 == 1, "nation"]),
    annotation_fontsize=7,
    ylabel=r"$s_i$ (team strength)",
)
ax.yaxis.label.set_size(FS)
ax.tick_params(axis="y", labelsize=FS - 1)
ax.legend(
    handles=[
        plt.Line2D(
            [0],
            [0],
            marker="o",
            color="#555",
            markerfacecolor="#555",
            markersize=2.5,
            linewidth=0,
            label="World Cup 2026 qualifier",
        ),
        plt.Line2D(
            [0],
            [0],
            marker="o",
            color="#555",
            markerfacecolor="none",
            markeredgewidth=0.6,
            markersize=2.5,
            linewidth=0,
            label="Non-qualifier",
        ),
    ],
    loc="upper left",
    fontsize=7,
    framealpha=0.85,
    edgecolor="none",
    handletextpad=0.4,
)
for _ext in ("png", "pdf"):
    out = FIGURES / f"football_scores.{_ext}"
    fig.savefig(out, dpi=300, bbox_inches="tight", pad_inches=0.02)
    print(f"Saved {out}")
plt.close(fig)

# ── Diffs: coupled vs independent scatter ────────────────────────────────────

if "--diffs" in sys.argv:
    na = df.copy().rename(columns={"mean": "score_na", "std": "std_na"})
    ind = load_scores(RESULTS / f"scores_independent.csv")
    ind = ind.rename(columns={"mean": "score_ind", "std": "std_ind"})

    merged = na.merge(ind[["nation", "score_ind", "std_ind"]], on="nation")
    merged["score_diff"] = merged["score_na"] - merged["score_ind"]
    merged = merged.sort_values("score_na").reset_index(drop=True)

    colors = [group_colors.get(int(g), "#aaaaaa") for g in merged["group"]]
    is_wc = merged["in_wc2026"].values == 1

    fig2, ax2 = plt.subplots(figsize=(3.375, 3.375))

    ax2.scatter(
        merged.loc[~is_wc, "score_ind"],
        merged.loc[~is_wc, "score_na"],
        facecolors="none",
        edgecolors=[c for c, m in zip(colors, ~is_wc) if m],
        s=10,
        alpha=0.35,
        linewidths=0.9,
        zorder=2,
    )
    ax2.scatter(
        merged.loc[is_wc, "score_ind"],
        merged.loc[is_wc, "score_na"],
        c=[c for c, m in zip(colors, is_wc) if m],
        s=16,
        alpha=0.65,
        linewidths=0,
        zorder=3,
    )

    lo = merged[["score_ind", "score_na"]].min().min() - 0.3
    hi = merged[["score_ind", "score_na"]].max().max() + 0.3
    ax2.plot(
        [lo, hi], [lo, hi], color="#999999", linewidth=0.8, linestyle="--", alpha=0.6, zorder=1
    )
    mid = (lo + hi) / 2
    span = hi - lo
    ax2.text(
        mid - span * 0.22,
        mid + span * 0.22,
        "coupled > independent\n(group raises score)",
        fontsize=7,
        color="#777777",
        ha="center",
        va="center",
        rotation=45,
        style="italic",
    )
    ax2.text(
        mid + span * 0.22,
        mid - span * 0.22,
        "coupled < independent\n(group lowers score)",
        fontsize=7,
        color="#777777",
        ha="center",
        va="center",
        rotation=45,
        style="italic",
    )

    d = 0.5
    D = (d, -d, "left", "top")
    U = (-d, d, "right", "bottom")
    LABEL_CONFIGS = {
        "Spain": D,
        "Argentina": U,
        "Morocco": D,
        "Iran": D,
        "New Zealand": D,
        "New Caledonia": U,
        "Czech Republic": U,
    }
    LABEL_DISPLAY = {"Czech Republic": "Czechia"}
    for nation, (dx, dy, ha, va) in LABEL_CONFIGS.items():
        row = merged[merged["nation"] == nation]
        if row.empty:
            continue
        row = row.iloc[0]
        tx, ty = row["score_ind"] + dx, row["score_na"] + dy
        ax2.plot(
            [row["score_ind"], tx], [row["score_na"], ty], "-", color="#555555", lw=0.5, zorder=4
        )
        ax2.text(
            tx,
            ty,
            LABEL_DISPLAY.get(nation, nation),
            fontsize=7,
            ha=ha,
            va=va,
            path_effects=[pe.withStroke(linewidth=1.5, foreground="white")],
            zorder=5,
        )

    ax2.set_xlabel("Independent model score", fontsize=FS)
    ax2.set_ylabel("Coupled model score", fontsize=FS)
    ax2.tick_params(labelsize=FS - 1)
    ax2.set_xlim(lo, hi)
    ax2.set_ylim(lo, hi)
    ax2.set_aspect("equal")
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.legend(
        handles=[
            plt.Line2D(
                [0],
                [0],
                marker="o",
                color="#555",
                markerfacecolor="#555",
                markersize=2.5,
                linewidth=0,
                label="WC 2026 qualifier",
            ),
            plt.Line2D(
                [0],
                [0],
                marker="o",
                color="#555",
                markerfacecolor="none",
                markeredgewidth=0.6,
                markersize=2.5,
                linewidth=0,
                label="Non-qualifier",
            ),
        ],
        fontsize=7,
        loc="upper left",
        frameon=False,
    )
    fig2.subplots_adjust(left=0.16, right=0.97, bottom=0.13, top=0.96)

    for _ext in ("png", "pdf"):
        out2 = FIGURES / f"football_diffs.{_ext}"
        fig2.savefig(out2, dpi=300, bbox_inches="tight", pad_inches=0.02)
        print(f"Saved {out2}")
    plt.close(fig2)
