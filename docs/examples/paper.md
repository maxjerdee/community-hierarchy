# Paper figures

The main figures of the paper for its two public datasets, international football and journal citations. The high-school friendship networks (Add Health) cannot be redistributed, so they are not included. The code, data and fitted results for each are in [`examples/paper`](https://github.com/maxjerdee/community-hierarchy/tree/main/examples/paper), whose README describes the data sources and fit settings.

## International football

Data: [`football.gml`](https://github.com/maxjerdee/community-hierarchy/blob/main/examples/paper/international_football/data/football.gml), 216 national teams and one edge per competitive match from September 2023 to the end of the 2026 World Cup group stage, compiled from M. Jürisoo, [*International football results from 1872*](https://github.com/martj42/international_results) (CC0).

Scores of the national teams, by inferred group, under the coupled model:

![football scores](../../examples/paper/international_football/figures/football_scores.png)

Each team's score under the coupled model against its score under the independent model:

![football score differences](../../examples/paper/international_football/figures/football_diffs.png)

To reproduce, from [`examples/paper/international_football`](https://github.com/maxjerdee/community-hierarchy/tree/main/examples/paper/international_football):

```bash
python fit.py            # fits both models, writes results/
python plot.py --diffs   # writes figures/football_scores.png and football_diffs.png
python predict.py        # 2026 knockout predictions against the market, and cross-validation
```

## Journal citations

Data: [`journal_citations.gml`](https://github.com/maxjerdee/community-hierarchy/blob/main/examples/paper/journal_citations/data/journal_citations.gml), citations among 80 journals, from articles published in 2023 to articles published in 2019–2023, compiled from [OpenAlex](https://openalex.org) (CC0).

Scores of the journals, by inferred group:

![journal scores](../../examples/paper/journal_citations/figures/journal_scores.png)

To reproduce, from [`examples/paper/journal_citations`](https://github.com/maxjerdee/community-hierarchy/tree/main/examples/paper/journal_citations):

```bash
python fit.py            # writes results/
python plot.py           # writes figures/journal_scores.png
```

The fitted results are committed, so `plot.py` runs without refitting.
