# Paper figures

This package can be used to reproduce some of the figures of [Jerdee, Bruch, and Newman (2026)](https://arxiv.org/abs/2612.13918) applied to networks we have compiled on international football and journal citations. These reproduce the example results, although run over a longer number of samples to obtain better statistics and match the paper. Other figures in this paper are based on data sets that can not be directly shared. 

## International football

Data: [`international_football.gml`](https://github.com/maxjerdee/community-hierarchy/blob/main/examples/data/international_football.gml), 216 national teams and one edge per competitive match from September 2023 to the end of the 2026 World Cup group stage, compiled from M. Jürisoo, [*International football results from 1872*](https://github.com/martj42/international_results).

Reproduction code is contained in [`examples/paper/international_football`](https://github.com/maxjerdee/community-hierarchy/tree/main/examples/paper/international_football). In this directory run: 
```bash
python fit_and_predict.py   # fits both models (~10 minutes), writes to results/, and prints the 2026 knockout predictions against the market and the cross-validation
python plot.py              # draws figures/ from results/
```

This runs 4 chains with 500 warmup samples and 2500 recorded samples. 

Scores of the national teams, by inferred group, under the coupled model:

![football scores](../../examples/paper/international_football/figures/football_scores.png)

Each team's score under the coupled model against its score under the independent model:

![football score differences](../../examples/paper/international_football/figures/football_diffs.png)


## Journal citations

Data: [`journal_citations.gml`](https://github.com/maxjerdee/community-hierarchy/blob/main/examples/data/journal_citations.gml), citations among 80 journals, from articles published in 2023 to articles published in 2019–2023, compiled from [OpenAlex](https://openalex.org) (CC0).

Reproduction code is contained in [`examples/paper/journal_citations`](https://github.com/maxjerdee/community-hierarchy/tree/main/examples/paper/journal_citations). In this directory run: 
```bash
python fit.py            # fits model, writes to results/ (~1 hour)
python plot.py           # draws figures/journal_scores.png from results/
```

This runs 4 chains with 1000 warmup samples and 5000 recorded samples, each with 8 parallel-tempered replicas to ensure convergence. 

Scores of the journals, by inferred group:

![journal scores](../../examples/paper/journal_citations/figures/journal_scores.png)

