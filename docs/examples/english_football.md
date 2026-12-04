# Example: English football

The 2024-25 season of the top three tiers of English football: the Premier League, the Championship and League One, 68 clubs and 1,540 matches.  This is the README's example.  Run from the repository root (takes about 10 seconds):

```bash
python examples/english_football/example.py
```

Code:

```{literalinclude} ../../examples/english_football/example.py
:language: python
```

Scores within each inferred group (posterior mean ± one standard deviation), every club labelled.  The three groups are the three leagues:

![node properties](../../examples/english_football/node_properties.png)

The adjacency matrix, ordered by the ranked groups:

![adjacency matrix](../../examples/english_football/adjacency_matrix.png)

The description length across MCMC samples, showing mixing:

![description length](../../examples/english_football/MCMC_entropy.png)
