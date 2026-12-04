# Example: International football

International football matches 2023-2026 leading to the World Cup knockout bracket. Run from the repository root (takes about 30 seconds):

```bash
python examples/international_football/example.py
```

Code:

```{literalinclude} ../../examples/international_football/example.py
:language: python
```

Scores within each inferred group (posterior mean ± one standard deviation):

![node properties](../../examples/international_football/node_properties.png)

The adjacency matrix, ordered by the ranked groups:

![adjacency matrix](../../examples/international_football/adjacency_matrix.png)

The description length across MCMC samples, showing mixing:

![description length](../../examples/international_football/MCMC_entropy.png)

The default settings (4 chains of 200 warm-up and 500 recorded samples) are enough to see how the model works, and the fit warns that the effective sample size of the partition is below 100.  The [paper figures](paper.md) use longer runs.
