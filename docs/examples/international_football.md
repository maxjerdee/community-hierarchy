# Example: international football

International football matches 2023-2026 leading to the World Cup knockout bracket. Run from the repository root (takes about 1 minute):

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
