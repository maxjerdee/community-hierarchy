# Example: international football

Every competitive match between national teams from September 2023 up to the 2026 World Cup knockout stage: 216 teams, an edge from the winner to the loser, or a draw. The fit uses all defaults; draws are modelled because the network has neutral edges. Run it from the repository root (about half a minute):

```bash
python examples/international_football/example.py
```

```{literalinclude} ../../examples/international_football/example.py
:language: python
```

Scores within each inferred group (posterior mean ± one standard deviation):

![node properties](../../examples/international_football/node_properties.png)

The adjacency matrix, ordered by the ranked groups:

![adjacency matrix](../../examples/international_football/adjacency_matrix.png)

The description length across MCMC samples, showing mixing:

![description length](../../examples/international_football/MCMC_entropy.png)
