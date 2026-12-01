# Example: journal citations

Citations between 80 journals from 2019-2023. Run from the repository root (takes about 1 minute):

```bash
python examples/journal_citations/example.py
```

Code: 

```{literalinclude} ../../examples/journal_citations/example.py
:language: python
```

Scores within each inferred group (posterior mean ± one standard deviation):

![node properties](../../examples/journal_citations/node_properties.png)

The adjacency matrix, ordered by the ranked groups:

![adjacency matrix](../../examples/journal_citations/adjacency_matrix.png)

The description length across MCMC samples, showing mixing:

![description length](../../examples/journal_citations/MCMC_entropy.png)
