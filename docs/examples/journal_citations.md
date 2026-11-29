# Example: journal citations

Citations among 80 journals, 2019-2023 reported by OpenAlex. Edges run from the citing journal to the cited one, weights indicate number of citations. We model with a weighted SBM coupled to the Bradley-Terry model where cited journals "beat" citing journals. Run from the repository root (about half a minute):

```bash
python examples/journal_citations/example.py
```

```{literalinclude} ../../examples/journal_citations/example.py
:language: python
```

Scores within each inferred group (posterior mean ± one standard deviation):

![node properties](../../examples/journal_citations/node_properties.png)

The adjacency matrix, ordered by the ranked groups:

![adjacency matrix](../../examples/journal_citations/adjacency_matrix.png)

The description length across MCMC samples, showing mixing:

![description length](../../examples/journal_citations/MCMC_entropy.png)
