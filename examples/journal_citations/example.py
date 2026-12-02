import community_hierarchy as ch
import networkx as nx

# An edge from the citing journal to the cited one, weighted by the number of
# citations (so the weighted SBM is used by default).
G = nx.read_gml("examples/paper/journal_citations/data/journal_citations.gml", label="name")

result = ch.fit(
    ch.Config(),
    G,
    source_high_rank=False,  # being cited is the win
    seed=1,
)
print(result)
# Result, 4000 samples: num_groups 16.5 [15, 17], total_depth 1.43 [1.08, 1.78], alignment 0.68 [0.53, 0.86]

print(result.network_properties_df())
#             parameter   mean    std  hdi_lo  hdi_hi
# 0          num_groups 16.487  0.674  15.000  17.000
# 1         total_depth  1.433  0.226   1.085   1.781
# 2           alignment  0.685  0.104   0.529   0.859
# ..                ...    ...    ...     ...     ...

print(result.node_properties_df())
#                                            node  score_mean  ...  group  group_score_mean
# 0                                       Science       2.425  ...     16             1.863
# 1                                        Nature       2.353  ...     16             1.863
# 2                                          Cell       2.087  ...     11             0.351
# ..                                          ...         ...  ...    ...               ...
# 79                                      Heliyon      -1.782  ...      0            -1.256

out = "examples/journal_citations/"
ch.plot_node_properties(result, output_filename=out + "node_properties.png")
ch.plot_adjacency_matrix(G, result, output_filename=out + "adjacency_matrix.png")
ch.plot_MCMC_entropy(result, output_filename=out + "MCMC_entropy.png")
