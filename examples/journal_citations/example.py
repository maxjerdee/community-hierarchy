import community_hierarchy as ch
import networkx as nx

# An edge from the citing journal to the cited one, weighted by the number of
# citations (so the weighted SBM is used by default).
G = nx.read_gml("examples/data/journal_citations.gml")

result = ch.fit(
    G,
    source_high_rank=False,  # being cited is the win
    seed=1,
)
print(result)
# Result, 2000 samples: num_groups 16.5 [15, 17], total_depth 1.41 [1.07, 1.74], alignment 0.68 [0.51, 0.84]

print(result.network_properties_df())
#             parameter   mean    std  hdi_lo  hdi_hi
# 0          num_groups 16.486  0.762  15.000  17.000
# 1         total_depth  1.412  0.222   1.075   1.739
# 2           alignment  0.679  0.105   0.509   0.843
# ..                ...    ...    ...     ...     ...

print(result.node_properties_df())
#                                            node  score_mean  ...  group  group_score_mean
# 0                                       Science       2.328  ...     16             1.766
# 1                                        Nature       2.255  ...     16             1.766
# 2                                          Cell       1.990  ...     11             0.254
# ..                                          ...         ...  ...    ...               ...
# 79                                      Heliyon      -1.880  ...      0            -1.354

out = "examples/journal_citations/"
ch.plot_node_properties(result, output_filename=out + "node_properties.png")
ch.plot_adjacency_matrix(G, result, output_filename=out + "adjacency_matrix.png")
ch.plot_MCMC_entropy(result, output_filename=out + "MCMC_entropy.png")
