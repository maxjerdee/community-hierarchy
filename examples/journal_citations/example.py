import community_hierarchy as ch
import networkx as nx

# Citations among 80 journals, 2019-2023 (OpenAlex): an edge from the citing
# journal to the cited one, weighted by the number of citations.
# Run from the repository root; about 25 s in all.
G = nx.read_gml("examples/paper/journal_citations/data/journal_citations.gml", label="name")

result = ch.fit(
    ch.Config(weighted_SBM=True),  # citation counts as edge weights
    G,
    source_high_rank=False,  # being cited is the win
    seed=1,
)  # about 20 s
print(result)
# Result, 1000 samples: num_groups 16.9 [16, 17], sigma_T 1.46 [1.16, 1.83], ICC 0.67 [0.50, 0.83]

print(result.network_properties_df())
#             parameter   mean    std  hdi_lo  hdi_hi
# 0          num_groups 16.944  0.391  16.000  17.000
# ..                ...    ...    ...     ...     ...
# 9             sigma_T  1.465  0.234   1.158   1.830
# 10                ICC  0.668  0.104   0.504   0.832

print(result.node_properties_df())
#                                            node  score_mean  ...  group  group_score_mean
# 0                                       Science       2.469  ...     16             1.907
# 1                                        Nature       2.397  ...     16             1.907
# 2                                          Cell       2.130  ...     11             0.395
# ..                                          ...         ...  ...    ...               ...
# 79                                      Heliyon      -1.738  ...      1            -0.775

out = "examples/journal_citations/"
ch.plot_node_properties(result, output_filename=out + "node_properties.png")
ch.plot_adjacency_matrix(G, result, output_filename=out + "adjacency_matrix.png")
ch.plot_MCMC_entropy(result, output_filename=out + "MCMC_entropy.png")
