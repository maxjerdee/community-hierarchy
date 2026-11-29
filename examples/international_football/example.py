import community_hierarchy as ch
import networkx as nx

# International football 2023-2026, up to the World Cup knockout stage: an edge
# from the winner to the loser of each competitive match, or a draw (type="neutral").
# Run from the repository root; about 35 s in all.
G = nx.read_gml("examples/paper/international_football/data/football.gml")

result = ch.fit(ch.Config(), G, seed=1)  # about 30 s
print(result)
# Result, 1000 samples: num_groups 12.0 [11, 13], sigma_T 4.35 [3.26, 5.46], ICC 0.63 [0.45, 0.82]

print(result.network_properties_df())
#             parameter   mean    std  hdi_lo  hdi_hi
# 0          num_groups 12.015  0.524  11.000  13.000
# ..                ...    ...    ...     ...     ...
# 8     draws_parameter  0.934  0.054   0.849   1.020
# 9             sigma_T  4.353  0.788   3.264   5.464
# 10                ICC  0.634  0.114   0.446   0.821

print(result.node_properties_df())
#                              node  score_mean  ...  group  group_score_mean
# 0                           Spain       5.855  ...      9             1.449
# 1                       Argentina       4.689  ...     11             2.877
# 2                          France       4.308  ...      8             1.442
# ..                            ...         ...  ...    ...               ...
# 215  United_States_Virgin_Islands      -7.310  ...      0            -4.176

print(result.direction_probabilities("Spain", "Argentina", draws_allowed=False))
# {'Spain': 0.53, 'draw': 0.27, 'Argentina': 0.20}

out = "examples/international_football/"
ch.plot_node_properties(result, output_filename=out + "node_properties.png")
ch.plot_adjacency_matrix(G, result, output_filename=out + "adjacency_matrix.png")
ch.plot_MCMC_entropy(result, output_filename=out + "MCMC_entropy.png")
