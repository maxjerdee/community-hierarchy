import community_hierarchy as ch
import networkx as nx

# An edge from the winner to the loser of each match, or a draw (type="neutral").
G = nx.read_gml("examples/paper/international_football/data/football.gml")

result = ch.fit(ch.Config(), G, seed=1)
print(result)
# Result, 4000 samples: num_groups 12.0 [11, 13], total_depth 4.33 [3.25, 5.46], alignment 0.63 [0.46, 0.82]

print(result.network_properties_df())
#             parameter   mean    std  hdi_lo  hdi_hi
# 0          num_groups 12.044  0.573  11.000  13.000
# 1         total_depth  4.325  0.758   3.254   5.464
# 2           alignment  0.635  0.109   0.464   0.821
# ..                ...    ...    ...     ...     ...
# 5     draws_parameter  0.932  0.055   0.844   1.023

print(result.node_properties_df())
#                              node  score_mean  ...  group  group_score_mean
# 0                           Spain       5.883  ...      9             1.507
# 1                       Argentina       4.697  ...     11             2.904
# 2                          France       4.378  ...      8             1.504
# ..                            ...         ...  ...    ...               ...
# 215  United_States_Virgin_Islands      -7.222  ...      0            -4.112

print(result.direction_probabilities("Spain", "Argentina", draws_allowed=False))
# {'Spain': 0.73, 'Argentina': 0.27}

out = "examples/international_football/"
ch.plot_node_properties(result, output_filename=out + "node_properties.png")
ch.plot_adjacency_matrix(G, result, output_filename=out + "adjacency_matrix.png")
ch.plot_MCMC_entropy(result, output_filename=out + "MCMC_entropy.png")
