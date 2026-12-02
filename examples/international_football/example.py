import community_hierarchy as ch
import networkx as nx

# An edge from the winner to the loser of each match, or a draw (type="neutral").
G = nx.read_gml("examples/data/international_football.gml")

result = ch.fit(G, seed=1)
print(result)
# Result, 2000 samples: num_groups 12.1 [11, 13], total_depth 4.39 [3.18, 5.59], alignment 0.64 [0.47, 0.85]

print(result.network_properties_df())
#             parameter   mean    std  hdi_lo  hdi_hi
# 0          num_groups 12.102  0.616  11.000  13.000
# 1         total_depth  4.390  0.813   3.181   5.587
# 2           alignment  0.639  0.113   0.475   0.848
# ..                ...    ...    ...     ...     ...
# 5     draws_parameter  0.934  0.056   0.847   1.029

print(result.node_properties_df())
#                              node  score_mean  ...  group  group_score_mean
# 0                           Spain       6.010  ...      9             1.574
# 1                       Argentina       4.761  ...     11             2.987
# 2                          France       4.441  ...      8             1.572
# ..                            ...         ...  ...    ...               ...
# 215      Turks_and_Caicos_Islands      -7.166  ...      0            -4.018

print(result.direction_probabilities("Spain", "Argentina", draws_allowed=False))
# {'Spain': 0.74, 'Argentina': 0.26}

out = "examples/international_football/"
ch.plot_node_properties(result, output_filename=out + "node_properties.png")
ch.plot_adjacency_matrix(G, result, output_filename=out + "adjacency_matrix.png")
ch.plot_MCMC_entropy(result, output_filename=out + "MCMC_entropy.png")
