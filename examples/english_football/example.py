import community_hierarchy as ch
import networkx as nx

# English football 2024-25: the Premier League, the Championship and League One.
# An edge runs from the winner to the loser of each match, or is a draw (type="neutral").
G = nx.read_gml("examples/data/english_football.gml")

result = ch.fit(G, seed=1)
print(result)

print(result.network_properties_df())
print(result.node_properties_df())

# Predicted outcome of a match between the Premier League and Championship winners
print(result.direction_probabilities("Liverpool", "Leeds United"))

out = "examples/english_football/"
ch.plot_node_properties(result, node_labels="all", output_filename=out + "node_properties.png")
ch.plot_adjacency_matrix(G, result, output_filename=out + "adjacency_matrix.png")
ch.plot_MCMC_entropy(result, output_filename=out + "MCMC_entropy.png")
