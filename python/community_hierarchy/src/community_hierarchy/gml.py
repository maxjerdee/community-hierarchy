"""Writing a graph with the inferred groups and scores to GML."""

from __future__ import annotations

from typing import Any

import networkx as nx

from .result import Result


def _to_gml_safe_value(value: Any) -> Any:
    """Recursively convert values to NetworkX GML-compatible Python types."""
    if isinstance(value, dict):
        return {str(k): _to_gml_safe_value(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [_to_gml_safe_value(v) for v in value]
    if value is None or isinstance(value, (str, int, float, bool)):
        return value

    item_method = getattr(value, "item", None)
    if callable(item_method):
        try:
            return _to_gml_safe_value(item_method())
        except (TypeError, ValueError):
            pass

    return str(value)


def _sanitize_graph_attributes_for_gml(G: nx.Graph) -> None:
    """Normalize graph, node, and edge attributes in-place for GML serialization."""
    graph_attrs = {str(k): _to_gml_safe_value(v) for k, v in G.graph.items()}
    G.graph.clear()
    G.graph.update(graph_attrs)

    for node in G.nodes:
        attrs = G.nodes[node]
        sanitized = {str(k): _to_gml_safe_value(v) for k, v in attrs.items()}
        attrs.clear()
        attrs.update(sanitized)

    for _, _, attrs in G.edges(data=True):
        sanitized = {str(k): _to_gml_safe_value(v) for k, v in attrs.items()}
        attrs.clear()
        attrs.update(sanitized)


def write_gml_with_inferences(
    G: nx.Graph,
    output_filename: str,
    result: "Result",
    *,
    prob: float = 0.90,
) -> None:
    """Write the graph to GML with the inferred node and network attributes attached.

    Parameters
    ----------
    G : networkx.Graph
        Input network to write a copy of with added inferences.
    output_filename : str
        Path of the GML file.
    result : Result
        Results :func:`fit` to be written.
    prob : float
        Probability mass of the highest-density intervals written to the graph.  Default 0.90.


    Examples
    --------
    >>> ch.write_gml_with_inferences(G, "football_inferred.gml", result)
    """

    if not isinstance(G, nx.Graph):
        raise TypeError("G must be a NetworkX graph.")
    if not isinstance(output_filename, str):
        raise TypeError("output_filename must be a string path.")
    if not isinstance(result, Result):
        raise TypeError("result must be a community_hierarchy.Result instance.")

    nodes = result.node_properties_df(sort=False)
    network_properties_df = result.network_properties_df(prob=prob)

    G_copy = G.copy()
    for row in nodes.itertuples(index=False):
        if row.node in G_copy.nodes:
            G_copy.nodes[row.node]["inferred_group"] = int(row.group)
            G_copy.nodes[row.node]["inferred_score"] = float(row.score_mean)
            G_copy.nodes[row.node]["inferred_score_std"] = float(row.score_std)

    for _, row in network_properties_df.iterrows():
        for col in ("mean", "std", "hdi_lo", "hdi_hi"):
            G_copy.graph[f"inferred_{row['parameter']}_{col}"] = float(row[col])

    _sanitize_graph_attributes_for_gml(G_copy)
    nx.write_gml(G_copy, output_filename)
