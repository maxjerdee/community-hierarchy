# API reference

The package API is based on three objects:

{class}`~community_hierarchy.Config` describes the model

{func}`~community_hierarchy.fit` runs the sampler and controls its options

{class}`~community_hierarchy.Result` holds the samples, their summaries, and includes visualization functions


## Model and inference

```{eval-rst}
.. autoclass:: community_hierarchy.Config
   :members:

.. autofunction:: community_hierarchy.fit
```

## Results

```{eval-rst}
.. autoclass:: community_hierarchy.Result
   :members:
   :special-members: __len__
```

## Plotting and export

```{eval-rst}
.. autofunction:: community_hierarchy.plot_node_properties

.. autofunction:: community_hierarchy.plot_adjacency_matrix

.. autofunction:: community_hierarchy.plot_MCMC_entropy

.. autofunction:: community_hierarchy.write_gml_with_inferences
```
