"""The model configuration: Config and its checks.

The presets a Config selects are applied in the C++ core (src/model_presets.h),
shared with the other bindings.
"""

from __future__ import annotations

import dataclasses
import inspect
import math
from dataclasses import dataclass
from typing import Optional

from .checks import _UNSET, _is_real

# The choices of each model setting.  The presets they select are applied in the
# C++ core (src/model_presets.h), shared with the other bindings.
_GROUPS_MODELS = (
    "traditional_SBM",
    "general_ASBM",
    "simple_ASBM",
    "hybrid_ASBM",
    "planted_partition",
)


_HIERARCHY_MODELS = ("bradley_terry", "bradley_terry_draws")


_INTERACTIONS = ("coupled", "independent")


_MIXING_VARIATIONS = ("general", "simple", "none", "internal", "external")


_MODEL_SETTINGS = (
    "variation_in",
    "variation_out",
    "within_group_depth",
    "between_group_depth",
    "draws_parameter",
    "num_groups",
)


def _one_of(value, valid: tuple, name: str, hint: str = "") -> None:
    if value not in valid:
        raise ValueError(f"Unknown {name} {value!r}. Valid options: {list(valid)}.{hint}")


def _check_model(config: "Config") -> None:
    """The checks of a Config that need no graph: names, ranges, and explicit
    values that a preset would override."""
    if config.groups_model == "general_canonical":
        raise ValueError(
            "groups_model 'general_canonical' was renamed 'general_ASBM' (the same model)."
        )
    _one_of(
        config.groups_model,
        _GROUPS_MODELS,
        "groups_model",
        " Degree correction is not part of the model name; set it with "
        "Config(degree_correction=True | False).",
    )
    if config.hierarchy_model is not _UNSET:
        _one_of(config.hierarchy_model, _HIERARCHY_MODELS, "hierarchy_model")
    _one_of(config.interaction, _INTERACTIONS, "interaction")
    if config.mixing_variation is not _UNSET:
        _one_of(config.mixing_variation, _MIXING_VARIATIONS, "mixing_variation")

    for name in _MODEL_SETTINGS:
        x = getattr(config, name)
        if x is _UNSET or x is None:
            continue
        x = float(x)
        if not math.isfinite(x):
            raise ValueError(f"{name} must be a finite number or None (infer), got {x!r}.")
        if name in ("variation_in", "variation_out") and not 0.0 <= x <= 1.0:
            raise ValueError(f"{name} must be in [0, 1] or None (infer), got {x!r}.")
        if name == "within_group_depth" and not x > 0.0:
            raise ValueError(f"within_group_depth must be positive, got {x!r}.")
        if name in ("between_group_depth", "draws_parameter") and not x >= 0.0:
            raise ValueError(f"{name} must be non-negative, got {x!r}.")
        if name == "num_groups" and not (x >= 1 and x == int(x)):
            raise ValueError(f"num_groups must be a positive integer or None (infer), got {x!r}.")

    def nonzero(x):  # given, and not 0 (None, "infer", counts as nonzero)
        return x is not _UNSET and not (x is not None and float(x) == 0.0)

    if config.hierarchy_model == "bradley_terry" and nonzero(config.draws_parameter):
        raise ValueError(
            f"hierarchy_model='bradley_terry' fixes draws_parameter at 0, but "
            f"draws_parameter={config.draws_parameter!r} was given. Use "
            "hierarchy_model='bradley_terry_draws' to model draws."
        )
    if config.interaction == "independent" and nonzero(config.between_group_depth):
        raise ValueError(
            f"interaction='independent' fixes between_group_depth at 0, but "
            f"between_group_depth={config.between_group_depth!r} was given. Use interaction='coupled' "
            "to fit between_group_depth."
        )


def _check_model_for_graph(config: "Config", has_neutral: bool, num_nodes: int) -> None:
    """The checks of a Config that need the graph."""
    if (
        config.hierarchy_model is _UNSET
        and not has_neutral
        and config.draws_parameter is not _UNSET
        and not (config.draws_parameter is not None and float(config.draws_parameter) == 0.0)
    ):
        raise ValueError(
            f"draws_parameter={config.draws_parameter!r} was given, but G has no neutral "
            "edges, so hierarchy_model resolves to 'bradley_terry', which fixes "
            "draws_parameter at 0. Pass hierarchy_model='bradley_terry_draws' to fit a draw "
            "rate anyway."
        )
    if config.hierarchy_model == "bradley_terry" and has_neutral:
        raise ValueError(
            "hierarchy_model='bradley_terry' has no draws, but G has neutral edges. Use "
            "hierarchy_model='bradley_terry_draws' (the default when G has neutral edges), "
            "or remove the neutral edges."
        )
    k = config.num_groups
    if k is not _UNSET and k is not None and int(k) > num_nodes:
        raise ValueError(f"num_groups={int(k)} is larger than the number of nodes ({num_nodes}).")


@dataclass(frozen=True)
class Config:
    """Configuration of the community-hierarchy model.

    By default ``Config()`` alone couples the degree-corrected SBM to the Bradley-Terry model of ranks.

    Attributes
    ----------
    groups_model : {"traditional_SBM", "planted_partition"}
        Community structure model.  ``"traditional_SBM"``: stochastic block model where the connection rate between each pair of groups is independently inferred (exponential prior).  ``"planted_partition"``: SBM where all nodes in the same group connect at rate ``density_in`` and all nodes in different groups connect at rate ``density_out``.  Both are degree-corrected unless ``degree_correction=False``.  Default ``"traditional_SBM"``.
    hierarchy_model : {"bradley_terry", "bradley_terry_draws"}, optional
        Model of the interaction outcomes: ``"bradley_terry_draws"``, the Davidson model, or the standard Bradley-Terry ``"bradley_terry"``.  Default: ``"bradley_terry_draws"`` if neutral interactions are present, else ``"bradley_terry"``.
    interaction : {"coupled", "independent"}
        ``"coupled"``: scores modeled as group score plus an individual residual, with ``between_group_depth`` inferred.  ``"independent"``: ``between_group_depth`` is fixed at 0, so scores and groups are inferred independently (unaligned).  Default ``"coupled"``.
    degree_correction : bool
        Whether to degree-correct the stochastic block model that identifies groups.  Default True.
    within_group_depth : float, optional
        Typical variation of individual scores, sigma_w (> 0).  Default: inferred.
    between_group_depth : float, optional
        Typical variation of group scores, sigma_b (>= 0).  Default: inferred.
    draws_parameter : float, optional
        Draw propensity nu (>= 0): a draw between i and j has weight ``nu * exp((s_i + s_j) / 2)`` against ``exp(s_i)`` and ``exp(s_j)`` for the two wins.  Default: inferred.
    num_groups : int, optional
        Number of communities to identify.  Default: inferred.
    group_attribute : str, optional
        Name of a node attribute to treat as fixed community labels (any hashable values).  The partition is then not sampled.  Default None.
    hierarchy_attribute : str, optional
        Name of a numeric node attribute to treat as fixed scores.  The scores are then not sampled.  Default None.
    weighted_SBM : bool, optional
        Model edge weights as real-valued strengths instead of as numbers of interactions.  The binary mask of edge existence is modeled by the choice of ``groups_model``, and the weight layer by the non-nested, microcanonical model of Peixoto (2018).  Default: True if any edge has a weight not equal to 1.

    Raises
    ------
    ValueError
        On an unknown preset name, an invalid value, or an explicit value that the chosen preset would override.
    """

    groups_model: str = "traditional_SBM"
    hierarchy_model: object = _UNSET  # str | _UNSET
    interaction: str = "coupled"
    assortative: object = _UNSET  # bool | _UNSET
    mixing_variation: object = _UNSET  # str | _UNSET
    variation_in: object = _UNSET  # float | None | _UNSET
    variation_out: object = _UNSET  # float | None | _UNSET
    degree_correction: bool = True
    within_group_depth: object = _UNSET  # float | None | _UNSET
    between_group_depth: object = _UNSET  # float | None | _UNSET
    draws_parameter: object = _UNSET  # float | None | _UNSET
    num_groups: object = _UNSET  # int | None | _UNSET
    group_attribute: Optional[str] = None
    hierarchy_attribute: Optional[str] = None
    weighted_SBM: object = _UNSET  # bool | _UNSET

    def __repr__(self) -> str:
        fields = ", ".join(
            f"{f.name}={getattr(self, f.name)!r}"
            for f in dataclasses.fields(self)
            if getattr(self, f.name) is not _UNSET
        )
        return f"Config({fields})"

    def __post_init__(self) -> None:
        for name in ("groups_model", "interaction"):
            if not isinstance(getattr(self, name), str):
                raise ValueError(f"Unknown {name} {getattr(self, name)!r}")
        for name in ("hierarchy_model", "mixing_variation"):
            val = getattr(self, name)
            if val is not _UNSET and not isinstance(val, str):
                raise ValueError(f"Unknown {name} {val!r}")
        for name in ("degree_correction", "weighted_SBM"):
            val = getattr(self, name)
            if not isinstance(val, bool) and not (name == "weighted_SBM" and val is _UNSET):
                raise ValueError(f"{name} must be True or False, got {val!r}")
        if self.assortative is not _UNSET and not isinstance(self.assortative, bool):
            raise ValueError(f"assortative must be True or False, got {self.assortative!r}")
        for name in _MODEL_SETTINGS:
            val = getattr(self, name)
            if val is not _UNSET and val is not None and not _is_real(val):
                raise TypeError(f"{name} must be a number or None (infer), got {val!r}")
        for name in ("group_attribute", "hierarchy_attribute"):
            val = getattr(self, name)
            if val is not None and (not isinstance(val, str) or not val):
                raise ValueError(f"{name} must be a non-empty string or None, got {val!r}")
        _check_model(self)

    def _model_choice(self) -> dict:
        """The configuration as the C++ core's ModelChoice (src/model_presets.h)."""
        unset = lambda v: "" if v is _UNSET else v
        given = {
            name: (None if getattr(self, name) is None else float(getattr(self, name)))
            for name in _MODEL_SETTINGS
            if getattr(self, name) is not _UNSET
        }
        return dict(
            groups_model=self.groups_model,
            hierarchy_model=unset(self.hierarchy_model),
            interaction=self.interaction,
            mixing_variation=unset(self.mixing_variation),
            assortative=-1 if self.assortative is _UNSET else int(self.assortative),
            degree_correction=self.degree_correction,
            given=given,
        )


# assortative, mixing_variation, variation_in and variation_out are experimental
# settings for the assortative SBMs (a separate paper in preparation): they work,
# but are left out of the public signature, so help() and the docs don't list them.
_EXPERIMENTAL = ("assortative", "mixing_variation", "variation_in", "variation_out")


def _public_signature(fn) -> inspect.Signature:
    sig = inspect.signature(fn)
    return sig.replace(
        parameters=[
            param
            for param in sig.parameters.values()
            if param.name not in _EXPERIMENTAL
        ]
    )


Config.__signature__ = _public_signature(Config)
Config.__init__.__signature__ = _public_signature(Config.__init__)
