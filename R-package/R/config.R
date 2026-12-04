#' Configuration of the community-hierarchy model, passed to [ch_fit()]
#'
#' Default configuration `ch_config()` couples the
#' degree-corrected SBM of groups to the Bradley-Terry model of ranks. Internal model parameters can be fixed to passed values but are inferred by default.
#'
#' @param groups_model Community structure model.  `"traditional_SBM"`:
#'   stochastic block model where the connection rate between each pair of groups
#'   is independently inferred (exponential prior).  `"planted_partition"`: SBM
#'   where all nodes in the same group connect at rate `density_in` and all nodes
#'   in different groups connect at rate `density_out`.  Both are degree-corrected
#'   unless `degree_correction = FALSE`.  Default `"traditional_SBM"`.
#' @param hierarchy_model Model of the interaction outcomes:
#'   `"bradley_terry_draws"`, the Davidson model, or the standard Bradley-Terry
#'   `"bradley_terry"` (`draws_parameter` fixed at 0; a graph with neutral edges
#'   is then an error).  Default: `"bradley_terry_draws"` if neutral interactions
#'   are present, else `"bradley_terry"`.
#' @param interaction `"coupled"`: scores modeled as group score plus an
#'   individual residual, with `between_group_depth` inferred.  `"independent"`:
#'   `between_group_depth` is fixed at 0, so scores and groups are inferred independently
#'   (unaligned).  Default `"coupled"`.
#' @param assortative,mixing_variation,variation_in,variation_out Experimental;
#'   leave out.
#' @param degree_correction Whether to degree-correct the stochastic block model
#'   that identifies groups.  Default `TRUE`.
#' @param within_group_depth Typical variation of individual scores, sigma_w (> 0).
#'   Default: inferred.
#' @param between_group_depth Typical variation of group scores, sigma_b (>= 0).
#'   Default: inferred.
#' @param draws_parameter Draw propensity nu (>= 0): a draw between i and j has
#'   weight `nu * exp((s_i + s_j) / 2)` against `exp(s_i)` and `exp(s_j)` for the
#'   two wins.  Default: inferred.
#' @param num_groups Number of communities to identify.  Default: inferred.
#' @param group_attribute Name of a node attribute to treat as fixed community
#'   labels (any values).  The partition is then not sampled.  Default `NULL`.
#' @param hierarchy_attribute Name of a numeric node attribute to treat as fixed
#'   scores.  The scores are then not sampled.  Default `NULL`.
#' @param weighted_SBM Model edge weights as real-valued strengths instead of as
#'   numbers of interactions.  The binary mask of edge existence is modeled by the
#'   choice of `groups_model`, and the weight layer by the non-nested,
#'   microcanonical model of Peixoto (2018).  Default: `TRUE` if any edge of the
#'   network that drives the communities (`group_graph` if given, else `G`) has a
#'   weight not equal to 1.
#'
#' @return An object of class `ch_config`.
#' @seealso [ch_fit()]
#' @examples
#' ch_config()
#' ch_config(interaction = "independent")
#' ch_config(num_groups = 4)
#' @export
ch_config <- function(groups_model = "traditional_SBM", hierarchy_model, interaction = "coupled",
                      assortative, mixing_variation, variation_in, variation_out,
                      degree_correction = TRUE, within_group_depth, between_group_depth,
                      draws_parameter, num_groups, group_attribute = NULL,
                      hierarchy_attribute = NULL, weighted_SBM) {
  cfg <- list(groups_model = groups_model, interaction = interaction,
              degree_correction = degree_correction, group_attribute = group_attribute,
              hierarchy_attribute = hierarchy_attribute)
  # Optional arguments are stored only when given; list(x = NULL) keeps an explicit NULL.
  if (!missing(hierarchy_model)) cfg["hierarchy_model"] <- list(hierarchy_model)
  if (!missing(weighted_SBM)) cfg["weighted_SBM"] <- list(weighted_SBM)
  if (!missing(assortative)) cfg["assortative"] <- list(assortative)
  if (!missing(mixing_variation)) cfg["mixing_variation"] <- list(mixing_variation)
  if (!missing(variation_in)) cfg["variation_in"] <- list(variation_in)
  if (!missing(variation_out)) cfg["variation_out"] <- list(variation_out)
  if (!missing(within_group_depth)) cfg["within_group_depth"] <- list(within_group_depth)
  if (!missing(between_group_depth)) cfg["between_group_depth"] <- list(between_group_depth)
  if (!missing(draws_parameter)) cfg["draws_parameter"] <- list(draws_parameter)
  if (!missing(num_groups)) cfg["num_groups"] <- list(num_groups)
  validate_config(cfg)
  structure(cfg, class = "ch_config")
}

is_flag <- function(x) is.logical(x) && length(x) == 1L && !is.na(x)
is_number <- function(x) is.numeric(x) && length(x) == 1L && is.finite(x)
is_string <- function(x) is.character(x) && length(x) == 1L && !is.na(x) && nzchar(x)
given <- function(cfg, name) name %in% names(cfg)

.model_settings <- c("variation_in", "variation_out", "within_group_depth", "between_group_depth",
                     "draws_parameter", "num_groups")

# The configuration as the C++ core's ModelChoice (src/model_presets.h).
model_choice <- function(cfg) {
  list(groups_model = cfg$groups_model,
       hierarchy_model = if (given(cfg, "hierarchy_model")) cfg$hierarchy_model else "",
       interaction = cfg$interaction,
       mixing_variation = if (given(cfg, "mixing_variation")) cfg$mixing_variation else "",
       assortative = if (given(cfg, "assortative")) as.integer(cfg$assortative) else -1L,
       degree_correction = cfg$degree_correction,
       given = cfg[intersect(.model_settings, names(cfg))])
}

.groups_models <- c("traditional_SBM", "general_ASBM", "simple_ASBM", "hybrid_ASBM",
                    "planted_partition")
.hierarchy_models <- c("bradley_terry", "bradley_terry_draws")
.interactions <- c("coupled", "independent")
.mixing_variations <- c("general", "simple", "none", "internal", "external")

one_of <- function(x, valid, name, hint = "") {
  if (!x %in% valid) {
    stop(sprintf("Unknown %s \"%s\". Valid options: %s.%s", name, x,
                 paste0("\"", valid, "\"", collapse = ", "), hint), call. = FALSE)
  }
}

# The checks that need no graph: types, names, ranges, and explicit values that a
# preset would override.  (The presets themselves are applied in the C++ core.)
validate_config <- function(cfg) {
  for (name in c("groups_model", "interaction")) {
    if (!is_string(cfg[[name]])) stop(name, " must be a string.", call. = FALSE)
  }
  for (name in c("hierarchy_model", "mixing_variation")) {
    if (given(cfg, name) && !is_string(cfg[[name]])) stop(name, " must be a string.", call. = FALSE)
  }
  for (name in c("degree_correction", "weighted_SBM")) {
    if (name == "weighted_SBM" && !given(cfg, name)) next
    if (!is_flag(cfg[[name]])) stop(name, " must be TRUE or FALSE.", call. = FALSE)
  }
  if (given(cfg, "assortative") && !is_flag(cfg$assortative)) {
    stop("assortative must be TRUE or FALSE.", call. = FALSE)
  }
  for (name in c("group_attribute", "hierarchy_attribute")) {
    if (!is.null(cfg[[name]]) && !is_string(cfg[[name]])) {
      stop(name, " must be a non-empty string or NULL.", call. = FALSE)
    }
  }

  if (cfg$groups_model == "general_canonical") {
    stop("groups_model \"general_canonical\" was renamed \"general_ASBM\" (the same model).",
         call. = FALSE)
  }
  one_of(cfg$groups_model, .groups_models, "groups_model",
         " Degree correction is not part of the model name; set it with degree_correction.")
  if (given(cfg, "hierarchy_model")) one_of(cfg$hierarchy_model, .hierarchy_models, "hierarchy_model")
  one_of(cfg$interaction, .interactions, "interaction")
  if (given(cfg, "mixing_variation")) one_of(cfg$mixing_variation, .mixing_variations, "mixing_variation")

  for (name in intersect(.model_settings, names(cfg))) {
    x <- cfg[[name]]
    if (is.null(x)) next
    if (!(is.numeric(x) && length(x) == 1L && is.finite(x))) {
      stop(name, " must be a finite number or NULL (inferred).", call. = FALSE)
    }
    if (name %in% c("variation_in", "variation_out") && !(x >= 0 && x <= 1)) {
      stop(name, " must be in [0, 1] or NULL (inferred), got ", x, ".", call. = FALSE)
    }
    if (name == "within_group_depth" && !(x > 0)) {
      stop("within_group_depth must be positive, got ", x, ".", call. = FALSE)
    }
    if (name %in% c("between_group_depth", "draws_parameter") && !(x >= 0)) {
      stop(name, " must be non-negative, got ", x, ".", call. = FALSE)
    }
    if (name == "num_groups" && !(x >= 1 && x == round(x))) {
      stop("num_groups must be a positive whole number or NULL (inferred), got ", x, ".",
           call. = FALSE)
    }
  }

  # Given, and not 0 (NULL, "infer", counts as nonzero).
  nonzero <- function(name) given(cfg, name) && !identical(cfg[[name]], 0) && !identical(cfg[[name]], 0L)
  if (given(cfg, "hierarchy_model") && cfg$hierarchy_model == "bradley_terry" && nonzero("draws_parameter")) {
    stop("hierarchy_model \"bradley_terry\" fixes draws_parameter at 0, but draws_parameter = ",
         format(cfg$draws_parameter), " was given. Use hierarchy_model \"bradley_terry_draws\" ",
         "to model draws.", call. = FALSE)
  }
  if (cfg$interaction == "independent" && nonzero("between_group_depth")) {
    stop("interaction \"independent\" fixes between_group_depth at 0, but between_group_depth = ",
         format(cfg$between_group_depth), " was given. Use interaction \"coupled\" to fit between_group_depth.",
         call. = FALSE)
  }
  invisible(cfg)
}

# The checks that need the graph, then the sampler's parameters from the presets
# and the explicit values (C++ core).
resolve_config <- function(cfg, has_neutral, num_nodes) {
  if (!given(cfg, "hierarchy_model") && !has_neutral && given(cfg, "draws_parameter") &&
      !identical(as.numeric(cfg$draws_parameter), 0)) {
    stop("draws_parameter = ", format(cfg$draws_parameter), " was given, but G has no neutral ",
         "edges, so hierarchy_model resolves to \"bradley_terry\", which fixes ",
         "draws_parameter at 0. Pass hierarchy_model \"bradley_terry_draws\" to fit a draw ",
         "rate anyway.", call. = FALSE)
  }
  if (given(cfg, "hierarchy_model") && cfg$hierarchy_model == "bradley_terry" && has_neutral) {
    stop("hierarchy_model \"bradley_terry\" has no draws, but G has neutral edges. Use ",
         "hierarchy_model \"bradley_terry_draws\" (the default when G has neutral edges), ",
         "or remove the neutral edges.", call. = FALSE)
  }
  if (!is.null(cfg$num_groups) && cfg$num_groups > num_nodes) {
    stop("num_groups = ", cfg$num_groups, " is larger than the number of nodes (", num_nodes,
         ").", call. = FALSE)
  }
  do.call(.ch_resolve_model, c(model_choice(cfg), list(has_neutral = has_neutral)))
}

#' @export
print.ch_config <- function(x, ...) {
  shown <- vapply(names(x), function(n) {
    v <- x[[n]]
    if (is.null(v)) {
      if (n %in% c("group_attribute", "hierarchy_attribute")) return(NA_character_)
      return(paste0(n, " = NULL"))
    }
    paste0(n, " = ", deparse(v))
  }, character(1))
  cat("<ch_config>\n", paste0("  ", stats::na.omit(shown), collapse = "\n"), "\n", sep = "")
  invisible(x)
}
