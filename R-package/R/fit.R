#' Sample the posterior of the community-hierarchy model
#'
#' Sample the posterior of the configured community-hierarchy model for a
#' directed graph.
#'
#' @param G Interactions between nodes: a directed [igraph][igraph::igraph]
#'   graph, or a data frame of edges whose first two columns are the endpoints
#'   (as for [igraph::graph_from_data_frame()]).  An edge with
#'   `type = "neutral"` counts as a draw in the Davidson model (e.g. a tie in
#'   sports, a reciprocated nomination in a social network); if edges have a
#'   `type`, every edge must be `"dominant"` or `"neutral"`.  Edges can carry
#'   `weight` attributes, which can be modeled by a weighted SBM depending on the
#'   configuration (without it, a weight is a number of interactions and must be
#'   a whole number); parallel edges are summed.  Self-loops are not allowed.
#'   The order of the vertices is the node order of every per-node result.
#' @param config Model specification, from [ch_config()].  Default `ch_config()`.
#' @param vertices With a data frame `G`: an optional data frame of vertices
#'   whose first column is the vertex name.  It carries node attributes (such as
#'   `group_attribute`) and adds isolated nodes.  Default `NULL`.
#' @param group_graph If given, the model is fit in two-layer mode: this graph
#'   (an undirected igraph graph or an edge data frame on the same vertex names)
#'   determines the groups while `G` determines the ranks (still coupled by the
#'   model).  Default `NULL`.
#' @param source_high_rank `TRUE`: a directed edge u -> v is a win for u over v.
#'   `FALSE`: a win for v over u.  Either way, higher scores mean higher rank.
#'   Default `TRUE`.
#' @param num_chains Independent chains (>= 1), run in parallel threads.
#'   Default 4.
#' @param num_samples Samples recorded per chain after warm-up (>= 0).  0 records
#'   the state after warm-up once, without moving it: with `num_warmup = 0`, the
#'   description length of a given `initial_partition` / `initial_scores`.
#'   Default 1000.
#' @param num_warmup Warm-up samples per chain before samples are recorded
#'   (>= 0).  Default 500.
#' @param sweeps_per_sample Sweeps, one proposal per node, between recorded
#'   samples (>= 1).  Default 10.
#' @param num_tempering_chains Parallel tempering replicas per chain (>= 1) on a
#'   geometric ladder of inverse temperatures up to 1; only the replica at 1, the
#'   posterior, is recorded.  Default 1 (no parallel tempering).
#' @param merge_split_enabled Collective merge/split moves (Peixoto 2020):
#'   expensive moves that often improve mixing over partitions.  Default `TRUE`.
#' @param initial_partition Starting community labels, one per node (any
#'   labels).  Default: greedy modularity (Clauset, Newman and Moore 2004) on the
#'   undirected network (or on `group_graph`).
#' @param initial_scores Starting scores, one per node, used as given.  Default:
#'   (wins - losses) / (wins + losses + draws) over distinct opponents.
#' @param initial_individual_depth Starting value of the inferred sigma_I (> 0).
#'   Default: drawn from the hyperprior.
#' @param initial_group_depth Starting value of the inferred sigma_G (>= 0).
#'   Default: drawn from the hyperprior.
#' @param num_groups_fixed Hold the number of groups at that of the initial
#'   partition (`ch_config(num_groups = q)` fixes it at q).  Default `FALSE`.
#' @param seed Random seed in \[0, 2^30); chain c uses `seed + c`.  With the same
#'   seed a fit is identical on every platform and to the 'Python' package's.
#'   Default: drawn from R's random number generator, so [set.seed()] makes a
#'   fit repeatable.
#' @param timeout Wall-clock limit in seconds (> 0).  When it expires the fit
#'   stops and returns the samples recorded so far, with a warning.  Default
#'   `NULL` (no limit).  Interrupting (Esc or Ctrl-C) stops a fit at any time.
#' @param show_progress Print progress (warm-up and sampling) to the console.
#'   Default: `interactive()`.
#'
#' @return An object of class `ch_fit`: the recorded samples, read with
#'   [network_properties()], [node_properties()], [consensus_partition()],
#'   [samples()], [diagnostics()], [direction_loo()],
#'   [direction_probabilities()], [mdl()] and the plots.
#' @examples
#' # Four players: a beats b and c, b beats c, c and d draw twice.
#' games <- data.frame(winner = c("a", "a", "b", "c"), loser = c("b", "c", "c", "d"),
#'                     type = c("dominant", "dominant", "dominant", "neutral"),
#'                     weight = c(1, 1, 1, 2))
#' fit <- ch_fit(games, num_chains = 1, num_samples = 50, num_warmup = 20,
#'               seed = 1, show_progress = FALSE)
#' print(fit)
#' @export
ch_fit <- function(G, config = ch_config(), vertices = NULL, group_graph = NULL,
                   source_high_rank = TRUE, num_chains = 4, num_samples = 1000,
                   num_warmup = 500, sweeps_per_sample = 10,
                   num_tempering_chains = 1,
                   merge_split_enabled = TRUE, initial_partition = NULL,
                   initial_scores = NULL, initial_individual_depth = NULL,
                   initial_group_depth = NULL, num_groups_fixed = FALSE, seed = NULL,
                   timeout = NULL, show_progress = interactive()) {
  if (!inherits(config, "ch_config")) stop("config must come from ch_config().", call. = FALSE)
  g <- as_directed_graph(G, vertices)
  n <- igraph::vcount(g)
  nodes <- node_labels(g)

  check_count <- function(x, name, min) {
    if (!(is_number(x) && x == round(x) && x >= min)) {
      stop(sprintf("%s must be a whole number >= %d.", name, min), call. = FALSE)
    }
    as.integer(x)
  }
  run <- list(
    num_chains = check_count(num_chains, "num_chains", 1),
    num_samples = check_count(num_samples, "num_samples", 0),
    num_warmup = check_count(num_warmup, "num_warmup", 0),
    sweeps_per_sample = check_count(sweeps_per_sample, "sweeps_per_sample", 1),
    num_tempering_chains = check_count(num_tempering_chains, "num_tempering_chains", 1)
  )
  if (!is.null(timeout) && !(is_number(timeout) && timeout > 0)) {
    stop("timeout must be a positive number or NULL.", call. = FALSE)
  }
  for (name in c("source_high_rank", "merge_split_enabled", "num_groups_fixed", "show_progress")) {
    if (!is_flag(get(name))) stop(name, " must be TRUE or FALSE.", call. = FALSE)
  }
  if (is.null(seed)) seed <- sample.int(1000000L, 1L) - 1L
  if (!(is_number(seed) && seed == round(seed) && seed >= 0 && seed < 2^30)) {
    stop("seed must be a whole number in [0, 2^30).", call. = FALSE)
  }
  for (name in c("initial_individual_depth", "initial_group_depth")) {
    x <- get(name)
    if (!is.null(x) && !(is_number(x) && (x > 0 || (x == 0 && name == "initial_group_depth")))) {
      stop(name, if (name == "initial_group_depth") " must be >= 0." else " must be > 0.",
           call. = FALSE)
    }
  }

  # Left out, weighted_SBM models the weights as strengths exactly when the network
  # that drives the communities has weights other than 1.
  weighted_SBM <- if (given(config, "weighted_SBM")) config$weighted_SBM else
    has_weights(if (is.null(group_graph)) g else group_graph)
  edges <- interactions(g, weighted_SBM)
  has_neutral <- any(edges$neutral)
  model <- resolve_config(config, has_neutral, n)
  hierarchy_model <- model$hierarchy_model
  model$hierarchy_model <- NULL

  group_edges <- NULL
  if (!is.null(group_graph)) group_edges <- group_layer(group_graph, nodes)

  partition_fixed <- !is.null(config$group_attribute)
  if (partition_fixed) {
    if (!is.null(initial_partition)) {
      warning("initial_partition is replaced by the group_attribute.", call. = FALSE)
    }
    initial_partition <- node_attribute(g, config$group_attribute)
  }
  # NULL: the core's default start (greedy modularity), as in every binding.
  if (!is.null(initial_partition)) {
    initial_partition <- relabel_partition(initial_partition, n, model$num_groups)
  }

  scores_fixed <- !is.null(config$hierarchy_attribute)
  if (scores_fixed) {
    if (!is.null(initial_scores)) {
      warning("initial_scores are replaced by the hierarchy_attribute.", call. = FALSE)
    }
    initial_scores <- node_attribute(g, config$hierarchy_attribute)
    if (!is.numeric(initial_scores) || any(!is.finite(initial_scores))) {
      stop("The hierarchy_attribute must be a finite number on every node.", call. = FALSE)
    }
  }
  # NULL: the core's default (win fractions).  Given scores that are not fixed start
  # sigma_I at their RMS (also in the core).
  if (!is.null(initial_scores) && (!is.numeric(initial_scores) || length(initial_scores) != n ||
                                   any(!is.finite(initial_scores)))) {
    stop("initial_scores must be ", n, " finite numbers, one per node.", call. = FALSE)
  }

  opts <- c(model, run, list(
    initial_individual_depth = initial_individual_depth, initial_group_depth = initial_group_depth,
    num_groups_fixed = num_groups_fixed, weighted_SBM = weighted_SBM,

    merge_split_enabled = merge_split_enabled, seed = as.integer(seed),
    timeout = if (is.null(timeout)) Inf else as.numeric(timeout)))
  opts <- opts[!vapply(opts, is.null, logical(1))]
  # C++ reads absent optional entries as NULL (inferred).
  for (name in c("variation_in", "variation_out", "individual_depth", "group_depth",
                 "draws_parameter", "num_groups", "initial_individual_depth",
                 "initial_group_depth")) {
    if (!name %in% names(opts)) opts[name] <- list(NULL)
  }

  out <- .ch_fit_native(
    n, as.integer(edges$from - 1L), as.integer(edges$to - 1L), edges$neutral,
    as.numeric(edges$weight), source_high_rank,
    as.integer(if (is.null(group_edges)) integer() else group_edges$a - 1L),
    as.integer(if (is.null(group_edges)) integer() else group_edges$b - 1L),
    as.numeric(if (is.null(group_edges)) numeric() else group_edges$weight),
    !is.null(group_edges), as.integer(initial_partition), partition_fixed,
    as.numeric(initial_scores), scores_fixed, opts, show_progress)
  native <- new.env(parent = emptyenv())
  native$handle <- out$native

  expected <- run$num_chains * max(run$num_samples, 1)
  recorded <- nrow(out$partitions)
  if (recorded == 0) {
    warning(sprintf(paste0(
      "The %gs timeout expired during burn-in, before a single sample was recorded. ",
      "The result is NOT a fit. Pass a larger timeout or reduce num_warmup / ",
      "num_samples."), timeout), call. = FALSE)
  } else if (recorded < expected) {
    warning(sprintf(paste0(
      "The %gs timeout expired after %d of %d samples. The result is based only on ",
      "those, so it is noisier than requested and may not have converged. Pass a ",
      "larger timeout to collect the full run."), timeout, recorded, expected), call. = FALSE)
  }
  colnames(out$partitions) <- colnames(out$scores) <- as.character(nodes)
  structure(list(nodes = nodes, params = as.data.frame(out$params),
                 partitions = out$partitions, scores = out$scores, config = config,
                 hierarchy_model = hierarchy_model, seed = as.integer(seed),
                 settings = run, version = as.character(utils::packageVersion("communityhierarchy")),
                 # The edges of G as the core read them, for direction_loo(): a won
                 # against b, or they drew; nodes numbered from 1.
                 interactions = as.data.frame(out$interactions),
                 native = native),
            class = "ch_fit")
}

# --- input ----------------------------------------------------------------------

as_directed_graph <- function(G, vertices = NULL) {
  if (inherits(G, "igraph")) {
    if (!is.null(vertices)) stop("vertices is only used with a data frame G.", call. = FALSE)
    if (!igraph::is_directed(G)) {
      stop("G must be a directed graph. Mark draws with type = \"neutral\".", call. = FALSE)
    }
    g <- G
  } else if (is.data.frame(G)) {
    if (ncol(G) < 2) stop("A data frame G needs two columns of endpoints.", call. = FALSE)
    g <- igraph::graph_from_data_frame(G, directed = TRUE, vertices = vertices)
  } else {
    stop("G must be an igraph graph or a data frame of edges.", call. = FALSE)
  }
  if (igraph::vcount(g) < 2) stop("G must have at least two nodes.", call. = FALSE)
  if (igraph::ecount(g) == 0) stop("G has no edges.", call. = FALSE)
  g
}

node_labels <- function(g) {
  nm <- igraph::V(g)$name
  if (is.null(nm)) seq_len(igraph::vcount(g)) else nm
}

check_weights <- function(w, integer, what) {
  if (!is.numeric(w) || any(!is.finite(w)) || any(w <= 0)) {
    stop(what, " weights must be finite and positive.", call. = FALSE)
  }
  if (integer && any(w != round(w))) {
    stop("Without weighted_SBM a weight is a number of interactions and must be a whole ",
         "number. Leave weighted_SBM out, or set it to TRUE, for real-valued weights.",
         call. = FALSE)
  }
}

# Whether a graph (igraph or data frame of edges) has a weight other than 1.
has_weights <- function(x) {
  w <- if (inherits(x, "igraph")) igraph::E(x)$weight else if (is.data.frame(x)) x$weight
  !is.null(w) && any(w != 1)
}

# Edges of G as 1-based endpoints, a neutral flag and weights.
interactions <- function(g, weighted) {
  el <- igraph::as_edgelist(g, names = FALSE)
  if (any(el[, 1] == el[, 2])) {
    stop("G has a self-loop; a node cannot interact with itself.", call. = FALSE)
  }
  type <- igraph::edge_attr(g, "type")
  if (is.null(type)) {
    neutral <- rep(FALSE, nrow(el))
  } else {
    type <- as.character(type)
    if (anyNA(type) || !all(type %in% c("dominant", "neutral"))) {
      stop("Every edge type must be \"dominant\" or \"neutral\".", call. = FALSE)
    }
    neutral <- type == "neutral"
  }
  w <- igraph::edge_attr(g, "weight")
  if (is.null(w)) {
    w <- rep(1, nrow(el))
  } else {
    check_weights(w, !weighted, "Edge")
  }
  list(from = el[, 1], to = el[, 2], neutral = neutral, weight = as.numeric(w))
}

group_layer <- function(group_graph, nodes) {
  if (is.data.frame(group_graph)) {
    group_graph <- igraph::graph_from_data_frame(group_graph, directed = FALSE)
  }
  if (!inherits(group_graph, "igraph")) {
    stop("group_graph must be an igraph graph or a data frame of edges.", call. = FALSE)
  }
  if (igraph::is_directed(group_graph)) stop("group_graph must be undirected.", call. = FALSE)
  gn <- node_labels(group_graph)
  if (length(gn) != length(nodes) || !setequal(as.character(gn), as.character(nodes))) {
    stop("group_graph must have the same vertices as G.", call. = FALSE)
  }
  el <- igraph::as_edgelist(group_graph, names = FALSE)
  if (any(el[, 1] == el[, 2])) stop("group_graph has a self-loop.", call. = FALSE)
  w <- igraph::edge_attr(group_graph, "weight")
  if (is.null(w)) w <- rep(1, nrow(el)) else check_weights(w, FALSE, "group_graph")
  idx <- match(as.character(gn), as.character(nodes))
  list(a = idx[el[, 1]], b = idx[el[, 2]], weight = as.numeric(w))
}

node_attribute <- function(g, name) {
  x <- igraph::vertex_attr(g, name)
  if (is.null(x)) stop("No node attribute \"", name, "\" in G.", call. = FALSE)
  if (anyNA(x)) stop("The node attribute \"", name, "\" is missing on some nodes.", call. = FALSE)
  x
}

# Any labels -> 0..K-1, in sorted order of the labels.
relabel_partition <- function(p, n, num_groups) {
  if (length(p) != n || anyNA(p)) {
    stop("A partition must give a group to each of the ", n, " nodes.", call. = FALSE)
  }
  out <- match(p, sort(unique(p))) - 1L
  if (!is.null(num_groups) && max(out) + 1L != num_groups) {
    stop("The partition has ", max(out) + 1L, " groups, but num_groups = ", num_groups, ".",
         call. = FALSE)
  }
  out
}
