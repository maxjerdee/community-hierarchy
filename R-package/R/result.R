check_fit <- function(fit) {
  if (!inherits(fit, "ch_fit")) stop("fit must come from ch_fit().", call. = FALSE)
  if (nrow(fit$partitions) == 0) stop("The fit has no samples.", call. = FALSE)
}

# The C++ FitResult of a fit: the handle made by ch_fit(), or, after saveRDS() /
# readRDS() (which do not keep handles), one rebuilt once from the samples.
native <- function(fit) {
  env <- fit$native
  if (!is.environment(env)) {
    env <- new.env(parent = emptyenv())
  }
  if (!.ch_handle_valid(env$handle)) {
    env$handle <- .ch_build_result(fit$params, fit$partitions, fit$scores)
  }
  env$handle
}

# 0-based groups from the core -> 1-based groups in R.
groups_r <- function(g) as.integer(g) + 1L

#' Posterior summary of the network-level parameters
#'
#' @param fit A fit from [ch_fit()].
#' @param prob Probability mass of the highest-density intervals, in (0, 1):
#'   each is the smallest interval holding that fraction of the samples.
#'   Default 0.90.
#' @return A data frame with columns `parameter`, `mean`, `std` (sample standard
#'   deviation), `hdi_lo` and `hdi_hi` (the highest-density interval).  One row
#'   for each of, in order, `num_groups`, `total_depth` (sigma_T), `alignment`
#'   (the fraction of score variance explained by the groups), `within_group_depth`
#'   (sigma_w), `between_group_depth` (sigma_b), `draws_parameter`, `density_in`,
#'   `density_out`, `variation_in`, `variation_out` and `degree_correction`.
#' @examples
#' G <- igraph::graph_from_data_frame(data.frame(
#'   winner = c("a", "a", "b", "c"), loser = c("b", "c", "c", "d"),
#'   type = c("dominant", "dominant", "dominant", "neutral")))
#' fit <- ch_fit(G, num_chains = 1, num_samples = 50, num_warmup = 20,
#'               seed = 1, show_progress = FALSE)
#' network_properties(fit)
#' @export
network_properties <- function(fit, prob = 0.90) {
  check_fit(fit)
  if (!(is_number(prob) && prob > 0 && prob < 1)) stop("prob must be in (0, 1).", call. = FALSE)
  as.data.frame(.ch_network_properties(native(fit), prob))
}

#' Inferred groups and scores of the nodes
#'
#' @inheritParams network_properties
#' @param sort `TRUE`: rows sorted by `score_mean`, highest first.  `FALSE`: rows
#'   in the order of the vertices of `G`.  Default `TRUE`.
#' @return A data frame with one row per node, with columns `node` (the name in
#'   `G`), `score_mean`, `score_std` (posterior standard deviation), `group` (of
#'   [consensus_partition()]) and `group_score_mean` (mean of `score_mean` over
#'   the node's group).
#' @examples
#' G <- igraph::graph_from_data_frame(data.frame(
#'   winner = c("a", "a", "b", "c"), loser = c("b", "c", "c", "d"),
#'   type = c("dominant", "dominant", "dominant", "neutral")))
#' fit <- ch_fit(G, num_chains = 1, num_samples = 50, num_warmup = 20,
#'               seed = 1, show_progress = FALSE)
#' head(node_properties(fit))  # the highest scores
#' @export
node_properties <- function(fit, sort = TRUE) {
  check_fit(fit)
  d <- .ch_node_properties(native(fit))
  out <- data.frame(node = fit$nodes, score_mean = d$score_mean, score_std = d$score_std,
                    group = groups_r(d$group), group_score_mean = d$group_score_mean)
  if (isTRUE(sort)) {
    out <- out[order(-out$score_mean), ]
    rownames(out) <- NULL
  }
  out
}

#' Point estimate of the partition
#'
#' The maximum-overlap consensus (Peixoto 2021), as graph-tool's
#' `partition_overlap_center`: a greedy search for the partition that agrees
#' with the most node labels across the samples, after optimally relabelling
#' each sample.
#'
#' @inheritParams network_properties
#' @param min_samples Minimum number of samples the consensus is based on.  The
#'   samples are thinned for efficiency to max(min_samples, ESS), ESS being the
#'   effective sample size of `H_A_b`, a proxy for partition mixing (the `H_A_b`
#'   row of [diagnostics()]).  All samples are used when there are fewer than
#'   `min_samples`; 0 disables thinning.  Default 1000.
#' @return An integer vector of group labels, named by node, numbered from 1 in
#'   order of ascending mean posterior score.
#' @examples
#' G <- igraph::graph_from_data_frame(data.frame(
#'   winner = c("a", "a", "b", "c"), loser = c("b", "c", "c", "d"),
#'   type = c("dominant", "dominant", "dominant", "neutral")))
#' fit <- ch_fit(G, num_chains = 1, num_samples = 50, num_warmup = 20,
#'               seed = 1, show_progress = FALSE)
#' consensus_partition(fit)
#' @export
consensus_partition <- function(fit, min_samples = 1000) {
  check_fit(fit)
  if (!(is_number(min_samples) && min_samples >= 0)) {
    stop("min_samples must be a number >= 0.", call. = FALSE)
  }
  p <- .ch_consensus_partition(native(fit), as.integer(min_samples))
  stats::setNames(groups_r(p), as.character(fit$nodes))
}

#' Minimum description length
#'
#'
#' @inheritParams network_properties
#' @return A number.
#' @export
mdl <- function(fit) {
  check_fit(fit)
  .ch_mdl_value(native(fit))
}

#' Predicted outcome of an interaction
#'
#' Posterior-predictive probabilities of the outcomes of an interaction between
#' `a` and `b`.
#'
#' @inheritParams network_properties
#' @param a,b Node names as given in the graph.
#' @param draws_allowed `TRUE`: include draws as an outcome.  `FALSE`: exclude
#'   them.  Default `TRUE`.
#' @return A vector of probabilities named by outcome: the winner, `a` or `b`,
#'   or `"draw"`.  For example `c(Spain = 0.62, draw = 0.24, Morocco = 0.14)`.
#' @examples
#' G <- igraph::graph_from_data_frame(data.frame(
#'   winner = c("a", "a", "b", "c"), loser = c("b", "c", "c", "d"),
#'   type = c("dominant", "dominant", "dominant", "neutral")))
#' fit <- ch_fit(G, num_chains = 1, num_samples = 50, num_warmup = 20,
#'               seed = 1, show_progress = FALSE)
#' direction_probabilities(fit, "a", "b")
#' direction_probabilities(fit, "a", "b", draws_allowed = FALSE)
#' @export
direction_probabilities <- function(fit, a, b, draws_allowed = TRUE) {
  check_fit(fit)
  idx <- match(as.character(c(a, b)), as.character(fit$nodes))
  if (length(idx) != 2 || anyNA(idx)) stop("a and b must be nodes of the fitted graph.", call. = FALSE)
  if (!is_flag(draws_allowed)) stop("draws_allowed must be TRUE or FALSE.", call. = FALSE)
  if (idx[1] == idx[2]) stop("a and b are the same node.", call. = FALSE)
  names_ab <- as.character(fit$nodes[idx])
  if (draws_allowed && "draw" %in% names_ab) {
    stop("A node named \"draw\" clashes with the draw entry; pass draws_allowed = FALSE.",
         call. = FALSE)
  }
  p <- .ch_direction_probabilities(native(fit), idx[1] - 1L,
                                   idx[2] - 1L, draws_allowed)
  stats::setNames(p, if (draws_allowed) c(names_ab[1], "draw", names_ab[2]) else names_ab)
}

#' Leave-one-out cross-validation of the interaction outcomes
#'
#' Leave-one-out cross-validation of the interaction outcomes by Pareto-smoothed
#' importance sampling (PSIS-LOO; Vehtari, Gelman and Gabry 2017), as ArviZ's
#' `loo` and the `loo` package.
#'
#' @inheritParams network_properties
#' @param predict_neutral `TRUE`: predict every outcome, win, loss or draw, with
#'   the Davidson model.  `FALSE`: predict only who wins the decisive
#'   interactions, knowing that they are decisive: with Bradley-Terry (the Davidson
#'   probabilities given that the interaction is a win or loss), each interaction
#'   left out of the posterior by its Bradley-Terry likelihood, so only who won is
#'   left out.  Default `TRUE`.
#' @return A list with `accuracy`: the share of decisive interactions whose winner
#'   had leave-one-out probability above 1/2 of beating the loser; and
#'   `log_likelihood`: the mean leave-one-out log probability of the outcome (the
#'   elpd per interaction).  Both with standard errors (`accuracy_se`,
#'   `log_likelihood_se`) and the numbers of interactions considered
#'   (`accuracy_num`, `log_likelihood_num`).
#' @examples
#' G <- igraph::graph_from_data_frame(data.frame(
#'   winner = c("a", "a", "b", "c"), loser = c("b", "c", "c", "d"),
#'   type = c("dominant", "dominant", "dominant", "neutral")))
#' fit <- ch_fit(G, num_chains = 1, num_samples = 50, num_warmup = 20,
#'               seed = 1, show_progress = FALSE)
#' suppressWarnings(direction_loo(fit))  # few samples: some Pareto k > 0.7
#' @export
direction_loo <- function(fit, predict_neutral = TRUE) {
  if (!is_flag(predict_neutral)) {
    stop("predict_neutral must be TRUE or FALSE.", call. = FALSE)
  }
  d <- direction_loo_edges(fit, predict_neutral)
  w <- d$weight
  dec <- !d$draw
  if (predict_neutral) {
    ll <- d$elpd / w; lw <- w; k <- d$pareto_k
  } else {
    ll <- log(d$p_win[dec]); lw <- w[dec]; k <- d$pareto_k[dec]
  }
  if (any(k > 0.7)) {
    warning(sprintf(paste0("%d edges have Pareto k > 0.7: their leave-one-out ",
                           "estimates are unreliable."), sum(k > 0.7)), call. = FALSE)
  }
  mean_se <- function(x, wt) {
    n <- sum(wt)
    if (n == 0) return(c(NaN, NaN, 0))
    m <- sum(wt * x) / n
    v <- if (n > 1) sum(wt * (x - m)^2) / (n - 1) else NaN
    c(m, sqrt(v / n), n)
  }
  acc <- mean_se(as.numeric(d$p_win[dec] > 0.5), w[dec])
  l <- mean_se(ll, lw)
  list(accuracy = acc[1],
       accuracy_se = if (acc[3] > 0) sqrt(acc[1] * (1 - acc[1]) / acc[3]) else NaN,
       accuracy_num = as.integer(round(acc[3])),
       log_likelihood = l[1], log_likelihood_se = l[2],
       log_likelihood_num = as.integer(round(l[3])))
}

# Per-edge leave-one-out: one row per edge, in edge order, with winner, loser (for
# a draw, as in G), draw, weight, elpd (weight times the log predictive density of
# the outcome), pareto_k and p_win (decided edges: the leave-one-out probability
# that the winner beats the loser given a decision; NA for draws).  predict_neutral
# as in direction_loo(): with FALSE, each decided edge is left out by its
# Bradley-Terry likelihood (so the posterior keeps the fact that it was decided) and
# only the decided edges are returned.
direction_loo_edges <- function(fit, predict_neutral = TRUE) {
  check_fit(fit)
  if (is.null(fit$interactions)) {
    stop("This fit has no edges recorded (made by an older version); refit to cross-validate.",
         call. = FALSE)
  }
  e <- fit$interactions
  r <- .ch_direction_loo(native(fit), as.integer(e$a - 1L), as.integer(e$b - 1L), e$draw,
                         as.numeric(e$weight), 1, predict_neutral)
  p_win <- r$p_win
  p_win[e$draw] <- NA_real_
  d <- data.frame(winner = fit$nodes[e$a], loser = fit$nodes[e$b], draw = e$draw,
                  weight = e$weight, elpd = r$elpd, pareto_k = r$pareto_k, p_win = p_win)
  if (predict_neutral) d else `rownames<-`(d[!d$draw, ], NULL)
}

#' All recorded samples
#'
#' @inheritParams network_properties
#' @param what `"parameters"`: a data frame with one row per sample.  In order,
#'   the columns are
#'   - `chain_id` (from 1) and `beta` (inverse temperature of the recorded
#'     replica);
#'   - the network parameters `num_groups`, `total_depth`, `alignment`,
#'     `within_group_depth`, `between_group_depth`, `draws_parameter`, `density_in`,
#'     `density_out`, `variation_in`, `variation_out` and `degree_correction`;
#'   - the description-length terms in nats: `H_A_b` (full SBM description
#'     length), of which `H_b` is the partition prior; `H_Adir_G_A_s_nu` (edge
#'     directions); `H_s_G_b_depths` (scores given the partition).
#'
#'   `"scores"` or `"groups"`: a samples x nodes matrix of scores or of group
#'   labels (the sampler's own, from 1: a permutation of them is meaningless).
#'   Default `"parameters"`.
#' @return A data frame or a matrix.
#' @examples
#' G <- igraph::graph_from_data_frame(data.frame(
#'   winner = c("a", "a", "b", "c"), loser = c("b", "c", "c", "d"),
#'   type = c("dominant", "dominant", "dominant", "neutral")))
#' fit <- ch_fit(G, num_chains = 1, num_samples = 50, num_warmup = 20,
#'               seed = 1, show_progress = FALSE)
#' head(samples(fit))
#' @export
samples <- function(fit, what = c("parameters", "scores", "groups")) {
  if (!inherits(fit, "ch_fit")) stop("fit must come from ch_fit().", call. = FALSE)
  what <- match.arg(what)
  if (what == "scores") return(fit$scores)
  if (what == "groups") return(fit$partitions + 1L)
  d <- fit$params
  d$chain_id <- d$chain_id + 1L
  d
}

#' MCMC convergence diagnostics
#'
#' MCMC convergence diagnostics (Vehtari et al. 2021), reproducing ArviZ's
#' `ess(method = "bulk")` and `rhat()` (and the `posterior` package's `ess_bulk()`
#' and `rhat()`).
#'
#' The bulk effective sample size (`ess_bulk`) is the number of independent draws
#' the correlated MCMC samples are worth, with each chain split in half so that
#' chains which disagree, or drift, lower it too.  R-hat compares the spread
#' between those half-chains with the spread within them, and is near 1 (below
#' about 1.01) when they agree.
#'
#' @inheritParams network_properties
#' @return A data frame with columns `quantity`, `num_samples`, `ess_bulk` and
#'   `rhat`.  The first row is the median over the individual
#'   scores (each relative to the mean score of its sample), the second the SBM
#'   description length `H_A_b`, and the rest the network-level parameters of
#'   [network_properties()].  R-hat is `NaN` if only one chain is used or if the
#'   parameter is fixed.
#' @examples
#' G <- igraph::graph_from_data_frame(data.frame(
#'   winner = c("a", "a", "b", "c"), loser = c("b", "c", "c", "d"),
#'   type = c("dominant", "dominant", "dominant", "neutral")))
#' fit <- ch_fit(G, num_chains = 2, num_samples = 50, num_warmup = 20,
#'               seed = 1, show_progress = FALSE)
#' diagnostics(fit)
#' @export
diagnostics <- function(fit) {
  check_fit(fit)
  as.data.frame(.ch_diagnostics(native(fit)))
}

#' @export
print.ch_fit <- function(x, ...) {
  # One line: the number of samples, and the posterior mean and 90% HDI of
  # num_groups, total_depth and alignment (left out when the model fixes it).
  n_samples <- nrow(x$partitions)
  line <- sprintf("<ch_fit>, %d samples", n_samples)
  if (n_samples > 0) {
    np <- network_properties(x)
    row <- function(name) as.list(np[np$parameter == name, ])
    g <- row("num_groups"); t <- row("total_depth"); a <- row("alignment")
    parts <- c(sprintf("num_groups %.1f [%.0f, %.0f]", g$mean, g$hdi_lo, g$hdi_hi),
               sprintf("total_depth %.2f [%.2f, %.2f]", t$mean, t$hdi_lo, t$hdi_hi))
    if (a$std > 0) {
      parts <- c(parts, sprintf("alignment %.2f [%.2f, %.2f]", a$mean, a$hdi_lo, a$hdi_hi))
    }
    line <- paste0(line, ": ", paste(parts, collapse = ", "))
  }
  cat(line, "\n", sep = "")
  invisible(x)
}

#' @export
summary.ch_fit <- function(object, prob = 0.90, ...) network_properties(object, prob)
