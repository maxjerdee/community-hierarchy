test_that("a fit returns summaries in node order", {
  fit <- quick(games())
  expect_s3_class(fit, "ch_fit")
  np <- network_properties(fit)
  expect_named(np, c("parameter", "mean", "std", "hdi_lo", "hdi_hi"))
  expect_true(all(c("alignment", "total_depth", "num_groups") %in% np$parameter))
  nodes <- node_properties(fit, sort = FALSE)
  expect_equal(nodes$node, c("a", "b", "c", "d", "e", "f"))
  sorted <- node_properties(fit)
  expect_false(is.unsorted(-sorted$score_mean))
  expect_equal(sorted[order(sorted$node), ], nodes, ignore_attr = TRUE)
  expect_true(min(nodes$group) == 1)
  cp <- consensus_partition(fit)
  expect_named(cp, nodes$node)
  expect_equal(unname(cp), nodes$group)
  p <- direction_probabilities(fit, "a", "f")
  expect_equal(sum(p), 1)
  expect_named(p, c("a", "draw", "f"))
  expect_named(direction_probabilities(fit, "a", "f", draws_allowed = FALSE), c("a", "f"))
  expect_error(direction_probabilities(fit, "a", "a"), "same node")
  expect_true(is.finite(mdl(fit)))
  expect_equal(dim(samples(fit, "scores")), c(30L, 6L))
  out <- capture.output(print(fit))
  expect_length(out, 1)
  expect_match(out, "^<ch_fit>, 30 samples: num_groups .*, total_depth .*, alignment ")
})

test_that("a seed makes a fit repeatable, and set.seed() does without one", {
  expect_identical(quick(games())$scores, quick(games())$scores)
  run <- function() {
    set.seed(5)
    ch_fit(games(), num_chains = 1, num_samples = 10, num_warmup = 2,
           show_progress = FALSE)$scores
  }
  expect_identical(run(), run())
})

test_that("several chains are numbered from 1", {
  fit <- ch_fit(games(), num_chains = 2, num_samples = 10, num_warmup = 2, seed = 3,
                show_progress = FALSE)
  expect_equal(sort(unique(samples(fit)$chain_id)), 1:2)
})

test_that("a fit survives saveRDS", {
  fit <- quick(games())
  f <- tempfile(fileext = ".rds")
  saveRDS(fit, f)
  expect_identical(node_properties(readRDS(f)), node_properties(fit))
})

test_that("reversed edges with source_high_rank = FALSE give the same nodes", {
  flipped <- igraph::graph_from_data_frame(games_df()[, c(2, 1, 3, 4)])
  a <- quick(games())
  b <- quick(flipped, source_high_rank = FALSE)
  # Same interactions; the vertex order differs, so compare by node.
  na <- node_properties(a)
  nb <- node_properties(b)
  expect_setequal(na$node, nb$node)
  expect_equal(a$hierarchy_model, "bradley_terry_draws")
})

test_that("known groups and scores are held fixed", {
  g <- games()
  igraph::V(g)$team <- c("x", "x", "y", "y", "z", "z")
  fit <- quick(g, ch_config(group_attribute = "team"))
  expect_true(all(apply(samples(fit, "groups"), 2, function(x) length(unique(x)) == 1)))
  igraph::V(g)$s <- seq(1, -1, length.out = 6)
  fit <- quick(g, ch_config(hierarchy_attribute = "s"))
  expect_true(all(apply(samples(fit, "scores"), 2, function(x) length(unique(x)) == 1)))
})

test_that("weighted and two-layer fits run", {
  w <- games()
  igraph::E(w)$weight <- igraph::E(w)$weight * 0.37
  expect_error(quick(w, ch_config(weighted_SBM = FALSE)), "whole number")
  expect_s3_class(quick(w, ch_config(weighted_SBM = TRUE)), "ch_fit")
  # left out, weighted_SBM follows the weights: on when any differs from 1.  The
  # same seed gives the same samples exactly when the setting resolved the same.
  same <- function(a, b) identical(samples(a)$H_A_b, samples(b)$H_A_b)
  expect_true(same(quick(w), quick(w, ch_config(weighted_SBM = TRUE))))
  unweighted <- igraph::delete_edge_attr(games(), "weight")
  expect_true(same(quick(unweighted), quick(unweighted, ch_config(weighted_SBM = FALSE))))
  expect_false(same(quick(unweighted), quick(unweighted, ch_config(weighted_SBM = TRUE))))
  igraph::E(unweighted)$weight <- 1
  expect_true(same(quick(unweighted), quick(unweighted, ch_config(weighted_SBM = FALSE))))
  layer <- igraph::graph_from_data_frame(
    data.frame(a = c("a", "b", "c", "d", "e"), b = c("b", "c", "d", "e", "f")), directed = FALSE)
  expect_false(same(quick(games(), group_graph = layer), quick(games())))
})

test_that("invalid input is rejected", {
  expect_error(quick(games(), ch_config(hierarchy_model = "bradley_terry")), "neutral edges")
  expect_error(quick(games_df()), "igraph::graph_from_data_frame")
  expect_error(quick(games(), group_graph = games_df()), "group_graph must be an igraph")
  loop <- igraph::graph_from_data_frame(data.frame(a = c("a", "b"), b = c("a", "c")))
  expect_error(quick(loop), "self-loop")
  bad_type <- games()
  igraph::E(bad_type)$type[1] <- "won"
  expect_error(quick(bad_type), "dominant")
  undirected <- igraph::make_ring(4)
  expect_error(quick(undirected), "directed")
  expect_error(quick(games(), initial_partition = 1:3), "each of the 6 nodes")
  expect_error(quick(games(), seed = -1), "seed")
  no_draws <- igraph::graph_from_data_frame(games_df()[games_df()$type == "dominant", ])
  expect_error(quick(no_draws, ch_config(draws_parameter = 1)), "no neutral edges")
})

test_that("a timeout warns and keeps the samples so far", {
  expect_warning(
    ch_fit(games(), num_chains = 1, num_samples = 1e6, num_warmup = 0, seed = 1,
           timeout = 0.2, show_progress = FALSE),
    "timeout expired")
})

test_that("there is no time limit by default", {
  expect_null(formals(ch_fit)$timeout)
  expect_error(ch_fit(games(), timeout = 0), "positive number or NULL")
})

test_that("diagnostics() reports the scores, H_A_b and every parameter", {
  fit <- ch_fit(games(), num_chains = 2, num_samples = 40, num_warmup = 5, seed = 3,
                show_progress = FALSE)
  d <- diagnostics(fit)
  expect_equal(d$quantity, c("relative_scores_median", "H_A_b",
                             network_properties(fit)$parameter))
  expect_equal(names(d), c("quantity", "num_samples", "ess_bulk", "ess_tail", "rhat"))
  expect_true(all(d$num_samples == 80L))
})

test_that("direction_loo() summarises the per-edge leave-one-out", {
  fit <- ch_fit(games(), num_chains = 2, num_samples = 40, num_warmup = 5, seed = 3,
                show_progress = FALSE)
  d <- direction_loo_edges(fit)
  dec <- !d$draw
  s <- suppressWarnings(direction_loo(fit))
  expect_equal(s$accuracy, sum(d$weight[dec] * (d$p_win[dec] > 0.5)) / sum(d$weight[dec]))
  expect_equal(s$log_likelihood, sum(d$elpd) / sum(d$weight))
  expect_equal(s$log_likelihood_num, as.integer(sum(d$weight)))
  expect_equal(s$accuracy_num, as.integer(sum(d$weight[dec])))
  # predict_neutral = FALSE: only the decided edges, each left out by its
  # Bradley-Terry likelihood (tested against ArviZ in the Python suite)
  e <- direction_loo_edges(fit, predict_neutral = FALSE)
  expect_false(any(e$draw))
  expect_equal(nrow(e), sum(dec))
  b <- suppressWarnings(direction_loo(fit, predict_neutral = FALSE))
  expect_equal(b$log_likelihood, sum(e$weight * log(e$p_win)) / sum(e$weight))
  expect_equal(b$accuracy, sum(e$weight * (e$p_win > 0.5)) / sum(e$weight))
  expect_error(direction_loo(fit, predict_neutral = "yes"))
})

test_that("the plots draw and return their data", {
  fit <- ch_fit(games(), num_chains = 2, num_samples = 30, num_warmup = 5, seed = 3,
                show_progress = FALSE)
  f <- tempfile(fileext = ".pdf")
  grDevices::pdf(f)
  on.exit(grDevices::dev.off(), add = TRUE)
  d <- plot_node_properties(fit)
  expect_equal(d, node_properties(fit, sort = FALSE))
  for (labels in c("all", "none")) expect_equal(plot_node_properties(fit, labels), d)
  expect_error(plot_node_properties(fit, "some"))
  expect_equal(plot_node_properties(fit, colors = rep("black", max(d$group))), d)
  expect_error(plot_node_properties(fit, colors = character()), "colors")
  # the saved table of node_properties() draws the same plot
  expect_equal(plot_node_properties(node_properties(fit)), node_properties(fit))
  expect_error(plot_node_properties(node_properties(fit)[, -3]), "score_std")
  A <- plot_adjacency_matrix(fit)
  expect_equal(dim(A), c(6L, 6L))
  expect_equal(sum(A), sum(fit$interactions$weight))
  expect_equal(plot_adjacency_matrix(fit, log_scale_weights = TRUE), A)
  tr <- plot_MCMC_entropy(fit)
  expect_equal(nrow(tr), 60L)
})

test_that("a short run warns that the partition has few effective samples", {
  expect_warning(
    communityhierarchy::ch_fit(games(), num_chains = 2, num_samples = 10, num_warmup = 2,
                               seed = 1, show_progress = FALSE),
    "effective sample size of the partition")
  g <- games()
  igraph::V(g)$team <- c("x", "x", "y", "y", "z", "z")
  expect_no_warning(
    communityhierarchy::ch_fit(g, ch_config(group_attribute = "team"), num_chains = 2,
                               num_samples = 10, num_warmup = 2, seed = 1,
                               show_progress = FALSE))
})
