# Plots of a fit, in base graphics: the R versions of the Python package's
# plot_node_properties, plot_adjacency_matrix and plot_MCMC_entropy.  Each draws
# on the current device (wrap in png() / pdf() to save) and returns its data
# invisibly.

# matplotlib's tab10, or tab20 for more than 10 communities, so a community has
# the same colour in R and in Python.
group_colours <- function(K) {
  tab10 <- c("#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd", "#8c564b",
             "#e377c2", "#7f7f7f", "#bcbd22", "#17becf")
  tab20 <- c("#1f77b4", "#aec7e8", "#ff7f0e", "#ffbb78", "#2ca02c", "#98df8a",
             "#d62728", "#ff9896", "#9467bd", "#c5b0d5", "#8c564b", "#c49c94",
             "#e377c2", "#f7b6d2", "#7f7f7f", "#c7c7c7", "#bcbd22", "#dbdb8d",
             "#17becf", "#9edae5")
  pal <- if (K <= 10) tab10 else tab20
  pal[(seq_len(K) - 1L) %% length(pal) + 1L]
}

#' Scatter plot of the inferred groups and scores
#'
#' Scores are plotted vertically, each with an error bar of +-1 posterior
#' standard deviation.  The consensus groups are arranged horizontally in
#' ascending order of mean score, each in its own colour with a horizontal line
#' at its mean score.  Draws on the current device (wrap in [grDevices::png()] or [grDevices::pdf()]
#' to save).
#'
#' @param fit A fit from [ch_fit()], or the table of its [node_properties()] (e.g.
#'   read back from a saved CSV).
#' @param node_labels Node names above the error bars: of the highest-scoring
#'   node in each group (`"top"`), of every node (`"all"`), or of none
#'   (`"none"`).  Default `"top"`.
#' @param colors One colour per group, in the order G1, G2, ... (ascending mean
#'   score).  Default `NULL`: matplotlib's tab10 (tab20 for more than 10 groups),
#'   the colours of [plot_adjacency_matrix()].
#' @return The table of [node_properties()], invisibly.
#' @examples
#' G <- igraph::graph_from_data_frame(data.frame(
#'   winner = c("a", "a", "b", "c"), loser = c("b", "c", "c", "d"),
#'   type = c("dominant", "dominant", "dominant", "neutral")))
#' fit <- ch_fit(G, num_chains = 1, num_samples = 50, num_warmup = 20,
#'               seed = 1, show_progress = FALSE)
#' plot_node_properties(fit)
#' plot_node_properties(fit, node_labels = "all")
#' @export
plot_node_properties <- function(fit, node_labels = c("top", "all", "none"), colors = NULL) {
  node_labels <- match.arg(node_labels)
  if (is.data.frame(fit)) {
    missing <- setdiff(c("node", "score_mean", "score_std", "group"), names(fit))
    if (length(missing)) {
      stop("The table lacks the node_properties() column(s) ", paste(missing, collapse = ", "),
           ".", call. = FALSE)
    }
    d <- fit
  } else {
    d <- node_properties(fit, sort = FALSE)
  }
  K <- max(d$group)
  if (!is.null(colors) && length(colors) < K) {
    stop(sprintf("colors has %d entries for %d groups.", length(colors), K), call. = FALSE)
  }
  col <- if (is.null(colors)) group_colours(K) else colors[seq_len(K)]
  gap <- 5
  x <- numeric(nrow(d))
  centres <- numeric(K)
  pos <- 0
  for (g in seq_len(K)) {
    i <- which(d$group == g)
    i <- i[order(d$score_mean[i])]
    x[i] <- pos + seq_along(i) - 1
    centres[g] <- pos + (length(i) - 1) / 2
    pos <- pos + length(i) - 1 + gap
  }
  lo <- d$score_mean - d$score_std
  hi <- d$score_mean + d$score_std
  graphics::plot(NA, xlim = c(-gap / 2, pos - gap / 2), ylim = range(lo, hi),
                 xaxt = "n", bty = "l", xlab = "Community (inferred)",
                 ylab = expression(s[i] ~ "(score)"))
  graphics::abline(h = 0, col = "grey75")
  for (g in seq_len(K)) {
    i <- which(d$group == g)
    n_g <- length(i)
    alpha <- max(0.25, 0.6 - 0.005 * n_g)
    graphics::segments(x[i], lo[i], x[i], hi[i],
                       col = grDevices::adjustcolor(col[g], alpha), lwd = 0.8)
    graphics::points(x[i], d$score_mean[i], pch = 16, cex = 0.6,
                     col = grDevices::adjustcolor(col[g], min(alpha + 0.3, 1)))
    graphics::segments(min(x[i]) - 0.4, mean(d$score_mean[i]), max(x[i]) + 0.4,
                       mean(d$score_mean[i]), col = col[g], lwd = 2)
    shown <- switch(node_labels, top = i[which.max(d$score_mean[i])], all = i,
                    none = integer())
    if (length(shown)) {
      graphics::text(x[shown], hi[shown], as.character(d$node[shown]), srt = 90,
                     adj = c(-0.1, 0.5), cex = 0.5, col = "#222222", xpd = NA)
    }
  }
  # mtext, not axis(), which drops labels that would overlap; a label too close
  # to the one before it (narrow communities) drops to a second line.
  labels <- paste0("G", seq_len(K))
  cex <- graphics::par("cex.axis") * graphics::par("cex")
  w <- graphics::strwidth(labels, cex = cex)
  line <- rep(0.6, K)
  for (g in seq_len(K)[-1]) {
    if (line[g - 1] == 0.6 && centres[g] - centres[g - 1] < 0.6 * (w[g] + w[g - 1])) {
      line[g] <- 1.6
    }
  }
  graphics::mtext(labels, side = 1, at = centres, line = line, cex = cex)
  invisible(d)
}

#' Plot the adjacency matrix ordered by inferred community
#'
#' The fitted network's adjacency matrix (row: the winner, or the first end of a
#' draw; column: the loser).  Nodes are sorted by ascending community mean
#' score, then by ascending score within each community.  Coloured strips on the
#' top and left edges of the matrix mark the communities, in the colours of
#' [plot_node_properties()], and lines their boundaries.  The grey scale runs
#' from white (no edge) to black (the heaviest edge).  Draws on the current
#' device.
#'
#' @inheritParams network_properties
#' @param log_scale_weights Shade the edges by log(weight) rather than by weight;
#'   empty cells stay white.  Default `FALSE`.
#' @return The ordered matrix, with rows and columns named by node, invisibly.
#' @examples
#' G <- igraph::graph_from_data_frame(data.frame(
#'   winner = c("a", "a", "b", "c"), loser = c("b", "c", "c", "d"),
#'   type = c("dominant", "dominant", "dominant", "neutral")))
#' fit <- ch_fit(G, num_chains = 1, num_samples = 50, num_warmup = 20,
#'               seed = 1, show_progress = FALSE)
#' plot_adjacency_matrix(fit)
#' @export
plot_adjacency_matrix <- function(fit, log_scale_weights = FALSE) {
  if (!is_flag(log_scale_weights)) {
    stop("log_scale_weights must be TRUE or FALSE.", call. = FALSE)
  }
  d <- node_properties(fit, sort = FALSE)
  e <- fit$interactions
  if (is.null(e)) {
    stop("This fit has no edges recorded (made by an older version); refit to plot.",
         call. = FALSE)
  }
  n <- nrow(d)
  ord <- order(d$group, d$score_mean)
  rank <- match(seq_len(n), ord)
  A <- matrix(0, n, n, dimnames = list(as.character(d$node[ord]), as.character(d$node[ord])))
  cell <- (rank[e$b] - 1) * n + rank[e$a]  # column-major index of (winner, loser)
  w <- rowsum(e$weight, cell)               # repeated pairs summed
  A[as.numeric(rownames(w))] <- w[, 1]
  z <- A
  zlim <- c(0, if (any(A > 0)) max(A) else 1)
  if (log_scale_weights && any(A > 0)) {
    z[z <= 0] <- NA  # empty cells: not drawn, white
    z <- log(z)
    zlim <- range(z, na.rm = TRUE)
    if (zlim[1] == zlim[2]) zlim[1] <- zlim[2] - log(10)  # equal weights: black
  }
  groups <- d$group[ord]
  K <- max(groups)
  col <- group_colours(K)
  ends <- cumsum(tabulate(groups, K))
  starts <- c(0, ends[-K])

  op <- graphics::par(mar = c(1, 3, 3, 1))
  on.exit(graphics::par(op))
  # image() puts z[x, y] at (x, y), y upwards; row 1 of A goes at the top
  graphics::image(seq_len(n), seq_len(n), t(z)[, n:1, drop = FALSE],
                  col = grDevices::gray.colors(64, start = 1, end = 0), zlim = zlim,
                  axes = FALSE, xlab = "", ylab = "", asp = 1, useRaster = TRUE)
  graphics::abline(v = ends[-K] + 0.5, h = n - ends[-K] + 0.5, col = "grey40", lwd = 0.6)
  graphics::segments(0.5, n + 0.5, n + 0.5, 0.5, lwd = 0.5)
  graphics::box(lwd = 0.6)
  sw <- 0.06 * n
  graphics::rect(starts + 0.5, n + 0.5, ends + 0.5, n + 0.5 + sw, col = col, border = NA,
                 xpd = NA)
  graphics::rect(0.5 - sw, n - ends + 0.5, 0.5, n - starts + 0.5, col = col, border = NA,
                 xpd = NA)
  invisible(A)
}

#' Trace plot of the description length over the samples
#'
#' One line per chain.  The description length of a sample is
#' `H_A_b + H_Adir_G_A_s_nu + H_s_G_b_depths` in nats (see [samples()]).  A
#' trace that is still drifting, or chains that sit at different levels, mean
#' the fit has not converged.  Draws on the current device.
#'
#' @inheritParams network_properties
#' @return A data frame with `chain_id`, `sample` (index within the chain) and
#'   `description_length`, invisibly.
#' @examples
#' G <- igraph::graph_from_data_frame(data.frame(
#'   winner = c("a", "a", "b", "c"), loser = c("b", "c", "c", "d"),
#'   type = c("dominant", "dominant", "dominant", "neutral")))
#' fit <- ch_fit(G, num_chains = 2, num_samples = 50, num_warmup = 20,
#'               seed = 1, show_progress = FALSE)
#' plot_MCMC_entropy(fit)
#' @export
plot_MCMC_entropy <- function(fit) {
  check_fit(fit)
  s <- samples(fit)
  dl <- s$H_A_b + s$H_Adir_G_A_s_nu + s$H_s_G_b_depths
  chains <- sort(unique(s$chain_id))
  idx <- stats::ave(seq_along(dl), s$chain_id, FUN = seq_along)
  col <- group_colours(length(chains))
  graphics::plot(NA, xlim = c(1, max(idx)), ylim = range(dl), bty = "l",
                 xlab = "Sample index within chain", ylab = "Description length (nats)",
                 main = "Convergence of MCMC")
  for (k in seq_along(chains)) {
    sel <- s$chain_id == chains[k]
    graphics::lines(idx[sel], dl[sel], col = col[k], lwd = 1)
  }
  if (length(chains) > 1) {
    graphics::legend("topright", legend = paste("chain", chains), col = col, lwd = 1,
                     bty = "n", cex = 0.8)
  }
  invisible(data.frame(chain_id = s$chain_id, sample = idx, description_length = dl))
}
