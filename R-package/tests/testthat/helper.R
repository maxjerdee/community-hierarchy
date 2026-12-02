games_df <- function() {
  data.frame(winner = c("a", "a", "b", "c", "d", "a", "b", "e"),
             loser = c("b", "c", "c", "d", "e", "e", "d", "f"),
             type = c(rep("dominant", 3), "neutral", rep("dominant", 4)),
             weight = c(1, 1, 1, 2, 1, 1, 1, 1))
}
games <- function() igraph::graph_from_data_frame(games_df())
quick <- function(G, config = ch_config(), ...) {
  ch_fit(G, config, num_chains = 1, num_samples = 30, num_warmup = 5, seed = 1,
         show_progress = FALSE, ...)
}
