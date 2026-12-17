# Analysis 15: the distributional shape of the wellbeing gradient.
#
# The earlier analyses estimate the wellbeing-soundscape gradient at the mean.
# This analysis asks whether wellbeing shifts the whole soundscape-appraisal
# distribution uniformly, or whether it bears especially on the people who
# experience the soundscape worst, or best. Quantile regression of appraisal on
# WHO-5, with site fixed effects, reads the gradient across the appraisal
# distribution. Uncertainty is from 1000 bootstrap resamples.

suppressMessages({
  library(quantreg)
  library(dplyr)
  library(readr)
  library(ggplot2)
})

project_dir <- getwd()
analysis_dir <- file.path(project_dir, "work", "15")
input_path <- file.path(project_dir, "work", "01",
                        "outcome", "clean_data", "clean_core_who_complete.csv")
pca_path <- file.path(project_dir, "work", "08",
                      "outcome", "tables", "pca_scores.csv")
table_dir <- file.path(analysis_dir, "outcome", "tables")
dir.create(table_dir, recursive = TRUE, showWarnings = FALSE)

taus <- c(0.10, 0.25, 0.50, 0.75, 0.90)
B <- 1000
set.seed(20260519)

zscore <- function(x) {
  x <- as.numeric(x)
  (x - mean(x, na.rm = TRUE)) / sd(x, na.rm = TRUE)
}

raw <- read_csv(input_path, show_col_types = FALSE)
pca <- read_csv(pca_path, show_col_types = FALSE)[, c("row_id", "z_PC1_score")]
raw <- left_join(raw, pca, by = "row_id")
raw$z_who5 <- zscore(raw$who5_percent)

# Both outcomes are continuous: the PC1 component score and the ISO
# pleasantness coordinate. Single-item 1-5 ratings are not used here because
# quantile regression is degenerate on a five-category outcome.
outcomes <- list(
  list(col = "z_PC1_score", label = "Soundscape appraisal profile PC1"),
  list(col = "isop", label = "ISO pleasantness")
)

quantile_analysis <- function(outcome_col) {
  d <- raw
  d$z_outcome <- zscore(d[[outcome_col]])
  d <- d[stats::complete.cases(d[, c("z_outcome", "z_who5", "site_key")]), ]
  d$site_key <- factor(d$site_key)
  n <- nrow(d)

  fit <- rq(z_outcome ~ z_who5 + site_key, tau = taus, data = d, method = "fn")
  point <- coef(fit)["z_who5", ]
  ols <- coef(lm(z_outcome ~ z_who5 + site_key, data = d))["z_who5"]

  boot <- matrix(NA_real_, nrow = B, ncol = length(taus))
  for (b in seq_len(B)) {
    idx <- sample.int(n, n, replace = TRUE)
    fb <- suppressWarnings(
      rq(z_outcome ~ z_who5 + site_key, tau = taus, data = d[idx, ], method = "fn"))
    boot[b, ] <- coef(fb)["z_who5", ]
  }
  ci_low <- apply(boot, 2, quantile, 0.025, na.rm = TRUE)
  ci_high <- apply(boot, 2, quantile, 0.975, na.rm = TRUE)
  tail_diff <- boot[, length(taus)] - boot[, 1]
  tail_p <- 2 * min(mean(tail_diff <= 0), mean(tail_diff >= 0))

  list(
    table = data.frame(
      outcome = outcome_col, tau = taus, estimate = as.numeric(point),
      ci_low = ci_low, ci_high = ci_high, ols_slope = as.numeric(ols), n = n),
    tail = data.frame(
      outcome = outcome_col,
      slope_low_tau = point[1], slope_high_tau = point[length(taus)],
      tail_difference = mean(tail_diff), tail_diff_p = tail_p)
  )
}

results <- lapply(outcomes, function(o) {
  r <- quantile_analysis(o$col)
  r$table$label <- o$label
  r$tail$label <- o$label
  r
})
qtab <- do.call(rbind, lapply(results, `[[`, "table"))
ttab <- do.call(rbind, lapply(results, `[[`, "tail"))
write_csv(qtab, file.path(table_dir, "quantile_gradient.csv"))
write_csv(ttab, file.path(table_dir, "tail_difference_tests.csv"))
