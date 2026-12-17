## Analysis 17 — ordinal mixed-model sensitivity for core single-item outcomes.
##
## Fits cumulative-link mixed models (`ordinal::clmm`) with a random site
## intercept on the six core 1–5 Likert outcomes that the manuscript treats as
## continuous, under two exposures (binary LW vs HW, continuous WHO-5).
## Compares the ordinal log-odds estimate, sign and FDR-adjusted p with the
## linear random-intercept estimates already reported in Supplementary Table S3.

suppressPackageStartupMessages({
  library(ordinal)
  library(readr)
  library(dplyr)
  library(tidyr)
  library(purrr)
})

project_dir <- getwd()
analysis_dir <- file.path(project_dir, "work", "17")
input_path   <- file.path(
  project_dir, "work", "01",
  "outcome", "clean_data", "clean_core_who_complete.csv"
)
linear_path  <- file.path(
  project_dir, "work", "09",
  "outcome", "tables", "mixed_effects_models.csv"
)
out_dir      <- file.path(analysis_dir, "outcome", "tables")

outcomes <- tribble(
  ~outcome_col,                 ~outcome_label,
  "overall_soundscape",         "Overall sound-environment",
  "soundscape_appropriateness", "Soundscape appropriateness",
  "perceived_loudness",         "Perceived loudness",
  "pleasant",                   "Pleasant (affective quality)",
  "chaotic",                    "Chaotic (affective quality)",
  "visit_frequency_desired",    "Desired revisit frequency"
)

cat("Reading clean data from:\n  ", input_path, "\n", sep = "")
df <- read_csv(input_path, show_col_types = FALSE)

# Filter to LW/HW classified rows and ensure site_key present.
df <- df %>% filter(!is.na(who5_group), !is.na(site_key))
df <- df %>% mutate(
  who5_group  = factor(who5_group, levels = c("HW", "LW")),
  z_who5      = as.numeric(scale(who5_percent)),
  site_key    = factor(site_key)
)
cat(sprintf("N after LW/HW filter: %d (LW=%d, HW=%d, sites=%d)\n",
            nrow(df), sum(df$who5_group == "LW"), sum(df$who5_group == "HW"),
            length(unique(df$site_key))))

fit_one <- function(outcome_col, outcome_label, exposure) {
  rows <- df %>% filter(!is.na(.data[[outcome_col]]))
  rows[[outcome_col]] <- factor(rows[[outcome_col]],
                                levels = sort(unique(rows[[outcome_col]])),
                                ordered = TRUE)
  if (exposure == "binary_lw_hw") {
    f <- as.formula(sprintf("%s ~ who5_group + (1 | site_key)", outcome_col))
    coef_name <- "who5_groupLW"
  } else {
    f <- as.formula(sprintf("%s ~ z_who5 + (1 | site_key)", outcome_col))
    coef_name <- "z_who5"
  }
  fit <- tryCatch(
    clmm(f, data = rows, link = "logit"),
    error = function(e) e
  )
  if (inherits(fit, "error")) {
    return(tibble(
      outcome  = outcome_label,
      exposure = exposure,
      n        = nrow(rows),
      sites    = length(unique(rows$site_key)),
      converged = FALSE,
      log_odds = NA_real_, se = NA_real_, ci_lo = NA_real_, ci_hi = NA_real_,
      p_value  = NA_real_, note = as.character(fit$message)
    ))
  }
  cf <- summary(fit)$coefficients
  if (!coef_name %in% rownames(cf)) {
    return(tibble(
      outcome  = outcome_label, exposure = exposure, n = nrow(rows),
      sites = length(unique(rows$site_key)), converged = FALSE,
      log_odds = NA_real_, se = NA_real_, ci_lo = NA_real_, ci_hi = NA_real_,
      p_value  = NA_real_, note = paste("missing coef", coef_name)
    ))
  }
  est <- cf[coef_name, "Estimate"]
  se  <- cf[coef_name, "Std. Error"]
  pval <- cf[coef_name, "Pr(>|z|)"]
  opt_code <- fit$optRes$convergence
  max_grad <- tryCatch(as.numeric(fit$info$max.grad), error = function(e) NA_real_)
  conv <- isTRUE(opt_code == 0) && (is.na(max_grad) || max_grad < 1e-2)
  tibble(
    outcome  = outcome_label,
    exposure = exposure,
    n        = nrow(rows),
    sites    = length(unique(rows$site_key)),
    converged = conv,
    log_odds = est,
    se       = se,
    ci_lo    = est - 1.96 * se,
    ci_hi    = est + 1.96 * se,
    p_value  = pval,
    note     = if (conv) "" else
                  sprintf("opt_code=%s, max_grad=%s",
                          as.character(opt_code), as.character(max_grad))
  )
}

cat("Fitting ordinal mixed models...\n")
results <- bind_rows(
  pmap_dfr(outcomes %>% select(outcome_col, outcome_label),
           ~ fit_one(..1, ..2, "binary_lw_hw")),
  pmap_dfr(outcomes %>% select(outcome_col, outcome_label),
           ~ fit_one(..1, ..2, "continuous_who5"))
)

# FDR within exposure family across the 6 outcomes.
results <- results %>%
  group_by(exposure) %>%
  mutate(q_value = p.adjust(p_value, method = "BH")) %>%
  ungroup() %>%
  arrange(exposure, outcome)

# Compare with linear random-intercept-only fits from Table S3.
linear <- read_csv(linear_path, show_col_types = FALSE)
linear_ris <- linear %>%
  filter(random_spec == "random_intercept_site",
         outcome %in% outcomes$outcome_col) %>%
  transmute(outcome_col = outcome, exposure,
            linear_estimate_sd = estimate,
            linear_q = q)

comparison <- results %>%
  left_join(outcomes %>% select(outcome_col, outcome_label),
            by = c("outcome" = "outcome_label")) %>%
  left_join(linear_ris, by = c("outcome_col", "exposure")) %>%
  mutate(
    same_sign = sign(log_odds) == sign(linear_estimate_sd),
    both_q_lt_05 = (q_value < 0.05) & (linear_q < 0.05)
  )

stopifnot(nrow(comparison) == nrow(results),
          all(is.finite(comparison$linear_estimate_sd)),
          all(is.finite(comparison$linear_q)))
dir.create(out_dir, recursive = TRUE, showWarnings = FALSE)
write_csv(results,
          file.path(out_dir, "ordinal_mixed_estimates.csv"))
write_csv(comparison,
          file.path(out_dir, "ordinal_vs_linear_comparison.csv"))
