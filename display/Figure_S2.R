source("display/style.R")

q <- read_csv("work/display/si7_quantile_gradient.csv", show_col_types = FALSE)

q_p <- q %>%
  mutate(label = case_when(
    outcome %in% c("z_PC1_score", "pc1_appraisal", "PC1_appraisal") ~ "Appraisal profile (PC1)",
    outcome == "isop" ~ "ISO pleasantness",
    TRUE ~ label
  ),
  label = factor(label, levels = c("Appraisal profile (PC1)",
                                   "ISO pleasantness"))) %>%
  filter(!is.na(label))

quantile_panel <- function(outcome_label, colour, show_y = FALSE) {
  ggplot(filter(q_p, label == outcome_label),
         aes(x = tau, y = estimate)) +
    geom_hline(yintercept = 0, linetype = "dashed", colour = "grey50",
               linewidth = 0.3) +
    geom_hline(aes(yintercept = ols_slope), linetype = "dotted",
               colour = "grey35", linewidth = 0.35) +
    geom_ribbon(aes(ymin = ci_low, ymax = ci_high), alpha = 0.18,
                fill = colour, colour = NA) +
    geom_line(linewidth = 0.6, colour = colour) +
    scale_x_continuous(breaks = seq(0.1, 0.9, 0.2)) +
    scale_y_continuous(limits = c(-0.01, 0.26),
                       breaks = seq(0, 0.25, 0.05),
                       expand = expansion(mult = c(0, 0.02))) +
    labs(x = "Outcome quantile (τ)",
         y = if (show_y) "WHO-5 slope\n(SD outcome per SD WHO-5)" else NULL,
         title = outcome_label) +
    theme_pub()
}

p_a <- quantile_panel("Appraisal profile (PC1)", okabe_ito[1], show_y = TRUE)
p_b <- quantile_panel("ISO pleasantness", okabe_ito[3])

p <- (p_a | p_b) +
  plot_annotation(tag_levels = "a")

save_fig(p, "output/Figure_S2.png",
         width_in  = mm2in(WIDTH_MM["double_column"]),
         height_in = 4.0)
