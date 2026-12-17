source("display/style.R")

eff <- read_csv("work/display/si10_engagement_effects.csv", show_col_types = FALSE)
ap  <- read_csv("work/display/si10_appraisal_pathway.csv", show_col_types = FALSE)

# Panels a-c — engagement gap by region for the engagement outcomes
eff_p <- eff %>%
  mutate(label_short = ifelse(grepl("[Dd]esired", label),
                              "Desire to return",
                              label),
         exposure_label = recode(exposure,
                                 binary     = "LW-HW gap",
                                 continuous = "Continuous WHO-5"),
         exposure_label = factor(exposure_label,
                                 levels = c("Continuous WHO-5", "LW-HW gap")),
         region = factor(region, levels = c("All", "China", "Europe")))

engagement_panel <- function(outcome_label, show_y = FALSE) {
  ggplot(filter(eff_p, label_short == outcome_label),
         aes(x = estimate, y = region,
             colour = exposure_label, shape = exposure_label)) +
    geom_vline(xintercept = 0, linetype = "dashed", colour = "grey50",
               linewidth = 0.4) +
    geom_errorbar(aes(xmin = ci_low, xmax = ci_high), width = 0,
                  linewidth = 0.4, orientation = "y",
                  position = position_dodge(width = 0.5)) +
    geom_point(size = 2.2, position = position_dodge(width = 0.5)) +
    scale_colour_manual(values = c(`Continuous WHO-5` = okabe_ito[1],
                                   `LW-HW gap`        = okabe_ito[4])) +
    scale_shape_manual(values = c(`Continuous WHO-5` = 17,
                                  `LW-HW gap`        = 16)) +
    labs(x = "Estimate (SD)",
         y = if (show_y) NULL else NULL,
         title = if (outcome_label == "Unmet desire to engage") "Desired − current" else outcome_label) +
    theme_pub() +
    theme(legend.position = "bottom",
          axis.text.y = if (show_y) element_text() else element_blank(),
          axis.ticks.y = if (show_y) element_line() else element_blank(),
          axis.line.y = if (show_y) element_line(colour = "black", linewidth = 0.4) else element_blank(),
          plot.margin = if (show_y) margin(8, 4, 2, 4) else margin(8, 4, 2, 12)) +
    guides(colour = guide_legend(nrow = 1),
           shape = guide_legend(nrow = 1))
}

p_a <- engagement_panel("Current visit frequency", show_y = TRUE)
p_b <- engagement_panel("Desire to return")
p_c <- engagement_panel("Unmet desire to engage")

# Panel d — change after adjusting for the composite profile
ap_p <- ap %>%
  mutate(label_short = ifelse(grepl("[Dd]esired", label),
                              "Desire to return",
                              label),
         exposure_label = recode(exposure,
                                 binary     = "LW-HW gap",
                                 continuous = "Continuous WHO-5"),
         exposure_label = factor(exposure_label,
                                 levels = c("LW-HW gap", "Continuous WHO-5")))

p_d <- ggplot(ap_p, aes(x = share_via_appraisal_pct, y = label_short,
                        fill = exposure_label)) +
  geom_col(position = position_dodge(width = 0.6), width = 0.5) +
  geom_text(aes(label = sprintf("%.1f%%", share_via_appraisal_pct)),
            hjust = -0.15, size = 2.4,
            position = position_dodge(width = 0.6)) +
  scale_fill_manual(values = c(`Continuous WHO-5` = okabe_ito[1],
                               `LW-HW gap`        = okabe_ito[4])) +
  scale_x_continuous(limits = c(0, 38), breaks = seq(0, 30, 10),
                     expand = c(0, 0)) +
  labs(x = "Reduction after adjustment for PC1 (%)", y = NULL) +
  theme_pub() +
  theme(legend.position = "none",
        plot.margin = margin(8, 12, 2, 4)) +
  guides(fill = "none")

fig <- ((p_a | p_b | p_c) / p_d) +
  plot_layout(heights = c(1.25, 1), guides = "collect") +
  plot_annotation(tag_levels = "a") &
  theme(legend.position = "bottom",
        legend.direction = "horizontal",
        legend.box = "horizontal")

save_fig(fig, "output/Figure_S10.png",
         width_in  = mm2in(WIDTH_MM["double_column"]),
         height_in = 5.0)
