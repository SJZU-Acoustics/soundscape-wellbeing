source("display/style.R")

corr <- read_csv("work/display/si12_acoustic_corr.csv", show_col_types = FALSE)

# Keep core appraisal outcomes only, both regions
core_outcomes <- c("overall_soundscape", "isop", "pleasant",
                   "soundscape_appropriateness", "perceived_loudness",
                   "chaotic", "annoying", "visit_frequency_desired")

predictor_order <- c("LAeq", "L10-L90 spread", "Loudness", "Sharpness",
                     "Roughness", "Fluctuation strength", "Tonality")
predictor_labels <- c("LAeq" = "italic(L)[plain('Aeq')]",
                      "L10-L90 spread" = "italic(L)[plain('A10')] - italic(L)[plain('A90')]",
                      "Loudness" = "'Loudness'",
                      "Sharpness" = "'Sharpness'",
                      "Roughness" = "'Roughness'",
                      "Fluctuation strength" = "'Fluctuation'",
                      "Tonality" = "'Tonality'")

corr_p <- corr %>%
  filter(outcome %in% core_outcomes,
         predictor_label %in% predictor_order,
         region_world %in% c("China", "Europe")) %>%
  mutate(outcome_label = recode(outcome_label,
                                `Soundscape appropriateness` = "Appropriateness",
                                `Desired visit frequency` = "Desire to return"),
         outcome_label = factor(outcome_label,
                                levels = c("Overall soundscape",
                                           "ISO pleasantness",
                                           "Pleasant",
                                           "Appropriateness",
                                           "Perceived loudness",
                                           "Chaotic",
                                           "Annoying",
                                           "Desire to return")),
         predictor_label = factor(predictor_label, levels = predictor_order,
                                  labels = predictor_labels[predictor_order]),
         region_world    = factor(region_world, levels = c("China", "Europe")),
         star = ifelse(!is.na(pearson_q) & pearson_q < 0.05, "*", ""))

corr_panel <- function(region_label, show_y = FALSE) {
  ggplot(filter(corr_p, region_world == region_label),
         aes(x = predictor_label, y = outcome_label, fill = pearson_r)) +
    geom_tile(colour = "white", linewidth = 0.4) +
    geom_text(aes(label = star), size = 3, vjust = 0.7) +
    scale_fill_gradient2(low = okabe_ito[4], mid = "white",
                         high = okabe_ito[1], midpoint = 0,
                         limits = c(-0.6, 0.6),
                         breaks = seq(-0.5, 0.5, 0.25),
                         name = "Pearson r") +
    scale_x_discrete(labels = function(x) parse(text = x)) +
    labs(x = NULL, y = NULL, title = region_label) +
    theme_pub() +
    theme(axis.text.x = element_text(angle = 35, hjust = 1, size = 6.5),
          axis.text.y = if (show_y) element_text(size = 7) else element_blank(),
          axis.ticks.y = if (show_y) element_line() else element_blank(),
          legend.position = "right",
          legend.title    = element_text(size = 7))
}

p <- (corr_panel("China", show_y = TRUE) | corr_panel("Europe")) +
  plot_layout(guides = "collect") +
  plot_annotation(tag_levels = "a") &
  theme(legend.position = "right")

save_fig(p, "output/Figure_S6.png",
         width_in  = mm2in(WIDTH_MM["double_column"]),
         height_in = 4.0)
