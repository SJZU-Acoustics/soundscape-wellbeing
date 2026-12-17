source("display/style.R")

# Residuals of the random-intercept site models (binary LW vs HW exposure,
# Supplementary Table S3 specification) for the eight core outcomes.
r <- read_csv("work/display/si11_model_residuals.csv", show_col_types = FALSE)

panel_labels <- c(
  pc1_appraisal              = "Appraisal profile (PC1)",
  overall_soundscape         = "Overall soundscape",
  isop                       = "ISO pleasantness",
  pleasant                   = "Pleasant",
  soundscape_appropriateness = "Soundscape appropriateness",
  visit_frequency_desired    = "Desire to return",
  perceived_loudness         = "Perceived loudness",
  chaotic                    = "Chaotic"
)

r <- r %>%
  mutate(panel = factor(panel_labels[outcome], levels = panel_labels))

# Thin the plotted points: keep every quantile point in the tails and a
# systematic subsample in the body so the PNG stays light.
r_plot <- r %>%
  group_by(panel) %>%
  arrange(theoretical, .by_group = TRUE) %>%
  mutate(idx = row_number(), n = n(),
         keep = idx <= 150 | idx > n - 150 | idx %% 6 == 0) %>%
  ungroup() %>%
  filter(keep)

qq <- ggplot(r_plot, aes(x = theoretical, y = std_resid)) +
  geom_abline(slope = 1, intercept = 0, colour = "grey45", linewidth = 0.35,
              linetype = "dashed") +
  geom_point(size = 0.35, alpha = 0.45, colour = okabe_ito[1]) +
  facet_wrap(~ panel, ncol = 4) +
  scale_x_continuous(limits = c(-4, 4), breaks = seq(-4, 4, 2)) +
  scale_y_continuous(breaks = seq(-6, 6, 2)) +
  labs(x = "Theoretical normal quantile",
       y = "Standardised residual") +
  theme_pub() +
  theme(panel.spacing = unit(0.35, "cm"))

save_fig(qq, "output/Figure_S11.png",
         mm2in(WIDTH_MM["double_column"]), 3.6)
