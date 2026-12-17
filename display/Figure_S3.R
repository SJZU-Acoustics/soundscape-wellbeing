source("display/style.R")

# --------------------------------------------------------------------------
# Panel a — green − built standardised difference for 6 appraisal outcomes
# --------------------------------------------------------------------------
main <- read_csv("work/display/fig4_space_main.csv", show_col_types = FALSE)

main_p <- main %>%
  filter(outcome %in% c("pc1_appraisal", "overall_soundscape", "isop",
                        "pleasant", "soundscape_appropriateness",
                        "visit_frequency_desired")) %>%
  mutate(label_short = recode(outcome,
                              pc1_appraisal = "PC1 appraisal",
                              overall_soundscape = "Overall soundscape",
                              isop = "ISO pleasantness",
                              pleasant = "Pleasant",
                              soundscape_appropriateness = "Appropriateness",
                              visit_frequency_desired = "Desire to return"),
         green_minus_built = -space_type_effect,
         ci_low_gb  = -space_ci_high,
         ci_high_gb = -space_ci_low)

label_order_a <- c("PC1 appraisal", "Overall soundscape",
                   "ISO pleasantness", "Pleasant",
                   "Appropriateness", "Desire to return")
main_p$label_short <- factor(main_p$label_short, levels = rev(label_order_a))

p_a <- ggplot(main_p, aes(x = green_minus_built, y = label_short)) +
  geom_vline(xintercept = 0, linetype = "dashed", colour = "grey50",
             linewidth = 0.4) +
  geom_errorbar(aes(xmin = ci_low_gb, xmax = ci_high_gb), orientation = "y",
                width = 0, linewidth = 0.4) +
  geom_point(size = 2, colour = unname(space_colours["green"])) +
  scale_x_continuous(limits = c(-0.15, 0.72), breaks = seq(-0.1, 0.7, 0.2)) +
  labs(x = "Standardised green − built difference\n(positive values favour green space)",
       y = NULL) +
  theme_pub()

# --------------------------------------------------------------------------
# Panel b — sound-source profile by space type (mechanism)
# --------------------------------------------------------------------------
src     <- read_csv("work/display/fig4_sound_sources.csv",    show_col_types = FALSE)
src_ci  <- read_csv("work/display/fig4_sound_sources_ci.csv", show_col_types = FALSE)

src_long <- src_ci %>%
  filter(descriptor %in% c("natural_sounds", "human_sounds",
                           "traffic_noise", "other_noise")) %>%
  mutate(space_type = factor(space_type, levels = c("built", "green"),
                             labels = c("Built", "Green")),
         label_short = recode(label,
                              `Natural sounds` = "Natural",
                              `Human sounds`   = "Human",
                              `Traffic noise`  = "Traffic",
                              `Other noise`    = "Other"),
         label_short = factor(label_short, levels = c("Natural", "Human",
                                                      "Traffic", "Other")))

sig_labels <- src %>%
  filter(descriptor %in% c("natural_sounds", "human_sounds",
                           "traffic_noise", "other_noise"),
         site_level_q < 0.05) %>%
  mutate(label_short = recode(label,
                              `Natural sounds` = "Natural",
                              `Human sounds`   = "Human",
                              `Traffic noise`  = "Traffic",
                              `Other noise`    = "Other"),
         label_short = factor(label_short, levels = c("Natural", "Human",
                                                      "Traffic", "Other")),
         y_top = pmax(green_site_mean, built_site_mean) + 0.45)

p_b <- ggplot(src_long, aes(x = label_short, y = site_mean,
                            fill = space_type)) +
  geom_col(position = position_dodge(width = 0.7), width = 0.65) +
  geom_errorbar(aes(ymin = ci_lo, ymax = ci_hi),
                position = position_dodge(width = 0.7),
                width = 0.2, linewidth = 0.35) +
  geom_text(data = sig_labels, aes(x = label_short, y = y_top, label = "*"),
            inherit.aes = FALSE, size = 4, vjust = 0.4) +
  scale_fill_manual(values = c(`Built`        = unname(space_colours["built"]),
                               `Green` = unname(space_colours["green"]))) +
  scale_y_continuous(limits = c(0, 4.2), breaks = seq(0, 4, 1)) +
  labs(x = "Sound source",
       y = "Sound prominence\n(site mean ± 95% CI, 1–5)") +
  theme_pub() +
  theme(plot.margin = margin(8, 4, 2, 10))

# --------------------------------------------------------------------------
# Panel c — PC1 parallel LW/HW lines across built → green
# --------------------------------------------------------------------------
means <- read_csv("work/display/fig4_space_means.csv", show_col_types = FALSE)
inter <- read_csv("work/display/fig4_space_interaction.csv", show_col_types = FALSE)

make_parallel_panel <- function(outcome_key, y_label) {
  cells <- means %>%
    filter(outcome == outcome_key) %>%
    mutate(space_type = factor(space_type, levels = c("built", "green"),
                               labels = c("Built", "Green")),
           who5_group = factor(who5_group, levels = c("HW", "LW")))
  ann <- inter %>%
    filter(outcome == outcome_key) %>%
    mutate(annot = sprintf("Interaction: %.2f SD (p = %.2f)",
                           interaction, interaction_p))
  ggplot(cells, aes(x = space_type, y = mean_z,
                    colour = who5_group, group = who5_group)) +
    geom_line(linewidth = 0.7) +
    geom_point(size = 2.4) +
    geom_errorbar(aes(ymin = ci_low_z, ymax = ci_high_z),
                  width = 0.08, linewidth = 0.4) +
    geom_text(data = ann, aes(x = 1.5, y = Inf, label = annot),
              inherit.aes = FALSE, vjust = 1.5, size = 2.4) +
    scale_colour_manual(values = group_colours, breaks = c("LW", "HW"),
                        labels = c("Lower wellbeing", "Higher wellbeing")) +
    scale_y_continuous(expand = expansion(mult = c(0.07, 0.22))) +
    labs(x = NULL, y = y_label) +
    theme_pub()
}

p_c <- make_parallel_panel("pc1_appraisal",
                           "PC1 profile\n(z-score, cell mean)")

# --------------------------------------------------------------------------
# Panel d — overall sound-environment evaluation parallel lines
# --------------------------------------------------------------------------
p_d <- make_parallel_panel("overall_soundscape",
                           "Overall soundscape\n(z-score, cell mean)")

# --------------------------------------------------------------------------
# Compose as 2 x 2
# --------------------------------------------------------------------------
fig4 <- ((free(p_a, side = "l") | p_b) / (p_c | p_d)) +
  plot_layout(guides = "collect") +
  plot_annotation(tag_levels = "a") &
  theme(legend.position = "bottom")

save_fig(fig4, "output/Figure_S3.png",
         width_in  = mm2in(WIDTH_MM["double_column"]),
         height_in = 6.0)
