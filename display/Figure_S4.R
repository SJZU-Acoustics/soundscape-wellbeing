source("display/style.R")

core <- read_csv("work/display/fig1_core_contrasts.csv", show_col_types = FALSE)

group_order <- c("Sound source perception", "ISO coordinates",
                 "Affective quality", "Integrated evaluation",
                 "Visit behaviour")
core <- core %>%
  mutate(outcome_group = factor(outcome_group, levels = group_order),
         label = fct_reorder(sub("Desired visit frequency", "Desire to return", label), hedges_g_lw_minus_hw))

p <- ggplot(core, aes(x = hedges_g_lw_minus_hw, y = label,
                      colour = outcome_group)) +
  geom_vline(xintercept = 0, linetype = "dashed", colour = "grey50",
             linewidth = 0.4) +
  geom_errorbar(aes(xmin = hedges_g_ci_low, xmax = hedges_g_ci_high),
                orientation = "y", width = 0, linewidth = 0.4) +
  geom_point(size = 2) +
  facet_grid(outcome_group ~ ., scales = "free_y", space = "free_y",
             switch = "y") +
  scale_colour_manual(values = okabe_ito[1:5], guide = "none") +
  scale_x_continuous(limits = c(-0.45, 0.30),
                     breaks = seq(-0.4, 0.2, 0.2)) +
  labs(x = "Standardised LW − HW difference (Hedges’ g)", y = NULL) +
  theme_pub() +
  theme(strip.text.y.left = element_text(angle = 0, hjust = 0, size = 7),
        strip.placement   = "outside",
        axis.text.y       = element_text(size = 7))

save_fig(p, "output/Figure_S4.png",
         width_in  = mm2in(WIDTH_MM["double_column"]),
         height_in = 5.5)
