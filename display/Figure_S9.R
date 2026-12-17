source("display/style.R")

mod <- read_csv("work/display/si9_revisit_models.csv", show_col_types = FALSE)

mod_p <- mod %>%
  mutate(stage = recode(model,
                        base_site = "Base",
                        base_plus_source = "+ sound-source ratings",
                        base_plus_iso = "+ ISO coordinates",
                        base_plus_integrated = "+ integrated appraisals",
                        base_plus_all = "+ all appraisal blocks"),
         stage = factor(stage, levels = c(
            "Base", "+ sound-source ratings", "+ ISO coordinates",
            "+ integrated appraisals", "+ all appraisal blocks"
          )))

# Panel a — low-wellbeing coefficient on desire to return as appraisal mediators added
p_a <- ggplot(mod_p, aes(x = low_wellbeing_coef_sd, y = fct_rev(stage))) +
  geom_vline(xintercept = 0, colour = "grey80", linewidth = 0.3) +
  geom_errorbar(aes(xmin = low_wellbeing_ci_low,
                    xmax = low_wellbeing_ci_high),
                width = 0, linewidth = 0.45, orientation = "y",
                colour = "black") +
  geom_point(size = 2.1, colour = unname(group_colours["LW"])) +
  scale_x_continuous(limits = c(-0.33, 0.02), breaks = seq(-0.3, 0, 0.1)) +
  labs(x = "LW coefficient for desire to return (SD)", y = NULL) +
  theme_pub()

# Panel b — attenuation of low-wellbeing effect through appraisal mediators
mod_p <- mod_p %>%
  mutate(attenuation = ifelse(is.na(relative_attenuation_pct),
                              0, relative_attenuation_pct))

p_b <- ggplot(mod_p) +
  geom_col(aes(x = attenuation, y = fct_rev(stage)),
           width = 0.58, fill = okabe_ito[2]) +
  geom_text(aes(x = attenuation, y = fct_rev(stage),
                label = sprintf("%.1f%%", attenuation)),
            hjust = -0.15, size = 2.35) +
  scale_x_continuous(limits = c(0, 40), breaks = seq(0, 30, 10),
                     expand = c(0, 0)) +
  labs(x = "Reduction in group difference (%)",
       y = NULL) +
  theme_pub() +
  theme(axis.text.y = element_blank(),
        axis.ticks.y = element_blank(),
        plot.margin = margin(8, 12, 2, 12))

fig <- (p_a | p_b) +
  plot_layout(widths = c(1.15, 1)) +
  plot_annotation(tag_levels = "a")

save_fig(fig, "output/Figure_S9.png",
         width_in  = mm2in(WIDTH_MM["double_column"]),
         height_in = 4.0)
