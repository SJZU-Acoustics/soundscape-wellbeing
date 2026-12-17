source("display/style.R")

eu <- read_csv("work/display/si8_europe_session.csv", show_col_types = FALSE)

eu_p <- eu %>%
  filter(outcome %in% c("pc1_appraisal", "overall_soundscape", "isop",
                        "soundscape_appropriateness",
                        "visit_frequency_desired")) %>%
  mutate(label_short = recode(outcome,
                              pc1_appraisal = "PC1 appraisal",
                              overall_soundscape = "Overall soundscape",
                              isop = "ISO pleasantness",
                              soundscape_appropriateness = "Appropriateness",
                              visit_frequency_desired = "Desire to return"),
         label_short = factor(label_short, levels = c(
            "Appropriateness", "Desire to return", "PC1 appraisal",
            "ISO pleasantness", "Overall soundscape"
          )),
         model_label = recode(model,
                               `Europe site fixed effects` = "Site FE",
                               `Europe site fixed effects + start hour` = "Site FE + hour",
                               `Europe session fixed effects` = "Session FE",
                               `Europe session fixed effects + start hour` = "Session FE + hour"),
         model_label = factor(model_label, levels = c(
            "Site FE", "Site FE + hour", "Session FE", "Session FE + hour"
          )))

p <- ggplot(eu_p, aes(x = estimate, y = label_short,
                      colour = model_label, shape = model_label)) +
  geom_vline(xintercept = 0, linetype = "dashed", colour = "grey50",
             linewidth = 0.4) +
  geom_errorbar(aes(xmin = ci_low, xmax = ci_high), width = 0,
                linewidth = 0.4, orientation = "y",
                position = position_dodge(width = 0.6)) +
  geom_point(size = 2, position = position_dodge(width = 0.6)) +
  scale_colour_manual(values = c(
    `Site FE`           = okabe_ito[1],
    `Site FE + hour`    = okabe_ito[2],
    `Session FE`        = okabe_ito[4],
    `Session FE + hour` = okabe_ito[6]
  )) +
  scale_shape_manual(values = c(
    `Site FE`           = 16,
    `Site FE + hour`    = 17,
    `Session FE`        = 15,
    `Session FE + hour` = 18
  )) +
  labs(x = "WHO-5 slope (Europe sample, SD)",
       y = NULL) +
  theme_pub() +
  theme(legend.position = "bottom",
        legend.text = element_text(size = 7),
        axis.text.y = element_text(size = 7)) +
  guides(colour = guide_legend(nrow = 1),
         shape  = guide_legend(nrow = 1))

save_fig(p, "output/Figure_S8.png",
         width_in  = mm2in(WIDTH_MM["double_column"]),
         height_in = 3.6)
