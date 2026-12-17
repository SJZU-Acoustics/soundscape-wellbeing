source("display/style.R")

sites <- read_csv("work/display/fig2_site_contrasts.csv", show_col_types = FALSE)
loo   <- read_csv("work/display/si2_leave_one_summary.csv", show_col_types = FALSE)

core_outcomes <- c("pc1_appraisal", "overall_soundscape", "isop", "pleasant",
                   "soundscape_appropriateness", "visit_frequency_desired",
                   "perceived_loudness", "chaotic")
core_outcomes_in_sites <- intersect(core_outcomes, unique(sites$outcome))

sites_pick <- sites %>%
  filter(outcome %in% core_outcomes_in_sites,
         eligible_min_10_each == TRUE) %>%
  mutate(label_short = recode(outcome,
                              pc1_appraisal = "PC1 appraisal profile",
                              overall_soundscape = "Overall",
                              isop = "ISO pleasantness",
                              pleasant = "Pleasant",
                              soundscape_appropriateness = "Appropriateness",
                              visit_frequency_desired = "Desire to return",
                              perceived_loudness = "Loudness",
                              chaotic = "Chaotic"),
         label_short = factor(label_short,
                              levels = c("Overall", "ISO pleasantness",
                                         "Pleasant", "Appropriateness",
                                         "Desire to return", "Loudness",
                                         "Chaotic")),
         sign_class  = ifelse(diff_lw_minus_hw < 0,
                              "Lower in LW", "Higher in LW"))

sign_colours <- c(`Lower in LW` = "#4D4D4D", `Higher in LW` = "#BDBDBD")

site_panel <- function(outcome_label, show_y = FALSE) {
  ggplot(filter(sites_pick, label_short == outcome_label),
         aes(x = reorder(site_label, diff_lw_minus_hw),
             y = diff_lw_minus_hw, fill = sign_class)) +
    geom_hline(yintercept = 0, colour = "grey50", linewidth = 0.3) +
    geom_col(width = 0.7) +
    scale_fill_manual(values = sign_colours) +
    labs(x = NULL,
         y = if (show_y) "Per-site difference\n(LW − HW)" else NULL,
         title = outcome_label) +
    theme_pub(base_size = 7, axis_title_size = 8) +
    theme(axis.text.x = element_blank(),
          axis.ticks.x = element_blank(),
          legend.position = "bottom") +
    guides(fill = guide_legend(nrow = 1))
}

site_outcomes <- levels(droplevels(sites_pick$label_short))
site_plots <- lapply(seq_along(site_outcomes), function(i) {
  site_panel(site_outcomes[i], show_y = i %in% c(1, 5))
})

loo_p <- loo %>%
  filter(outcome %in% c("pc1_appraisal", "overall_soundscape", "isop",
                        "pleasant", "soundscape_appropriateness",
                        "visit_frequency_desired")) %>%
  mutate(label_short = recode(outcome,
                              pc1_appraisal = "PC1 appraisal",
                              overall_soundscape = "Overall",
                              isop = "ISO pleasantness",
                              pleasant = "Pleasant",
                              soundscape_appropriateness = "Appropriateness",
                              visit_frequency_desired = "Desire to return"),
         label_short = factor(label_short,
                              levels = rev(c("PC1 appraisal",
                                             "Overall",
                                             "ISO pleasantness", "Pleasant",
                                             "Appropriateness",
                                             "Desire to return"))))

p_b <- ggplot(loo_p, aes(y = label_short)) +
  geom_vline(xintercept = 0, linetype = "dashed", colour = "grey50",
             linewidth = 0.4) +
  geom_errorbar(aes(xmin = min_estimate, xmax = max_estimate),
                orientation = "y", width = 0.2,
                linewidth = 0.6, colour = "grey60") +
  geom_point(aes(x = full_estimate), size = 2.4,
             colour = unname(group_colours["LW"])) +
  labs(x = "Site-adjusted LW − HW difference (SD)\n(full estimate and leave-one-site-out range)",
       y = NULL) +
  theme_pub()

top <- wrap_plots(c(site_plots, list(guide_area())),
                  ncol = 4, guides = "collect") &
  theme(legend.position = "bottom",
        legend.direction = "horizontal")

fig <- top / free(p_b, side = "l") +
  plot_layout(heights = c(1.7, 0.75)) +
  plot_annotation(tag_levels = "a") &
  theme(legend.position = "bottom",
        legend.direction = "horizontal")

save_fig(fig, "output/Figure_S1.png",
         width_in  = mm2in(WIDTH_MM["double_column"]),
         height_in = 6.5)
