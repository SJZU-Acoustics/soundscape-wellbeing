source("display/style.R")

# --------------------------------------------------------------------------
# Panel a — site-adjusted LW − HW contrast within China and within Europe for
# the seven core outcomes of Supplementary Table S4, with 95% CIs. Perceived
# loudness and the chaotic quality are sign-aligned so that negative values
# mean a poorer experienced soundscape among lower-wellbeing respondents.
# --------------------------------------------------------------------------
reg <- read_csv("work/display/fig2_region_effects.csv", show_col_types = FALSE)

core7 <- c("overall_soundscape", "isop", "pleasant", "soundscape_appropriateness",
           "perceived_loudness", "chaotic", "visit_frequency_desired")
flip  <- c("perceived_loudness", "chaotic")

reg_pick <- reg %>%
  filter(model == "site_adjusted_interaction",
         term %in% c("LW-HW in China", "LW-HW in Europe"),
         outcome %in% core7) %>%
  mutate(region_world = ifelse(grepl("China", term), "China", "Europe"),
         sgn = ifelse(outcome %in% flip, -1, 1),
         est = sgn * estimate,
         lo  = pmin(sgn * ci_low, sgn * ci_high),
         hi  = pmax(sgn * ci_low, sgn * ci_high),
         label_short = recode(outcome,
                              overall_soundscape = "Overall soundscape",
                              isop = "ISO pleasantness",
                              pleasant = "Pleasant",
                              soundscape_appropriateness = "Soundscape appropriateness",
                              perceived_loudness = "Perceived loudness (sign-aligned)",
                              chaotic = "Chaotic (sign-aligned)",
                              visit_frequency_desired = "Desire to return"))

label_order_a <- c("Overall soundscape", "ISO pleasantness", "Pleasant",
                   "Soundscape appropriateness", "Perceived loudness (sign-aligned)",
                   "Chaotic (sign-aligned)", "Desire to return")
reg_pick$label_short <- factor(reg_pick$label_short, levels = rev(label_order_a))
reg_pick$region_world <- factor(reg_pick$region_world, levels = c("China", "Europe"))

p_a <- ggplot(reg_pick, aes(x = est, y = label_short, colour = region_world)) +
  geom_vline(xintercept = 0, linetype = "dashed", colour = "grey50",
             linewidth = 0.4) +
  geom_errorbar(aes(xmin = lo, xmax = hi), orientation = "y", width = 0,
                linewidth = 0.4, position = position_dodge(width = 0.5)) +
  geom_point(position = position_dodge(width = 0.5), size = 1.8) +
  scale_colour_manual(values = region_colours) +
  scale_x_continuous(breaks = seq(-0.5, 0.1, 0.1)) +
  scale_y_discrete(labels = function(x) gsub(" \\(sign-aligned\\)", "\n(sign-aligned)", x)) +
  labs(x = "Site-adjusted LW − HW difference (SD)", y = NULL) +
  theme_pub() +
  guides(colour = guide_legend(nrow = 1))

# --------------------------------------------------------------------------
# Panel b — within-site per-site bars for overall soundscape and ISO pleasantness
# --------------------------------------------------------------------------
sites <- read_csv("work/display/fig2_site_contrasts.csv", show_col_types = FALSE)

sites_pick <- sites %>%
  filter(outcome %in% c("overall_soundscape", "isop"),
         eligible_min_10_each == TRUE) %>%
  mutate(label_short = recode(outcome,
                              overall_soundscape = "Overall soundscape",
                              isop               = "ISO pleasantness"),
         sign_class = ifelse(diff_lw_minus_hw < 0, "Lower in LW", "Higher in LW"))

site_panel <- function(outcome_label, y_label) {
  ggplot(filter(sites_pick, label_short == outcome_label),
         aes(x = reorder(site_label, diff_lw_minus_hw),
             y = diff_lw_minus_hw, fill = sign_class)) +
    geom_hline(yintercept = 0, colour = "grey50", linewidth = 0.3) +
    geom_col(width = 0.7) +
    scale_fill_manual(values = c(`Lower in LW`  = unname(group_colours["LW"]),
                                 `Higher in LW` = unname(group_colours["HW"])),
                      guide = "none") +
    labs(x = NULL, y = y_label) +
    theme_pub() +
    theme(axis.text.x = element_blank(),
          axis.ticks.x = element_blank(),
          legend.position = "none")
}

p_c <- site_panel("ISO pleasantness",
                  "ISO pleasantness\n(LW − HW, original units)")
p_d <- site_panel("Overall soundscape",
                  "Overall soundscape\n(LW − HW, original units)")

# --------------------------------------------------------------------------
# Panel c — continuous WHO-5 quintile gradient for PC1 and overall
# --------------------------------------------------------------------------
quint <- read_csv("work/display/fig2_who5_quintiles.csv", show_col_types = FALSE)


quint_pick <- quint %>%
  filter(outcome %in% c("overall_soundscape", "isop")) %>%
  mutate(label_short = recode(outcome,
                              overall_soundscape = "Overall",
                              isop               = "ISO pleasantness"),
         quintile_idx = as.integer(factor(who5_quintile,
                                          levels = unique(who5_quintile))))

quint_z <- quint_pick %>%
  left_join(read_csv("work/display/fig2_scales.csv", show_col_types = FALSE),
            by = "outcome", suffix = c("", "_pooled")) %>%
  mutate(mean_z = (mean - mean_pooled) / sd_pooled)

p_b <- ggplot(quint_z, aes(x = quintile_idx, y = mean_z, colour = label_short,
                           group = label_short)) +
  geom_line(linewidth = 0.5) +
  geom_point(size = 1.8) +
  scale_x_continuous(breaks = 1:5,
                     labels = c("Q1\n(lowest)", "Q2", "Q3", "Q4",
                                "Q5\n(highest)")) +
  scale_colour_manual(values = c(`Overall`          = okabe_ito[1],
                                 `ISO pleasantness` = okabe_ito[4])) +
  labs(x = "WHO-5 quintile", y = "Mean rating (SD)") +
  theme_pub() +
  guides(colour = guide_legend(nrow = 1))

fig2 <- ((free(p_a, side = "l") | p_b) / (p_c | p_d)) +
  plot_layout(heights = c(1, 0.95), guides = "collect") +
  plot_annotation(tag_levels = "a") &
  theme(legend.position = "bottom",
        legend.direction = "horizontal",
        legend.box       = "horizontal")

save_fig(fig2, "output/Figure_2.png",
         width_in  = mm2in(WIDTH_MM["double_column"]),
         height_in = 5.4)
