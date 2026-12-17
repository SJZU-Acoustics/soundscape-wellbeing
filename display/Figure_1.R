source("display/style.R")

# --------------------------------------------------------------------------
# Panel a — WHO-5 distribution with poor-wellbeing screening threshold
# --------------------------------------------------------------------------
who5 <- read_csv("work/display/fig1_who5_distribution.csv", show_col_types = FALSE)

region_n <- who5 %>%
  count(region_world) %>%
  mutate(label = sprintf("%s\nn = %s", region_world, format(n, big.mark = ",")))

p_a <- ggplot(who5, aes(x = who5_total, fill = who5_group)) +
  geom_histogram(binwidth = 1, colour = "white", linewidth = 0.2,
                 position = "stack") +
  geom_vline(xintercept = 12.5, linetype = "dashed", colour = "black",
             linewidth = 0.4) +
  scale_y_continuous(expand = expansion(mult = c(0, 0.32))) +
  annotate("text", x = 13.3, y = Inf, label = "WHO-5 screening\nthreshold (< 13)",
           hjust = -0.05, vjust = 1.2, size = 2.4, lineheight = 0.9) +
  annotate("text", x = 0, y = Inf,
           label = sprintf("China  n = %s\nEurope n = %s",
                           format(region_n$n[region_n$region_world == "China"], big.mark = ","),
                           format(region_n$n[region_n$region_world == "Europe"], big.mark = ",")),
           hjust = 0, vjust = 1.2, size = 2.4, lineheight = 0.9) +
  scale_fill_manual(values = group_colours, breaks = c("LW", "HW"),
                    labels = c("Lower wellbeing (LW)", "Higher wellbeing (HW)")) +
  scale_x_continuous(breaks = c(0, 5, 13, 20, 25), limits = c(-0.5, 25.5),
                     expand = c(0, 0)) +
  guides(fill = "none") +
  labs(x = "WHO-5 wellbeing index (raw score)", y = "Respondents (count)") +
  theme_pub()

# --------------------------------------------------------------------------
# Panel b — Forest plot of LW − HW standardised differences
# --------------------------------------------------------------------------
core <- read_csv("work/display/fig1_core_contrasts.csv", show_col_types = FALSE)
pc   <- read_csv("work/display/fig1_pca_contrast.csv",  show_col_types = FALSE) %>%
  filter(component == "PC1", term == "LW-HW") %>%
  transmute(label    = "Soundscape appraisal profile (PC1)",
            g        = estimate,
            ci_low   = ci_low,
            ci_high  = ci_high)

forest <- core %>%
  filter(outcome %in% c("overall_soundscape", "isop", "pleasant",
                        "soundscape_appropriateness", "perceived_loudness",
                        "chaotic", "visit_frequency_desired")) %>%
  mutate(flip = outcome %in% c("perceived_loudness", "chaotic"),
         g       = ifelse(flip, -hedges_g_lw_minus_hw, hedges_g_lw_minus_hw),
         ci_low  = ifelse(flip, -hedges_g_ci_high,     hedges_g_ci_low),
         ci_high = ifelse(flip, -hedges_g_ci_low,      hedges_g_ci_high),
         label   = ifelse(flip, paste0(label, " (reversed)"), label)) %>%
  transmute(label, g, ci_low, ci_high) %>%
  bind_rows(pc, .)

label_order <- c(

  "Soundscape appraisal profile (PC1)",
  "Overall soundscape",
  "ISO pleasantness",
  "Pleasant",
  "Soundscape appropriateness",
  "Perceived loudness (reversed)",
  "Chaotic (reversed)",
  "Desired visit frequency"
)
forest$label <- factor(forest$label, levels = rev(label_order))
stopifnot(!anyNA(forest$label), nrow(forest) == 8)
levels(forest$label)[levels(forest$label) == "Desired visit frequency"] <- "Desire to return"

p_b <- ggplot(forest, aes(x = g, y = label)) +
  geom_vline(xintercept = 0, linetype = "dashed", colour = "grey50",
             linewidth = 0.4) +
  geom_errorbar(aes(xmin = ci_low, xmax = ci_high), orientation = "y",
                width = 0, linewidth = 0.4) +
  geom_point(size = 2.2, colour = unname(group_colours["LW"])) +
  scale_x_continuous(limits = c(-0.45, 0.05), breaks = seq(-0.4, 0, 0.1)) +
  labs(x = "LW − HW difference (SD)",
       y = NULL) +
  theme_pub()

# --------------------------------------------------------------------------
# Panel c — PC1 density by wellbeing group
# --------------------------------------------------------------------------
scores <- read_csv("work/display/fig1_pca_scores.csv", show_col_types = FALSE)

mean_lines <- scores %>%
  group_by(who5_group) %>%
  summarise(m = mean(z_PC1_score, na.rm = TRUE), .groups = "drop")

p_c <- ggplot(scores, aes(x = z_PC1_score, fill = who5_group,
                          colour = who5_group)) +
  geom_density(alpha = 0.35, linewidth = 0.4) +
  geom_vline(data = mean_lines, aes(xintercept = m, colour = who5_group),
             linetype = "dashed", linewidth = 0.4, show.legend = FALSE) +
  scale_fill_manual(values = group_colours, breaks = c("LW", "HW"),
                    labels = c("Lower wellbeing (LW)", "Higher wellbeing (HW)")) +
  scale_colour_manual(values = group_colours, breaks = c("LW", "HW"),
                      labels = c("Lower wellbeing (LW)", "Higher wellbeing (HW)")) +
  scale_y_continuous(limits = c(0, 0.60), expand = c(0, 0)) +
  guides(fill = guide_legend(nrow = 1, override.aes = list(alpha = 1)),
         colour = "none") +
  labs(x = "PC1 appraisal profile (z-score)",
       y = "Density") +
  theme_pub()

# --------------------------------------------------------------------------
# Compose
# --------------------------------------------------------------------------
design <- c(
  area(t = 1, l = 1, b = 1, r = 1), # p_a (histogram) -> top-left
  area(t = 2, l = 1, b = 2, r = 1), # p_c (density) -> bottom-left
  area(t = 1, l = 2, b = 2, r = 2)  # p_b (forest) -> right
)

fig1 <- p_a + p_c + p_b +
  plot_layout(design = design, widths = c(1, 1.45), heights = c(1.2, 0.8), guides = "collect") +
  plot_annotation(tag_levels = "a") &
  theme(legend.position = "bottom", legend.direction = "horizontal")

save_fig(fig1, "output/Figure_1.png",
         width_in  = mm2in(WIDTH_MM["double_column"]),
         height_in = 5.4)
