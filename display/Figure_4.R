source("display/style.R")

# --------------------------------------------------------------------------
# Panel a — observed vs wellbeing-adjusted PC1 across 30 sites
# --------------------------------------------------------------------------
mon  <- read_csv("work/display/fig5_site_monitoring.csv",  show_col_types = FALSE)
boot <- read_csv("work/display/fig5_bootstrap_cis.csv",    show_col_types = FALSE) %>%
  filter(outcome == "pc1_appraisal") %>%
  select(site_key, adjusted_ci_lo, adjusted_ci_hi)

mon <- mon %>%
  left_join(boot, by = "site_key") %>%
  mutate(space_type = factor(space_type, levels = c("built", "green"),
                             labels = c("Built", "Green")))

p_a <- ggplot(mon, aes(x = pc1_observed_z, y = pc1_adjusted_z,
                       colour = space_type)) +
  geom_abline(slope = 1, intercept = 0, linetype = "dashed",
              colour = "grey50", linewidth = 0.4) +
  geom_linerange(aes(ymin = adjusted_ci_lo, ymax = adjusted_ci_hi),
                 linewidth = 0.35, alpha = 0.7, show.legend = FALSE) +
  geom_point(size = 1.8, alpha = 0.9) +
  scale_colour_manual(values = c(`Built`        = unname(space_colours["built"]),
                                 `Green` = unname(space_colours["green"]))) +
  coord_cartesian(xlim = c(-1.65, 1.45), ylim = c(-1.65, 1.45),
                  expand = FALSE) +
  labs(x = "Observed site mean PC1\n(z-score)",
       y = "Adjusted site mean PC1\n(z-score, 95% CI)") +
  theme_pub() +
  guides(colour = guide_legend(nrow = 1))

# --------------------------------------------------------------------------
# Panel b — distribution of site rank shifts on PC1
# --------------------------------------------------------------------------
shift_tab <- mon %>%
  count(pc1_rank_shift) %>%
  arrange(pc1_rank_shift)

boot_summary <- read_csv("work/display/fig5_bootstrap_summary.csv",
                         show_col_types = FALSE) %>%
  filter(outcome == "pc1_appraisal")

p_b <- ggplot(shift_tab, aes(x = pc1_rank_shift, y = n)) +
  geom_col(width = 0.7, fill = okabe_ito[1]) +
  geom_vline(xintercept = c(-1.5, 1.5), linetype = "dashed",
             colour = "grey50", linewidth = 0.3) +
  scale_y_continuous(expand = expansion(mult = c(0, 0.08))) +
  scale_x_continuous(breaks = sort(unique(shift_tab$pc1_rank_shift))) +
  labs(x = "PC1 site rank shift\n(observed − adjusted)",
       y = "Sites (count)") +
  theme_pub()

# --------------------------------------------------------------------------
# Panel c — expected indicator shift per population WHO-5 difference
# --------------------------------------------------------------------------
boot_all <- read_csv("work/display/fig5_bootstrap_summary.csv", show_col_types = FALSE) %>%
  filter(outcome %in% c("pc1_appraisal", "overall_soundscape")) %>%
  mutate(label_short = recode(outcome,
                              pc1_appraisal      = "PC1 appraisal",
                              overall_soundscape = "Overall soundscape"))

x_grid <- seq(0, 1.2, length.out = 50)
slope_ribbon <- boot_all %>%
  rowwise() %>%
  do(tibble(label_short = .$label_short,
            x   = x_grid,
            y   = abs(.$beta_observed) * x_grid,
            ymin = pmin(abs(.$beta_ci_lo), abs(.$beta_ci_hi)) * x_grid,
            ymax = pmax(abs(.$beta_ci_lo), abs(.$beta_ci_hi)) * x_grid))

who_sd <- read_csv("work/display/fig2_scales.csv", show_col_types = FALSE) %>%
  filter(outcome == "who5_percent") %>% pull(sd)
pair_gaps <- as.vector(dist(mon$who5_percent_mean)) / who_sd
stopifnot(length(pair_gaps) == 435)
p_c <- ggplot(slope_ribbon, aes(x = x, y = y, colour = label_short,
                                fill = label_short)) +
  geom_hline(yintercept = 0, colour = "grey80", linewidth = 0.3) +
  geom_ribbon(aes(ymin = ymin, ymax = ymax), alpha = 0.18, colour = NA) +
  geom_line(linewidth = 0.6) +
  geom_vline(xintercept = median(pair_gaps), linetype = "dashed", linewidth = 0.3) +
  annotate("text", x = median(pair_gaps)+0.03, y = 0.235, hjust = 0,
           label = sprintf("Median difference\n%.2f SD", median(pair_gaps)), size = 2.8) +
  scale_colour_manual(values = c(`PC1 appraisal`      = okabe_ito[4],
                                 `Overall soundscape` = okabe_ito[1])) +
  scale_fill_manual(values   = c(`PC1 appraisal`      = okabe_ito[4],
                                 `Overall soundscape` = okabe_ito[1])) +
  scale_x_continuous(limits = c(0, 1.2), breaks = seq(0, 1.2, 0.3)) +
  scale_y_continuous(limits = c(0, 0.26)) +
  labs(x = "WHO-5 mean difference (SD)",
       y = "Score difference (SD)") +
  theme_pub() +
  guides(colour = guide_legend(nrow = 1),
         fill   = guide_legend(nrow = 1))

fig5 <- wrap_plots(
  A = p_a, B = p_b, C = p_c,
  D = guide_area(),
  design = "AB\nCD",
  widths  = c(1.2, 1),
  heights = c(1.2, 0.9),
  guides  = "collect"
) +
  plot_annotation(tag_levels = "a") &
  theme(legend.position = "right",
        legend.direction = "vertical",
        legend.box       = "vertical",
        legend.justification = c(0, 0.5))

save_fig(fig5, "output/Figure_4.png",
         width_in  = mm2in(WIDTH_MM["double_column"]),
         height_in = 4.6)
