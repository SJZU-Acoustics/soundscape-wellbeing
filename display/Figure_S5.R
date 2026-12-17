source("display/style.R")

miss <- read_csv("work/display/si5_acoustic_missingness.csv", show_col_types = FALSE)
adj  <- read_csv("work/display/si5_acoustic_adjusted.csv",   show_col_types = FALSE)

site_names <- read_csv("display/site_labels.csv", show_col_types = FALSE)
site_label_en <- setNames(site_names$label, site_names$source)

# Panel a — % complete acoustic per site, ordered by region
miss <- miss %>%
  arrange(region_world, all_acoustic_complete_pct) %>%
  mutate(site_label = recode(site_label, !!!site_label_en),
         site_label = factor(site_label, levels = site_label))

p_a <- ggplot(miss, aes(x = all_acoustic_complete_pct, y = site_label,
                        fill = region_world)) +
  geom_col(width = 0.7) +
  geom_text(data = filter(miss, all_acoustic_complete_pct == 0),
            aes(x = 2, y = site_label, label = "0%"),
            inherit.aes = FALSE, hjust = 0, size = 2.0,
            colour = "grey20") +
  scale_fill_manual(values = region_colours) +
  scale_x_continuous(limits = c(0, 100), breaks = seq(0, 100, 25),
                     expand = c(0, 0)) +
  labs(x = "All seven indicators (% of visitors)",
       y = NULL) +
  theme_pub() +
  theme(axis.text.y = element_text(size = 6))

# Panel b — base vs acoustic-adjusted WHO-5 effect per outcome
adj_p <- adj %>%
  pivot_longer(c(base_low_wellbeing_coef_sd, adjusted_low_wellbeing_coef_sd),
               names_to = "model", values_to = "estimate") %>%
  mutate(model = recode(model,
                        base_low_wellbeing_coef_sd     = "Base",
                        adjusted_low_wellbeing_coef_sd = "Acoustic-adjusted"),
         model = factor(model, levels = c("Base", "Acoustic-adjusted")),
         label = fct_reorder(sub("Desired visit frequency", "Desire to return", outcome_label), abs(estimate), .desc = TRUE))

p_b <- ggplot(adj_p, aes(x = estimate, y = label,
                          colour = model, shape = model)) +
  geom_vline(xintercept = 0, linetype = "dashed", colour = "grey50",
             linewidth = 0.4) +
  geom_point(size = 2, position = position_dodge(width = 0.5)) +
  scale_colour_manual(values = c(Base = okabe_ito[1],
                                 `Acoustic-adjusted` = okabe_ito[2])) +
  scale_shape_manual(values = c(Base = 16, `Acoustic-adjusted` = 17)) +
  labs(x = "LW − HW difference (SD)", y = NULL) +
  theme_pub() +
  theme(axis.text.y = element_text(size = 6.5))

fig <- (p_a | p_b) +
  plot_layout(widths = c(1, 1.1), guides = "collect") +
  plot_annotation(tag_levels = "a") &
  theme(legend.position = "bottom")

save_fig(fig, "output/Figure_S5.png",
         width_in  = mm2in(WIDTH_MM["double_column"]),
         height_in = 5.0)
