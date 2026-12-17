source("display/style.R")

reg  <- read_csv("work/display/si6_region_congruence.csv",  show_col_types = FALSE)
lang <- read_csv("work/display/si6_language_congruence.csv", show_col_types = FALSE)
load <- read_csv("work/display/si6_structure_loadings.csv",  show_col_types = FALSE)

# Panel a — congruence coefficients China vs Europe per component
reg_p <- reg %>%
  mutate(component = factor(component, levels = c("Eventfulness", "Pleasantness")))

p_a <- ggplot(reg_p, aes(x = component, y = congruence, fill = component)) +
  geom_hline(yintercept = c(0.85, 0.95), linetype = "dashed",
             colour = "grey50", linewidth = 0.3) +
  geom_col(width = 0.5) +
  annotate("text", x = 0.56, y = 0.85, label = "fair (0.85)",
           hjust = 0, vjust = -0.4, size = 2.2, colour = "grey20") +
  annotate("text", x = 0.56, y = 0.95, label = "good (0.95)",
           hjust = 0, vjust = -0.4, size = 2.2, colour = "grey20") +
  scale_fill_manual(values = c(Eventfulness = okabe_ito[4],
                               Pleasantness = okabe_ito[3]),
                    guide = "none") +
  scale_y_continuous(limits = c(0, 1.05), breaks = seq(0, 1, 0.25),
                     expand = c(0, 0)) +
  scale_x_discrete(labels = tolower) +
  labs(x = "Component", y = "Tucker congruence\n(China vs Europe)") +
  theme_pub()

# Panel b — loadings comparison (wide → long → wide on region)
load_long <- load %>%
  select(region, item, Pleasantness, Eventfulness) %>%
  pivot_longer(c(Pleasantness, Eventfulness),
               names_to = "component", values_to = "loading") %>%
  pivot_wider(id_cols = c(item, component),
              names_from = region, values_from = loading)

p_b <- ggplot(load_long, aes(x = China, y = Europe, colour = component)) +
  geom_abline(slope = 1, intercept = 0, linetype = "dashed",
              colour = "grey50", linewidth = 0.3) +
  geom_hline(yintercept = 0, colour = "grey80", linewidth = 0.3) +
  geom_vline(xintercept = 0, colour = "grey80", linewidth = 0.3) +
  geom_point(size = 2) +
  ggrepel::geom_text_repel(aes(label = item), size = 2.2,
                           min.segment.length = 0, seed = 1,
                           segment.size = 0.25, max.overlaps = Inf) +
  scale_colour_manual(values = c(Pleasantness = okabe_ito[3],
                                 Eventfulness = okabe_ito[4]),
                      labels = tolower) +
  coord_fixed(xlim = c(-0.98, 0.62), ylim = c(-0.98, 0.92), clip = "off") +
  labs(x = "China loading", y = "Europe loading") +
  theme_pub()

fig <- (p_a | p_b) +
  plot_layout(widths = c(0.7, 1.2), guides = "collect") +
  plot_annotation(tag_levels = "a") &
  theme(legend.position = "bottom")

save_fig(fig, "output/Figure_S7.png",
         width_in  = mm2in(WIDTH_MM["double_column"]),
         height_in = 4.0)
