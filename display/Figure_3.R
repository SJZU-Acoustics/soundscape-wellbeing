source("display/style.R")

# --------------------------------------------------------------------------
# Panel a — PC1 loadings for the 17 perception variables
# --------------------------------------------------------------------------
load <- read_csv("work/display/fig3_pca_loadings.csv", show_col_types = FALSE)
pc1_var <- read_csv("work/display/fig3_pca_variance.csv", show_col_types = FALSE) %>%
  filter(component == "PC1") %>% pull(explained_variance_ratio)
pc1_var_label <- sprintf("PC1 loading\n(%.1f%% of variance)", 100 * pc1_var)

load_p <- load %>%
  transmute(label, loading = PC1) %>%
  arrange(loading) %>%
  mutate(label = factor(label, levels = label),
         sign  = ifelse(loading >= 0, "Positive", "Negative"))

p_a <- ggplot(load_p, aes(x = loading, y = label, fill = sign)) +
  geom_vline(xintercept = 0, colour = "grey50", linewidth = 0.3) +
  geom_col(width = 0.7) +
  scale_fill_manual(values = c(Positive = okabe_ito[3], Negative = okabe_ito[4]),
                    guide = "none") +
  labs(x = pc1_var_label, y = NULL) +
  theme_pub() +
  theme(axis.text.y = element_text(size = 8))

# --------------------------------------------------------------------------
# Panel b — change per SD of WHO-5 by item
# --------------------------------------------------------------------------
item <- read_csv("work/display/fig3_item_profile.csv", show_col_types = FALSE)

item_p <- item %>%
  filter(item_type %in% c("Pleasantness, positive", "Pleasantness, negative",
                          "Eventfulness, neutral", "Sound source")) %>%
  mutate(item_type = factor(item_type, levels = c("Pleasantness, positive",
                                                  "Pleasantness, negative",
                                                  "Eventfulness, neutral",
                                                  "Sound source")),
         label = fct_reorder(label, estimate))

p_b <- ggplot(item_p, aes(x = estimate, y = label, colour = item_type)) +
  geom_vline(xintercept = 0, colour = "grey50", linewidth = 0.3,
             linetype = "dashed") +
  geom_errorbar(aes(xmin = ci_low, xmax = ci_high), orientation = "y",
                width = 0, linewidth = 0.4) +
  geom_point(size = 1.6) +
  facet_grid(item_type ~ ., scales = "free_y", space = "free_y",
             switch = NULL) +
  scale_colour_manual(values = c(okabe_ito[3], okabe_ito[4],
                                 okabe_ito[2], okabe_ito[5]),
                      guide = "none") +
  scale_x_continuous(breaks = (-2:3)/20, labels = function(x) sprintf("%.2f", x)) +
  labs(x = "Rating difference (SD per SD of WHO-5)", y = NULL) +
  theme_pub() +
  theme(strip.text.y = element_blank(),
        strip.background = element_blank(),
        axis.text.y = element_text(size = 8))

# --------------------------------------------------------------------------
# Panel c — agreement-tendency control
# --------------------------------------------------------------------------
acq <- read_csv("work/display/fig3_acquiescence.csv", show_col_types = FALSE)

acq_long <- acq %>%
  transmute(label,
            Base = who5_base,
            `Agreement-adjusted` = who5_acq_adjusted) %>%
  pivot_longer(c(Base, `Agreement-adjusted`),
               names_to = "model", values_to = "estimate") %>%
  mutate(model = factor(model, levels = c("Base", "Agreement-adjusted")),
         label = fct_reorder(label, abs(estimate), .desc = TRUE))

p_c <- ggplot(acq_long, aes(x = label, y = estimate,
                            shape = model, colour = model)) +
  geom_hline(yintercept = 0, colour = "grey50", linewidth = 0.3,
             linetype = "dashed") +
  geom_point(size = 2.4, position = position_dodge(width = 0.4)) +
  scale_colour_manual(values = c(Base = okabe_ito[1],
                                 `Agreement-adjusted` = okabe_ito[2])) +
  scale_shape_manual(values = c(Base = 16, `Agreement-adjusted` = 17)) +
  scale_x_discrete(labels = function(x) gsub(" ", "\n", x)) +
  labs(x = NULL, y = "Slope (SD per SD of WHO-5)") +
  theme_pub() +
  guides(colour = guide_legend(nrow = 1),
         shape = guide_legend(nrow = 1)) +
  theme(plot.margin = margin(8, 4, 2, 4),
        legend.position = "bottom",
        legend.direction = "horizontal",
        legend.background = element_blank())

fig3 <- (free(p_a, side = "l") + p_b + free(p_c, side = "l")) +
  plot_layout(design = "AB\nCC", widths = c(1.1, 1), heights = c(1.9, 1)) +
  plot_annotation(tag_levels = "a")

save_fig(fig3, "output/Figure_3.png",
         width_in  = mm2in(WIDTH_MM["double_column"]),
         height_in = 6.3)
