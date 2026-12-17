suppressPackageStartupMessages({
  library(ggplot2)
  library(dplyr)
  library(tidyr)
  library(readr)
  library(forcats)
  library(patchwork)
})

WIDTH_MM <- c(single_column = 85, double_column = 178)
mm2in <- function(mm) mm / 25.4

okabe_ito <- c("#0072B2", "#E69F00", "#009E73", "#D55E00", "#56B4E9", "#CC79A7", "#F0E442", "#000000")

group_colours  <- c(LW = "#D55E00", HW = "#0072B2")
region_colours <- c(China = "#E69F00", Europe = "#009E73")
space_colours  <- c(green = "#009E73", built = "#56B4E9")

theme_pub <- function(base_size = 8, axis_title_size = 9) {
  theme_classic(base_size = base_size, base_family = "Helvetica") %+replace%
    theme(
      axis.line          = element_line(colour = "black", linewidth = 0.4),
      axis.ticks         = element_line(colour = "black", linewidth = 0.4),
      axis.title         = element_text(size = axis_title_size),
      axis.text          = element_text(size = base_size, colour = "black"),
      legend.text        = element_text(size = base_size - 1),
      legend.title       = element_blank(),
      legend.position    = "bottom",
      legend.background  = element_blank(),
      legend.key         = element_blank(),
      legend.key.size    = unit(0.35, "cm"),
      legend.margin      = margin(0, 0, 0, 0),
      legend.box.spacing = unit(0.05, "cm"),
      panel.grid         = element_blank(),
      plot.tag           = element_text(size = 10, face = "bold"),
      # plot.tag.position  = c(0, 1),
      plot.background    = element_rect(fill = "white", colour = NA),
      panel.background   = element_rect(fill = "white", colour = NA),
      plot.margin        = margin(8, 4, 2, 4),
      strip.background   = element_blank(),
      strip.text         = element_text(size = base_size, colour = "black")
    )
}

save_fig <- function(plot, filename, width_in, height_in) {
  ggsave(
    filename = filename,
    plot     = plot,
    width    = width_in,
    height   = height_in,
    units    = "in",
    dpi      = 600,
    bg       = "white"
  )
  cat("Wrote", filename, sprintf("(%.2f x %.2f in)\n", width_in, height_in))
}
