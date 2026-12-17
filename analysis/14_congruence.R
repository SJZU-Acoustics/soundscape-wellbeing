# Analysis 14: cross-cultural equivalence of the soundscape constructs.
#
# The manuscript reads the wellbeing-soundscape relationship as shared across
# China and Europe. That claim assumes the ISO 12913 soundscape constructs are
# measured comparably in both. The eight perceived affective qualities form a
# circumplex, which conventional confirmatory factor models do not represent
# cleanly, so structural equivalence is assessed with factor-congruence
# analysis: the two-component soundscape structure is recovered in each group,
# aligned by orthogonal Procrustes rotation, and compared with Tucker's
# congruence coefficient.

suppressMessages({
  library(dplyr)
  library(readr)
  library(ggplot2)
  library(patchwork)
})

project_dir <- getwd()
analysis_dir <- file.path(project_dir, "work", "14")
input_path <- file.path(project_dir, "work", "01",
                        "outcome", "clean_data", "clean_core_who_complete.csv")
table_dir <- file.path(analysis_dir, "outcome", "tables")
dir.create(table_dir, recursive = TRUE, showWarnings = FALSE)

paq <- c("pleasant", "vibrant", "eventful", "chaotic",
         "annoying", "monotonous", "uneventful", "calm")

raw <- read_csv(input_path, show_col_types = FALSE)
raw <- raw %>% mutate(across(all_of(paq), as.numeric))

# two-component loading matrix for one group, 8 x 2
group_loadings <- function(data) {
  X <- data[, paq]
  X <- X[stats::complete.cases(X), ]
  pr <- prcomp(X, scale. = TRUE)
  L <- pr$rotation[, 1:2] %*% diag(pr$sdev[1:2])
  rownames(L) <- paq
  L
}

# orthogonal Procrustes rotation of L onto a target
procrustes <- function(L, target) {
  M <- t(L) %*% target
  s <- svd(M)
  L %*% (s$u %*% t(s$v))
}

tucker <- function(x, y) sum(x * y) / sqrt(sum(x^2) * sum(y^2))

congruence_vs_target <- function(L, target) {
  La <- procrustes(L, target)
  sapply(1:2, function(j) abs(tucker(target[, j], La[, j])))
}

# ---- China vs Europe ----
L_cn <- group_loadings(filter(raw, region_world == "China"))
L_eu <- group_loadings(filter(raw, region_world == "Europe"))
L_pool <- group_loadings(raw)

# orient the pooled structure so component 1 is Pleasantness (pleasant pole)
if (abs(L_pool["pleasant", 1]) < abs(L_pool["pleasant", 2])) {
  L_pool <- L_pool[, c(2, 1)]
}
comp_names <- c("Pleasantness", "Eventfulness")
colnames(L_pool) <- comp_names

L_cn_a <- procrustes(L_cn, L_pool)
L_eu_a <- procrustes(L_eu, L_pool)
colnames(L_cn_a) <- comp_names
colnames(L_eu_a) <- comp_names

region_phi <- sapply(1:2, function(j) abs(tucker(L_cn_a[, j], L_eu_a[, j])))

# correlation-matrix congruence
cor_cn <- cor(filter(raw, region_world == "China")[, paq], use = "pairwise")
cor_eu <- cor(filter(raw, region_world == "Europe")[, paq], use = "pairwise")
off <- lower.tri(cor_cn)
cor_congruence <- tucker(cor_cn[off], cor_eu[off])
cor_pearson <- cor(cor_cn[off], cor_eu[off])

# ---- by survey language ----
langs <- sort(unique(stats::na.omit(raw$language_name)))
lang_rows <- lapply(langs, function(lg) {
  sub <- filter(raw, language_name == lg)
  if (nrow(sub[stats::complete.cases(sub[, paq]), ]) < 50) return(NULL)
  phi <- congruence_vs_target(group_loadings(sub), L_pool)
  data.frame(language = lg, n = nrow(sub[stats::complete.cases(sub[, paq]), ]),
             Pleasantness = phi[1], Eventfulness = phi[2])
})
lang_tab <- do.call(rbind, lang_rows)

# ---- output tables ----
region_tab <- data.frame(
  comparison = "China vs Europe", component = comp_names, congruence = region_phi
)
write_csv(region_tab, file.path(table_dir, "region_congruence.csv"))
write_csv(lang_tab, file.path(table_dir, "language_congruence.csv"))

loadings_long <- bind_rows(
  data.frame(region = "China", item = paq, L_cn_a),
  data.frame(region = "Europe", item = paq, L_eu_a)
)
write_csv(loadings_long, file.path(table_dir, "soundscape_structure_loadings.csv"))
