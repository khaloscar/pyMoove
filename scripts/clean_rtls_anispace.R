# Standalone script for cleaning RTLS data for AniSpace.
script_args <- commandArgs(trailingOnly = FALSE)
script_file <- sub(
  "^--file=",
  "",
  grep("^--file=", script_args, value = TRUE)[1]
)
script_dir <- dirname(normalizePath(script_file))
project_root <- normalizePath(file.path(script_dir, ".."))
if (basename(getwd()) == "scripts") {
  setwd(project_root)
}

source(file.path(
  project_root,
  "src",
  "pyMoove",
  "preprocessing",
  "r_scripts",
  "clean_rtls_anispace.R"
))
