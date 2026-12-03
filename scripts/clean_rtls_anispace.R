# Compatibility wrapper for running the packaged AniSpace step from the
# repository. The CLI calls the packaged resource directly.
script_args <- commandArgs(trailingOnly = FALSE)
script_file <- sub(
  "^--file=",
  "",
  grep("^--file=", script_args, value = TRUE)[1]
)
script_dir <- dirname(normalizePath(script_file))
project_root <- normalizePath(file.path(script_dir, ".."))
if (basename(getwd()) == "scripts") {
  # Resolve the script's relative data/ paths from the repository root.
  setwd(project_root)
}

# Keep the implementation in one place so the CLI and repository wrapper
# cannot drift apart.
source(file.path(
  project_root,
  "src",
  "pyMoove",
  "preprocessing",
  "r_scripts",
  "clean_rtls_anispace.R"
))
