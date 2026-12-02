library(arrow)
library(data.table)
library(AniSpace)

# The Python pipeline writes this intermediate file in a temporary data/
# directory before invoking this script.
cat("1. Loading raw RTLS dataset from Parquet...\n")
raw_dt <- as.data.table(read_parquet("data/rtls_raw_combined.parquet"))
cat("Loaded", nrow(raw_dt), "rows for", uniqueN(raw_dt$cow_id), "cows.\n")

cat("2. Constructing AniSpace spatial object...\n")
# AniSpace needs the timestamp, cow ID and metre-based coordinates identified
# here; the two-second resolution matches the cleaned dataset's time grid.
ani_obj <- load.Space(
  PosObj    = as.data.frame(raw_dt),
  Time.col  = "timestamp",
  ID.col    = "cow_id",
  x.col     = "x",
  y.col     = "y",
  TRes      = 2,
  Temp.sort = TRUE,
  verbose   = TRUE
)

cat("3. Filtering trajectory spikes (> 2.5 m/s)...\n")
# Remove implausibly fast fixes, then fill short gaps (up to 120 seconds).
ani_clean <- spikes(
  AniObj    = ani_obj,
  method    = "filter",
  max.speed = 2.5,
  verbose   = TRUE
)

cat("4. Interpolating missing fixes (Makima algorithm)...\n")
ani_interp <- interpolate(
  AniObj  = ani_clean,
  method  = "makima",
  TRes    = 2,
  TCap    = 120,
  tails   = FALSE,
  verbose = TRUE
)

cat("5. Exporting cleaned AniSpace trajectories...\n")
# Convert AniSpace's per-cow trajectories back into one tabular dataset.
position_rows <- lapply(seq_along(ani_interp@Pos), function(i) {
  positions <- as.data.frame(ani_interp@Pos[[i]])
  if (nrow(positions) == 0L) {
    return(NULL)
  }

  dt <- diff(as.numeric(positions$Time))
  dx <- diff(as.numeric(positions$x))
  dy <- diff(as.numeric(positions$y))
  velocity <- c(NA_real_, sqrt(dx^2 + dy^2) / dt)
  velocity[!is.finite(velocity)] <- NA_real_
  positions$velocity <- velocity

  cbind(
    NIDs = rep(ani_interp@NIDs[i], nrow(positions)),
    IDs = rep(ani_interp@IDs[i], nrow(positions)),
    positions
  )
})
position_rows <- Filter(Negate(is.null), position_rows)

if (length(position_rows) > 0L) {
  clean_dt <- rbindlist(position_rows, use.names = TRUE)
} else {
  clean_dt <- data.table(
    NIDs = integer(),
    IDs = character(),
    Time = integer(),
    x = numeric(),
    y = numeric()
  )
}

clean_dt[, datetime := as.POSIXct(
  ani_interp@TLim[1] + Time,
  origin = "1970-01-01",
  tz = "UTC"
)]

# This stable filename is one of the files expected by load_processed_dataset().
write_parquet(clean_dt, "data/rtls_cleaned_anispace.parquet")
cat("Done! Cleaned spatial data saved to data/rtls_cleaned_anispace.parquet\n")
