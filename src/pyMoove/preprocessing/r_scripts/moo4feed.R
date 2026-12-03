library(arrow)
library(moo4feed)
library(ggplot2)
library(dplyr)

# The Python pipeline stages a single date's Feed_*.csv file under data/.
extdata_path <- "data"
fileNames.f <- list.files(
  path       = extdata_path,
  pattern    = "^Feed_.*\\.csv$",
  recursive  = TRUE,
  full.names = TRUE
) |> sort()

if (length(fileNames.f) == 0L) {
  stop("No Feed_*.csv input files found in data/")
}

# Tell moo4feed how the staged CSV is structured and which local time zone to
# use when reconciling feeding visits across daylight-saving changes.
set_global_cols(
  tz = "Europe/Stockholm",
  id_col = "cow",
  trans_col = "transponder",
  start_col = "start_time",
  end_col = "end_time",
  bin_col = "bin",
  dur_col = "duration",
  intake_col = "intake",
  start_weight_col = "start_weight",
  end_weight_col = "end_weight",
  bins_feed = 1:58
)

col_names <- c(
  "cow", "bin", "start_time", "intake", "duration",
  "transponder", "end_time", "start_weight", "end_weight"
)

all_fed <- process_all_feed(
  files = fileNames.f,
  col_names = col_names,
  sep = ",",
  header = TRUE,
  adjust_dst = TRUE
)

# These quality-control thresholds and the 1:58 bin range are specific to the
# current farm dataset; adjust them if the input herd or layout changes.
my_qc_config <- qc_config(
  high_dur_feed = 2000,
  large_intake_visit_feed = 8,
  large_intake_rate_feed = 0.008,
  low_feed_intake = 35,
  high_feed_intake = 75,
  low_visit_threshold = 10,
  total_cows_expected = 461,
  replacement_threshold = 26,
  calibration_error = 0.5
)

# Remove duplicate/outlier visits before inferring replacement events.
qc_results <- qc(
  feed = all_fed,
  cfg = my_qc_config,
  verbose = FALSE,
  fix_double_detections = TRUE
)
qc_feed <- qc_results$feed

clean_feed <- knn_clean_feed(
  qc_feed,
  k = 50,
  threshold_percentile = 99.3,
  custom_scaling = list(
    rate = 10000,
    intake = 7,
    duration = 0.03
  ),
  remove_outliers = TRUE
)

# moo4feed returns replacement events grouped by day; write each group with
# the date included in its filename for the pyMoove loader.
replacements <- record_replacement_days(
  comb = clean_feed,
  cfg = qc_config(replacement_threshold = 26)
)
replacement_list <- if (is.data.frame(replacements)) {
  list(replacements)
} else {
  replacements
}

if (length(replacement_list) == 0L) {
  stop("moo4feed did not return any replacement-day data")
}

for (i in seq_along(replacement_list)) {
  day_df <- replacement_list[[i]]
  day_name <- names(replacement_list)[i]
  if (is.null(day_name) || is.na(day_name) || !nzchar(day_name)) {
    day_name <- ""
  }

  raw_date <- if (!is.null(day_df$date) && length(day_df$date) > 0) {
    as.character(day_df$date[1])
  } else if (!is.null(day_df$Date) && length(day_df$Date) > 0) {
    as.character(day_df$Date[1])
  } else {
    day_name
  }
  date_str <- gsub("-", "", raw_date)
  if (!grepl("^\\d{8}$", date_str)) {
    stop("Could not determine an YYYYMMDD date for a replacement table")
  }

  day_df <- day_df |> select(-any_of(c("date", "Date")))
  if ("bout_interval" %in% names(day_df)) {
    day_df$bout_interval <- as.numeric(day_df$bout_interval)
  }

  parquet_path <- sprintf("data/feed_replacements_%s.parquet", date_str)
  csv_path <- sprintf("data/feed_replacements_%s.csv", date_str)
  write_parquet(day_df, parquet_path)
  write.csv(day_df, csv_path, row.names = FALSE)
  cat("Saved replacement events to:", parquet_path, "\n")
}
