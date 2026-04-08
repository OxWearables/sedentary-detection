library(argparse)
library(GGIR)

parser <- ArgumentParser()
parser$add_argument("--file", required=TRUE, help="Input filepath")
parser$add_argument("--outdir", required=TRUE, help="Working directory")
parser$add_argument("--name", required=FALSE, help="Filename (optional)")

args <- parser$parse_args()

extract_name <- function(path) {
  compressed <- c("gz", "xz", "lzma", "bz2", "zip")  
  fn <- basename(path)

  get_ext <- function(x) {
    pos <- regexpr("\\.[^.]+$", x)
    if (pos < 0) return("")
    tolower(substr(x, pos + 1, nchar(x)))
  }

  remove_ext <- function(x) {
    sub("\\.[^.]+$", "", x)
  }

  ext <- get_ext(fn)

  if (ext %in% compressed) {
    fn <- remove_ext(fn)
    ext <- get_ext(fn)
  }

  fn <- remove_ext(fn)
  
  return(fn)
}

if (is.null(args$name)) {
  args$name <- extract_name(args$file)
}

# GGIR default, and Bakrania

outdir_enmo <- paste0(args$outdir, "ggir_enmo")
if (!dir.exists(outdir_enmo)) {
  dir.create(outdir_enmo, recursive = TRUE)
}

GGIR(
  #=====================
  # Part 1
  #=====================
  datadir = args$file,
  outputdir = outdir_enmo,
  do.report = c(2),
  do.cal = TRUE,
  studyname = args$name,

  #=====================
  # Part 2
  #=====================
  strategy = 1,
  hrs.del.start = 0,
  hrs.del.end = 0,
  includedaycrit = 0, 
  includenightcrit = 0,
  epochvalues2csv = TRUE,                     # REQUIRED for 5-sec epoch output
  do.anglez = TRUE,
  iglevels = FALSE,
  cosinor = FALSE,
  do.neishabouricounts = FALSE,               # ActiLife counts

  #=====================
  # Part 3 + 4
  #=====================
  def.noc.sleep = 1,
  relyonguider = TRUE,                        # Used for sleep detection
  outliers.only = FALSE,                      # Skip advanced sleep outlier handling
  do.visual = FALSE,
  excludefirst.part4 = FALSE,
  sleepwindowType = "TimeInBed",
  HASIB.algo = "vanHees2015",                 # Used for sleep detection
  
  #=====================
  # Part 5 (Epochs & Activity Metrics)
  #=====================
  excludefirstlast.part5 = FALSE,
  threshold.lig = c(40, 32.6),                # Default GGIR (40) and Bakrania (32.6)
  do.imp = FALSE,                             # Don't do any imputation
  windowsizes = c(5,900,3600),                # Default values; 5-sec maintained
  do.enmo = TRUE,                             # Calculate ENMO (truncated)
  do.enmoa = FALSE,                           # Do not ENMOabs here
  acc.metric = "ENMO",                        # ENMO is the metric for epoch output
  part5_agg2_60seconds = FALSE,               # Keep FALSE to retain 5-sec resolution
  save_ms5rawlevels = TRUE,                   # REQUIRED to export epoch-level data
  save_ms5raw_format = "csv",                 # CSV output for epochs
  save_ms5raw_without_invalid = FALSE,        # Include all data, even invalid
  overwrite = TRUE,                           # Overwrite existing outputs
  do.parallel = FALSE,
  desiredtz = ""                              # Leave blank to use system timezone
)

# Fraysse
outdir_enmo_abs <- paste0(args$outdir, "/ggir_abs")
if (!dir.exists(outdir_enmo_abs)) {
  dir.create(outdir_enmo_abs, recursive = TRUE)
}

GGIR(
  #=====================
  # Part 1
  #=====================
  datadir = args$file,
  outputdir = outdir_enmo_abs,
  studyname = args$name,
  do.report = c(2),
  do.cal = TRUE,
  
  #=====================
  # Part 2
  #=====================
  strategy = 1,
  hrs.del.start = 0,
  hrs.del.end = 0,
  includedaycrit = 0,
  includenightcrit = 0,
  epochvalues2csv = TRUE,                     # REQUIRED for 5-sec epoch output
  do.anglez = FALSE,
  iglevels = FALSE,
  cosinor = FALSE,
  do.neishabouricounts = FALSE,               # ActiLife counts

  #=====================
  # Part 3 + 4
  #=====================
  def.noc.sleep = 1,
  relyonguider = TRUE,                        # Used for sleep detection
  outliers.only = FALSE,                      # Skip advanced sleep outlier handling
  do.visual = FALSE,
  excludefirst.part4 = FALSE,
  sleepwindowType = "TimeInBed",
  HASIB.algo = "vanHees2015",                 # Used for sleep detection
  
  #=====================
  # Part 5 (Epochs & Activity Metrics)
  #=====================
  excludefirstlast.part5 = FALSE,
  threshold.lig = c(62.5),
  do.imp = FALSE,                             # Don't do any imputation
  windowsizes = c(5,900,3600),                # Default values; 5-sec maintained
  do.enmo = FALSE,                            # Do not calculate ENMO (truncated)
  do.enmoa = TRUE,                            # Use ENMOabs
  acc.metric = "ENMOa",                       # ENMOa is the metric for epoch output
  part5_agg2_60seconds = FALSE,               # Keep FALSE to retain 5-sec resolution
  save_ms5rawlevels = TRUE,                   # REQUIRED to export epoch-level data
  save_ms5raw_format = "csv",                 # CSV output for epochs
  save_ms5raw_without_invalid = FALSE,        # Include all data, even invalid
  overwrite = TRUE,                           # Overwrite existing outputs
  do.parallel = FALSE,
  desiredtz = ""                              # Leave blank to use system timezone
)

copy_if_exists <- function(src, dest, msg_name) {
  if (file.exists(src)) {
    dir.create(dirname(dest), recursive = TRUE, showWarnings = FALSE)
    ok <- file.copy(src, dest, overwrite = TRUE)
    if (!ok) warning("Failed to copy ", msg_name, " to ", dest)
  } else {
    warning("WARNING: ", msg_name, " output missing for ", src)
  }
}

copy_if_exists(paste0(args$outdir, "/ggir_enmo/output_", args$name, "/meta/ms5.outraw/32.6_100_400/", args$name, "_T5A5.csv"),
               paste0(args$outdir, "/time_series/bakrania/", args$name, ".csv"), "bakrania")

copy_if_exists(paste0(args$outdir, "/ggir_enmo/output_", args$name, "/meta/ms5.outraw/40_100_400/", args$name, "_T5A5.csv"),
               paste0(args$outdir, "/time_series/ggir_default/", args$name, ".csv"), "ggir_default")

copy_if_exists(paste0(args$outdir, "/ggir_abs/output_", args$name, "/meta/ms5.outraw/62.5_100_400/", args$name, "_T5A5.csv"),
               paste0(args$outdir, "/time_series/fraysse/", args$name, ".csv"), "fraysse")
