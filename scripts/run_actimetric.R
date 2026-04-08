library(actimetric)
library(argparse)

parser <- ArgumentParser()
parser$add_argument("--file", required=TRUE, help="Input filepath")
parser$add_argument("--outdir", required=TRUE, help="Output directory")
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

runActimetric(input_directory = args$file, 
              output_directory = args$outdir,
              studyname = "actimetric",
              classifier = "Adult Wrist RF Trost",
              do.nonwear = TRUE)

load_obj <- function(f)
{
    env <- new.env()
    nm <- load(f, env)[1]
    env[[nm]]
}

x <- load_obj(paste0(args$outdir, "/output_actimetric/time_series/", args$name, ".RData"))
out_path <- paste0(args$outdir, "/time_series/trost/")
if (!file.exists(out_path)) {dir.create(file.path(out_path))}
write.csv(x, paste0(out_path, args$name, ".csv"))
