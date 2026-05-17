suppressPackageStartupMessages({
  library(mixOmics)
})

parse_args <- function(args) {
  parsed <- list()
  i <- 1
  while (i <= length(args)) {
    key <- args[[i]]
    value <- if (i + 1 <= length(args)) args[[i + 1]] else NULL
    parsed[[sub("^--", "", key)]] <- value
    i <- i + 2
  }
  parsed
}

load_block <- function(path) {
  block <- read.csv(path, row.names = 1, check.names = FALSE)
  as.matrix(block)
}

main <- function() {
  args <- parse_args(commandArgs(trailingOnly = TRUE))
  input_dir <- args[["input-dir"]]
  predictions_out <- args[["predictions-out"]]
  selected_dir <- args[["selected-dir"]]
  ncomp <- as.integer(args[["ncomp"]])
  design_weight <- as.numeric(args[["design-weight"]])
  distance <- args[["distance"]]

  train_label_path <- file.path(input_dir, "train_labels.csv")
  keepx_path <- file.path(input_dir, "keepx.csv")

  train_labels <- factor(read.csv(train_label_path, stringsAsFactors = FALSE)$label)
  keepx_df <- read.csv(keepx_path, stringsAsFactors = FALSE)

  train_paths <- list.files(input_dir, pattern = "^train_.*\\.csv$", full.names = TRUE)
  train_paths <- train_paths[basename(train_paths) != "train_labels.csv"]
  test_paths <- list.files(input_dir, pattern = "^test_.*\\.csv$", full.names = TRUE)

  block_names <- sub("^train_(.*)\\.csv$", "\\1", basename(train_paths))
  train_blocks <- setNames(lapply(train_paths, load_block), block_names)
  test_names <- sub("^test_(.*)\\.csv$", "\\1", basename(test_paths))
  test_blocks <- setNames(lapply(test_paths, load_block), test_names)

  if (length(train_blocks) < 2) {
    stop("DIABLO requires at least two blocks.")
  }

  if (!identical(sort(names(train_blocks)), sort(names(test_blocks)))) {
    stop("Train and test blocks do not match.")
  }

  keepX <- list()
  for (block_name in names(train_blocks)) {
    configured_keep <- keepx_df$keep[keepx_df$block == block_name][1]
    keep_value <- min(as.integer(configured_keep), ncol(train_blocks[[block_name]]))
    keepX[[block_name]] <- rep(max(1, keep_value), ncomp)
  }

  design <- matrix(
    design_weight,
    nrow = length(train_blocks),
    ncol = length(train_blocks),
    dimnames = list(names(train_blocks), names(train_blocks))
  )
  diag(design) <- 0

  model <- block.splsda(
    X = train_blocks,
    Y = train_labels,
    ncomp = ncomp,
    keepX = keepX,
    design = design,
    scheme = "centroid"
  )

  predictions <- predict(model, newdata = test_blocks, dist = distance)
  vote_matrix <- predictions$WeightedVote[[distance]]
  final_predictions <- vote_matrix[, ncol(vote_matrix)]

  dir.create(selected_dir, recursive = TRUE, showWarnings = FALSE)
  for (block_name in names(train_blocks)) {
    selected <- selectVar(model, block = block_name, comp = 1)[[block_name]]$name
    selected_df <- data.frame(feature = selected, stringsAsFactors = FALSE)
    write.csv(
      selected_df,
      file = file.path(selected_dir, sprintf("selected_%s.csv", block_name)),
      row.names = FALSE
    )
  }

  prediction_df <- data.frame(predicted = final_predictions, stringsAsFactors = FALSE)
  write.csv(prediction_df, file = predictions_out, row.names = FALSE)
}

main()
