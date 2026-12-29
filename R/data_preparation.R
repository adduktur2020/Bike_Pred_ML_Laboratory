
# ============================================================
# FILE: R/data_preparation.R
# PURPOSE: Data import, cleaning and preparation
# ============================================================

library(tidyverse)
library(tidymodels)


# ------------------------------------------------------------
# 1. IMPORT DATA
# ------------------------------------------------------------

load_bike_data <- function(
    file_path = "data/hour.csv"
) {
  
  if (!file.exists(file_path)) {
    stop("Cannot find data/hour.csv. Check your project directory.")
  }
  
  data <- readr::read_csv(
    file_path,
    show_col_types = FALSE
  )
  
  data
  
}


# ------------------------------------------------------------
# 2. DATA QUALITY CHECKS
# ------------------------------------------------------------

check_data_quality <- function(data) {
  
  cat("\nDATA DIMENSIONS\n")
  print(dim(data))
  
  cat("\nMISSING VALUES\n")
  print(colSums(is.na(data)))
  
  cat("\nDUPLICATED RECORDS\n")
  print(sum(duplicated(data)))
  
  cat("\nDATA STRUCTURE\n")
  glimpse(data)
  
  cat("\nSUMMARY STATISTICS\n")
  print(summary(data))
  
}


# ------------------------------------------------------------
# 3. CLEAN DATA
# ------------------------------------------------------------

clean_bike_data <- function(data) {
  
  required_columns <- c(
    "dteday", "season", "yr", "mnth", "hr",
    "holiday", "weekday", "workingday",
    "weathersit", "temp", "atemp",
    "hum", "windspeed", "casual",
    "registered", "cnt"
  )
  
  missing_columns <- setdiff(
    required_columns,
    names(data)
  )
  
  if (length(missing_columns) > 0) {
    stop(
      paste(
        "Missing columns:",
        paste(missing_columns, collapse = ", ")
      )
    )
  }
  
  cleaned <- data %>%
    
    mutate(
      dteday = as.Date(dteday)
    ) %>%
    
    # Preserve chronological ordering
    arrange(dteday, hr) %>%
    
    # Remove incomplete records
    drop_na() %>%
    
    # Remove variables that should not be predictors
    select(
      -instant,
      -casual,
      -registered,
      -dteday
    ) %>%
    
    # Convert categorical variables
    mutate(
      season = factor(season),
      yr = factor(yr),
      mnth = factor(mnth),
      hr = factor(hr),
      holiday = factor(holiday),
      weekday = factor(weekday),
      workingday = factor(workingday),
      weathersit = factor(weathersit)
    )
  
  cleaned
  
}


# ------------------------------------------------------------
# 4. DEFINE PREDICTORS
# ------------------------------------------------------------

get_predictor_names <- function() {
  
  c(
    "season",
    "yr",
    "mnth",
    "hr",
    "holiday",
    "weekday",
    "workingday",
    "weathersit",
    "temp",
    "atemp",
    "hum",
    "windspeed"
  )
  
}


# ------------------------------------------------------------
# 5. CHRONOLOGICAL DATA SPLIT
# ------------------------------------------------------------

split_bike_data <- function(
    data,
    training_proportion = 0.80
) {
  
  if (training_proportion <= 0 ||
      training_proportion >= 1) {
    
    stop("Training proportion must be between 0 and 1.")
    
  }
  
  split <- initial_time_split(
    data,
    prop = training_proportion
  )
  
  list(
    split = split,
    train = training(split),
    test = testing(split)
  )
  
}


# ------------------------------------------------------------
# 6. CREATE PREPROCESSING RECIPE
# ------------------------------------------------------------

create_bike_recipe <- function(training_data) {
  
  recipe(
    cnt ~ .,
    data = training_data
  ) %>%
    
    # Remove zero-variance predictors
    step_zv(all_predictors()) %>%
    
    # Convert categorical predictors to dummy variables
    step_dummy(all_nominal_predictors()) %>%
    
    # Normalise numerical predictors
    step_normalize(all_numeric_predictors())
  
}


# ------------------------------------------------------------
# 7. COMPLETE DATA PREPARATION PIPELINE
# ------------------------------------------------------------

prepare_bike_data <- function(
    file_path = "data/hour.csv",
    training_proportion = 0.80
) {
  
  raw_data <- load_bike_data(file_path)
  
  check_data_quality(raw_data)
  
  cleaned_data <- clean_bike_data(raw_data)
  
  data_split <- split_bike_data(
    cleaned_data,
    training_proportion
  )
  
  bike_recipe <- create_bike_recipe(
    data_split$train
  )
  
  list(
    raw = raw_data,
    cleaned = cleaned_data,
    train = data_split$train,
    test = data_split$test,
    split = data_split$split,
    recipe = bike_recipe
  )
  
}
