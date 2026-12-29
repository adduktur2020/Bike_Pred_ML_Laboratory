
# ============================================================
# FILE: R/model_prediction.R
# PURPOSE: Manual prediction and model inference
# ============================================================

library(tidyverse)


# ------------------------------------------------------------
# 1. PREPARE MANUAL INPUT DATA
# ------------------------------------------------------------

prepare_manual_input <- function(
    temperature,
    apparent_temperature,
    humidity,
    windspeed,
    season,
    year,
    month,
    hour,
    holiday,
    weekday,
    workingday,
    weather,
    training_data
) {
  
  # Use training data to preserve exact factor levels
  new_data <- training_data[1, , drop = FALSE]
  
  new_data <- new_data %>%
    
    select(-cnt)
  
  # Assign categorical values using training factor levels
  
  new_data$season <- factor(
    season,
    levels = levels(training_data$season)
  )
  
  new_data$yr <- factor(
    year,
    levels = levels(training_data$yr)
  )
  
  new_data$mnth <- factor(
    month,
    levels = levels(training_data$mnth)
  )
  
  new_data$hr <- factor(
    hour,
    levels = levels(training_data$hr)
  )
  
  new_data$holiday <- factor(
    holiday,
    levels = levels(training_data$holiday)
  )
  
  new_data$weekday <- factor(
    weekday,
    levels = levels(training_data$weekday)
  )
  
  new_data$workingday <- factor(
    workingday,
    levels = levels(training_data$workingday)
  )
  
  new_data$weathersit <- factor(
    weather,
    levels = levels(training_data$weathersit)
  )
  
  # Assign continuous variables
  
  new_data$temp <- temperature
  
  new_data$atemp <- apparent_temperature
  
  new_data$hum <- humidity
  
  new_data$windspeed <- windspeed
  
  # Validate categorical inputs
  
  if (anyNA(new_data)) {
    stop(
      "One or more categorical inputs are not recognised."
    )
  }
  
  # Validate numerical inputs
  
  numeric_values <- c(
    temperature,
    apparent_temperature,
    humidity,
    windspeed
  )
  
  if (any(!is.finite(numeric_values))) {
    stop("Numerical inputs must be finite.")
  }
  
  if (any(numeric_values < 0 | numeric_values > 1)) {
    stop(
      "Normalised weather values must be between 0 and 1."
    )
  }
  
  new_data
  
}


# ------------------------------------------------------------
# 2. GENERATE PREDICTION USING SELECTED MODEL
# ------------------------------------------------------------

predict_bike_demand <- function(
    trained_model,
    new_data
) {
  
  if (trained_model$model_name == "Mean Baseline") {
    
    predicted_value <- trained_model$baseline
    
  } else {
    
    predicted_value <- predict(
      trained_model$model,
      new_data = new_data
    )$.pred
    
  }
  
  tibble(
    predicted_bike_rentals = as.numeric(
      predicted_value
    )
    
  ) %>%
    
    mutate(
      predicted_bike_rentals = pmax(
        0,
        predicted_bike_rentals
      )
    )
  
}


# ------------------------------------------------------------
# 3. GENERATE PREDICTIONS FROM ALL ALGORITHMS
# ------------------------------------------------------------

predict_with_all_models <- function(
    trained_models,
    new_data
) {
  
  results <- lapply(
    
    trained_models,
    
    function(model) {
      
      predict_bike_demand(
        trained_model = model,
        new_data = new_data
      ) %>%
        
        mutate(
          model = model$model_name,
          .before = 1
        )
      
    }
    
  )
  
  bind_rows(results) %>%
    
    arrange(predicted_bike_rentals)
  
}


# ------------------------------------------------------------
# 4. SAVE TRAINED MODEL
# ------------------------------------------------------------

save_trained_model <- function(
    trained_model,
    file_path
) {
  
  saveRDS(
    trained_model,
    file = file_path
  )
  
  message("Model saved: ", file_path)
  
}


# ------------------------------------------------------------
# 5. LOAD TRAINED MODEL
# ------------------------------------------------------------

load_trained_model <- function(
    file_path
) {
  
  if (!file.exists(file_path)) {
    stop("Model file not found.")
  }
  
  readRDS(file_path)
  
}
