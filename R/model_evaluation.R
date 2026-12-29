
# ============================================================
# FILE: R/model_evaluation.R
# PURPOSE: Model evaluation and visualisation
# ============================================================

library(tidymodels)
library(ggplot2)
library(dplyr)


# ------------------------------------------------------------
# 1. GENERATE PREDICTIONS
# ------------------------------------------------------------

generate_model_predictions <- function(
    trained_model,
    testing_data
) {
  
  if (trained_model$model_name == "Mean Baseline") {
    
    predicted <- rep(
      trained_model$baseline,
      nrow(testing_data)
    )
    
  } else {
    
    predicted <- predict(
      trained_model$model,
      new_data = testing_data
    )$.pred
    
  }
  
  tibble(
    actual = testing_data$cnt,
    predicted = as.numeric(predicted),
    residual = actual - predicted
  )
  
}


# ------------------------------------------------------------
# 2. CALCULATE PERFORMANCE METRICS
# ------------------------------------------------------------

calculate_metrics <- function(
    predictions,
    training_time
) {
  
  result <- metric_set(
    rmse,
    mae,
    rsq
  )(
    predictions,
    truth = actual,
    estimate = predicted
  )
  
  result %>%
    
    select(.metric, .estimate) %>%
    
    pivot_wider(
      names_from = .metric,
      values_from = .estimate
    ) %>%
    
    mutate(
      training_time = training_time
    )
  
}


# ------------------------------------------------------------
# 3. EVALUATE ONE MODEL
# ------------------------------------------------------------

evaluate_ml_model <- function(
    trained_model,
    testing_data
) {
  
  predictions <- generate_model_predictions(
    trained_model,
    testing_data
  )
  
  performance <- calculate_metrics(
    predictions,
    trained_model$training_time
  )
  
  list(
    predictions = predictions,
    metrics = performance,
    model_name = trained_model$model_name
  )
  
}


# ------------------------------------------------------------
# 4. EVALUATE ALL MODELS
# ------------------------------------------------------------

evaluate_all_models <- function(
    trained_models,
    testing_data
) {
  
  evaluation_results <- list()
  
  for (name in names(trained_models)) {
    
    evaluation_results[[name]] <-
      evaluate_ml_model(
        trained_model = trained_models[[name]],
        testing_data = testing_data
      )
    
  }
  
  comparison_table <- bind_rows(
    
    lapply(
      evaluation_results,
      
      function(x) {
        
        x$metrics %>%
          
          mutate(
            model = x$model_name,
            .before = 1
          )
        
      }
      
    )
    
  ) %>%
    
    arrange(rmse)
  
  list(
    individual = evaluation_results,
    comparison = comparison_table
  )
  
}


# ------------------------------------------------------------
# 5. ACTUAL VS PREDICTED PLOT
# ------------------------------------------------------------

plot_actual_vs_predicted <- function(
    evaluation
) {
  
  ggplot(
    evaluation$predictions,
    aes(
      x = actual,
      y = predicted
    )
  ) +
    
    geom_point(alpha = 0.35) +
    
    geom_abline(
      slope = 1,
      intercept = 0,
      linetype = "dashed"
    ) +
    
    labs(
      title = paste(
        "Actual vs Predicted:",
        evaluation$model_name
      ),
      
      x = "Actual Bike Rentals",
      y = "Predicted Bike Rentals"
    ) +
    
    theme_minimal()
  
}


# ------------------------------------------------------------
# 6. RESIDUAL PLOT
# ------------------------------------------------------------

plot_residuals <- function(
    evaluation
) {
  
  ggplot(
    evaluation$predictions,
    aes(
      x = predicted,
      y = residual
    )
  ) +
    
    geom_point(alpha = 0.35) +
    
    geom_hline(
      yintercept = 0,
      linetype = "dashed"
    ) +
    
    labs(
      title = paste(
        "Residual Analysis:",
        evaluation$model_name
      ),
      
      x = "Predicted Bike Rentals",
      y = "Residuals"
    ) +
    
    theme_minimal()
  
}


# ------------------------------------------------------------
# 7. MODEL COMPARISON PLOT
# ------------------------------------------------------------

plot_model_comparison <- function(
    comparison_table,
    metric = "rmse"
) {
  
  if (!metric %in% c("rmse", "mae", "rsq")) {
    stop("Invalid evaluation metric.")
  }
  
  ggplot(
    comparison_table,
    
    aes(
      x = reorder(
        model,
        .data[[metric]]
      ),
      
      y = .data[[metric]]
    )
    
  ) +
    
    geom_col() +
    
    coord_flip() +
    
    labs(
      title = paste(
        "Model Comparison:",
        toupper(metric)
      ),
      
      x = "Machine Learning Algorithm",
      y = toupper(metric)
    ) +
    
    theme_minimal()
  
}
