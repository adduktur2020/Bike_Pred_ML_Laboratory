
# ============================================================
# FILE: R/model_training.R
# PURPOSE: Define and train ML algorithms
# ============================================================

library(tidymodels)
library(ranger)
library(xgboost)
library(kernlab)
library(rpart)
library(kknn)


# ------------------------------------------------------------
# 1. DEFAULT PARAMETER OPERATOR
# ------------------------------------------------------------

`%||%` <- function(x, y) {
  if (is.null(x)) y else x
}


# ------------------------------------------------------------
# 2. AVAILABLE ALGORITHMS
# ------------------------------------------------------------

get_available_models <- function() {
  
  c(
    "Mean Baseline",
    "Linear Regression",
    "Polynomial Regression",
    "K-Nearest Neighbours",
    "Decision Tree",
    "Random Forest",
    "Support Vector Regression",
    "XGBoost"
  )
  
}


# ------------------------------------------------------------
# 3. CREATE MODEL SPECIFICATION
# ------------------------------------------------------------

create_model_spec <- function(
    model_name,
    parameters = list()
) {
  
  model <- switch(
    
    model_name,
    
    "Linear Regression" = {
      
      linear_reg() %>%
        set_engine("lm") %>%
        set_mode("regression")
      
    },
    
    "Polynomial Regression" = {
      
      linear_reg() %>%
        set_engine("lm") %>%
        set_mode("regression")
      
    },
    
    "K-Nearest Neighbours" = {
      
      nearest_neighbor(
        neighbors = parameters$neighbors %||% 5,
        weight_func = "rectangular",
        dist_power = 2
      ) %>%
        set_engine("kknn") %>%
        set_mode("regression")
      
    },
    
    "Decision Tree" = {
      
      decision_tree(
        cost_complexity =
          parameters$cost_complexity %||% 0.01,
        
        tree_depth =
          parameters$tree_depth %||% 10,
        
        min_n =
          parameters$min_n %||% 10
        
      ) %>%
        set_engine("rpart") %>%
        set_mode("regression")
      
    },
    
    "Random Forest" = {
      
      rand_forest(
        trees = parameters$trees %||% 500,
        mtry = parameters$mtry %||% 5,
        min_n = parameters$min_n %||% 5
      ) %>%
        set_engine(
          "ranger",
          importance = "permutation"
        ) %>%
        set_mode("regression")
      
    },
    
    "Support Vector Regression" = {
      
      svm_rbf(
        cost = parameters$cost %||% 1,
        rbf_sigma = parameters$rbf_sigma %||% 0.1
      ) %>%
        set_engine("kernlab") %>%
        set_mode("regression")
      
    },
    
    "XGBoost" = {
      
      boost_tree(
        trees = parameters$trees %||% 500,
        
        tree_depth =
          parameters$tree_depth %||% 6,
        
        learn_rate =
          parameters$learn_rate %||% 0.05,
        
        min_n =
          parameters$min_n %||% 5,
        
        loss_reduction =
          parameters$loss_reduction %||% 0,
        
        sample_size =
          parameters$sample_size %||% 0.8
        
      ) %>%
        set_engine("xgboost") %>%
        set_mode("regression")
      
    },
    
    stop("Unknown model selected.")
    
  )
  
  model
  
}


# ------------------------------------------------------------
# 4. TRAIN SELECTED MODEL
# ------------------------------------------------------------

train_ml_model <- function(
    model_name,
    training_data,
    recipe,
    parameters = list()
) {
  
  start_time <- Sys.time()
  
  # Mean baseline
  if (model_name == "Mean Baseline") {
    
    return(
      list(
        model = NULL,
        baseline = mean(training_data$cnt),
        model_name = model_name,
        training_time = as.numeric(
          difftime(
            Sys.time(),
            start_time,
            units = "secs"
          )
        )
      )
    )
    
  }
  
  # Create algorithm specification
  model_spec <- create_model_spec(
    model_name,
    parameters
  )
  
  # Polynomial regression preprocessing
  model_recipe <- recipe
  
  if (model_name == "Polynomial Regression") {
    
    model_recipe <- model_recipe %>%
      
      step_poly(
        temp,
        degree = 2,
        options = list(raw = TRUE)
      )
    
  }
  
  # Construct workflow
  model_workflow <- workflow() %>%
    
    add_recipe(model_recipe) %>%
    
    add_model(model_spec)
  
  # Fit model
  fitted_model <- fit(
    model_workflow,
    data = training_data
  )
  
  training_time <- as.numeric(
    difftime(
      Sys.time(),
      start_time,
      units = "secs"
    )
  )
  
  list(
    model = fitted_model,
    baseline = NULL,
    model_name = model_name,
    training_time = training_time
  )
  
}


# ------------------------------------------------------------
# 5. TRAIN ALL MODELS
# ------------------------------------------------------------

train_all_models <- function(
    training_data,
    recipe
) {
  
  model_names <- get_available_models()
  
  trained_models <- list()
  
  for (name in model_names) {
    
    message("Training model: ", name)
    
    trained_models[[name]] <- train_ml_model(
      model_name = name,
      training_data = training_data,
      recipe = recipe
    )
    
  }
  
  trained_models
  
}
