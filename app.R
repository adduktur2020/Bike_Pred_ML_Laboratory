
# ============================================================
# FILE: app.R
# PURPOSE: R Machine Learning Laboratory
# ============================================================

library(shiny)
library(tidyverse)
library(tidymodels)
library(bslib)
library(DT)


# ------------------------------------------------------------
# 1. LOAD SCRIPTS
# ------------------------------------------------------------

source("R/data_preparation.R")
source("R/model_training.R")
source("R/model_evaluation.R")
source("R/model_prediction.R")


# ------------------------------------------------------------
# 2. PREPARE DATA
# ------------------------------------------------------------

bike <- prepare_bike_data(
  file_path = "data/hour.csv",
  training_proportion = 0.80
)

training_data <- bike$train
testing_data <- bike$test
bike_recipe <- bike$recipe


# ------------------------------------------------------------
# 3. USER INTERFACE
# ------------------------------------------------------------

ui <- fluidPage(
  
  theme = bs_theme(
    version = 5,
    bootswatch = "flatly",
    primary = "#2463A5"
  ),
  
  tags$head(
    tags$link(
      rel = "stylesheet",
      type = "text/css",
      href = "custom.css"
    )
  ),
  
  titlePanel(
    "R Machine Learning Laboratory"
  ),
  
  p(
    "Explore, train, evaluate, compare and use",
    "machine learning algorithms for prediction."
  ),
  
  navbarPage(
    
    title = "ML Laboratory",
    
    # ========================================================
    # TAB 1: OVERVIEW
    # ========================================================
    
    tabPanel(
      
      "Overview",
      
      br(),
      
      fluidRow(
        
        column(
          4,
          wellPanel(
            h4("Total observations"),
            h2(nrow(bike$cleaned))
          )
        ),
        
        column(
          4,
          wellPanel(
            h4("Training observations"),
            h2(nrow(training_data))
          )
        ),
        
        column(
          4,
          wellPanel(
            h4("Testing observations"),
            h2(nrow(testing_data))
          )
        )
        
      ),
      
      h3("About this application"),
      
      p(
        "This application uses machine learning algorithms",
        "to predict hourly bike rental demand using weather,",
        "seasonal and calendar information."
      ),
      
      h4("Available algorithms"),
      
      verbatimTextOutput("available_models"),
      
      h4("Dataset preview"),
      
      DTOutput("overview_table")
      
    ),
    
    
    # ========================================================
    # TAB 2: DATA EXPLORER
    # ========================================================
    
    tabPanel(
      
      "Data Explorer",
      
      br(),
      
      h3("Dataset exploration"),
      
      DTOutput("data_table"),
      
      hr(),
      
      h4("Distribution of bike rentals"),
      
      plotOutput("distribution_plot"),
      
      h4("Temperature and bike rentals"),
      
      plotOutput("temperature_plot")
      
    ),
    
    
    # ========================================================
    # TAB 3: MODEL TRAINING
    # ========================================================
    
    tabPanel(
      
      "Model Training",
      
      br(),
      
      sidebarLayout(
        
        sidebarPanel(
          
          h4("Select ML technique"),
          
          selectInput(
            "selected_model",
            "Algorithm:",
            choices = get_available_models(),
            selected = "Random Forest"
          ),
          
          hr(),
          
          h4("Algorithm parameters"),
          
          conditionalPanel(
            
            condition =
              "input.selected_model == 'Random Forest'",
            
            numericInput(
              "rf_trees",
              "Number of trees:",
              500, min = 50, max = 1000
            ),
            
            numericInput(
              "rf_mtry",
              "Predictors per split:",
              5, min = 1
            ),
            
            numericInput(
              "rf_min_n",
              "Minimum node size:",
              5, min = 2
            )
            
          ),
          
          conditionalPanel(
            
            condition =
              "input.selected_model == 'Decision Tree'",
            
            numericInput(
              "dt_depth",
              "Maximum tree depth:",
              10, min = 1, max = 30
            ),
            
            numericInput(
              "dt_min_n",
              "Minimum node size:",
              10, min = 2
            ),
            
            numericInput(
              "dt_cost",
              "Cost complexity:",
              0.01, min = 0
            )
            
          ),
          
          conditionalPanel(
            
            condition =
              "input.selected_model == 'K-Nearest Neighbours'",
            
            numericInput(
              "knn_neighbors",
              "Number of neighbours:",
              5, min = 1
            )
            
          ),
          
          conditionalPanel(
            
            condition =
              "input.selected_model == 'Support Vector Regression'",
            
            numericInput(
              "svr_cost",
              "Cost:",
              1, min = 0.001
            ),
            
            numericInput(
              "svr_sigma",
              "RBF sigma:",
              0.1, min = 0.0001
            )
            
          ),
          
          conditionalPanel(
            
            condition =
              "input.selected_model == 'XGBoost'",
            
            numericInput(
              "xgb_trees",
              "Number of trees:",
              500, min = 50
            ),
            
            numericInput(
              "xgb_depth",
              "Tree depth:",
              6, min = 1
            ),
            
            numericInput(
              "xgb_rate",
              "Learning rate:",
              0.05, min = 0.001
            )
            
          ),
          
          actionButton(
            "train_model",
            "Train Selected Model",
            class = "btn-primary"
          )
          
        ),
        
        mainPanel(
          
          h3("Training results"),
          
          verbatimTextOutput("training_status"),
          
          h4("Performance metrics"),
          
          tableOutput("model_metrics"),
          
          h4("Actual vs predicted"),
          
          plotOutput("actual_predicted_plot"),
          
          h4("Residual analysis"),
          
          plotOutput("residual_plot")
          
        )
        
      )
      
    ),
    
    
    # ========================================================
    # TAB 4: MODEL COMPARISON
    # ========================================================
    
    tabPanel(
      
      "Model Comparison",
      
      br(),
      
      h3("Compare machine learning algorithms"),
      
      p(
        "Train all algorithms using the same training",
        "and testing datasets."
      ),
      
      actionButton(
        "compare_models",
        "Train and Compare All Models",
        class = "btn-success"
      ),
      
      br(),
      br(),
      
      verbatimTextOutput("comparison_status"),
      
      h4("Model performance"),
      
      DTOutput("comparison_table"),
      
      selectInput(
        "comparison_metric",
        "Select metric:",
        choices = c(
          "RMSE" = "rmse",
          "MAE" = "mae",
          "R-squared" = "rsq"
        )
      ),
      
      plotOutput("comparison_plot")
      
    ),
    
    
    # ========================================================
    # TAB 5: TEST-SET PREDICTION
    # ========================================================
    
    tabPanel(
      
      "Test-set Prediction",
      
      br(),
      
      h3("Prediction using an existing observation"),
      
      p(
        "Select an observation from the held-out test dataset."
      ),
      
      selectInput(
        "test_model",
        "Select trained algorithm:",
        choices = get_available_models()
      ),
      
      sliderInput(
        "prediction_row",
        "Testing observation:",
        min = 1,
        max = nrow(testing_data),
        value = 1
      ),
      
      actionButton(
        "make_test_prediction",
        "Generate Prediction",
        class = "btn-primary"
      ),
      
      br(),
      br(),
      
      tableOutput("test_prediction_result")
      
    ),
    
    
    # ========================================================
    # TAB 6: MANUAL PREDICTION
    # ========================================================
    
    tabPanel(
      
      "Manual Prediction",
      
      br(),
      
      h3("Predict bike rental demand"),
      
      p(
        "Enter your own feature values, select an algorithm",
        "and generate a prediction."
      ),
      
      wellPanel(
        
        h4("Step 1: Select your machine learning algorithm"),
        
        selectInput(
          "manual_model",
          "Machine learning technique:",
          choices = get_available_models(),
          selected = "Random Forest"
        ),
        
        helpText(
          "The application will train the selected algorithm",
          "using the training dataset before generating your prediction.",
          "Default hyperparameters are used in this tab."
        )
        
      ),
      
      h4("Step 2: Enter feature values"),
      
      fluidRow(
        
        column(
          
          6,
          
          wellPanel(
            
            h4("Calendar information"),
            
            selectInput(
              "manual_season",
              "Season:",
              choices = c(
                "Spring" = "1",
                "Summer" = "2",
                "Autumn" = "3",
                "Winter" = "4"
              ),
              selected = "2"
            ),
            
            selectInput(
              "manual_year",
              "Year:",
              choices = c(
                "2011" = "0",
                "2012" = "1"
              )
            ),
            
            selectInput(
              "manual_month",
              "Month:",
              choices = setNames(
                as.character(1:12),
                month.name
              ),
              selected = "7"
            ),
            
            selectInput(
              "manual_hour",
              "Hour:",
              choices = setNames(
                as.character(0:23),
                sprintf("%02d:00", 0:23)
              ),
              selected = "17"
            ),
            
            selectInput(
              "manual_weekday",
              "Day of week:",
              choices = c(
                "Sunday" = "0",
                "Monday" = "1",
                "Tuesday" = "2",
                "Wednesday" = "3",
                "Thursday" = "4",
                "Friday" = "5",
                "Saturday" = "6"
              ),
              selected = "3"
            ),
            
            radioButtons(
              "manual_holiday",
              "Is it a holiday?",
              choices = c(
                "No" = "0",
                "Yes" = "1"
              ),
              inline = TRUE
            ),
            
            radioButtons(
              "manual_workingday",
              "Is it a working day?",
              choices = c(
                "No" = "0",
                "Yes" = "1"
              ),
              inline = TRUE
            )
            
          )
          
        ),
        
        column(
          
          6,
          
          wellPanel(
            
            h4("Weather information"),
            
            selectInput(
              "manual_weather",
              "Weather condition:",
              choices = c(
                "Clear / Few clouds" = "1",
                "Mist / Cloudy" = "2",
                "Light rain / Snow" = "3",
                "Heavy rain / Snow" = "4"
              ),
              selected = "1"
            ),
            
            sliderInput(
              "manual_temp",
              "Temperature (normalised):",
              min = 0,
              max = 1,
              value = 0.75,
              step = 0.01
            ),
            
            sliderInput(
              "manual_atemp",
              "Feels-like temperature (normalised):",
              min = 0,
              max = 1,
              value = 0.70,
              step = 0.01
            ),
            
            sliderInput(
              "manual_humidity",
              "Humidity (normalised):",
              min = 0,
              max = 1,
              value = 0.60,
              step = 0.01
            ),
            
            sliderInput(
              "manual_windspeed",
              "Windspeed (normalised):",
              min = 0,
              max = 1,
              value = 0.20,
              step = 0.01
            )
            
          )
          
        )
        
      ),
      
      hr(),
      
      h4("Step 3: Generate your prediction"),
      
      actionButton(
        "manual_predict",
        "Predict Bike Rentals",
        class = "btn-primary",
        icon = icon("calculator")
      ),
      
      br(),
      br(),
      
      verbatimTextOutput("manual_status"),
      
      wellPanel(
        
        h4("Prediction result"),
        
        h2(
          textOutput("manual_prediction")
        ),
        
        textOutput("manual_model_used"),
        
        textOutput("manual_training_time")
        
      ),
      
      hr(),
      
      h4("Step 4: Compare predictions across algorithms"),
      
      p(
        "Use the same manually entered feature values",
        "to compare the predictions generated by all algorithms."
      ),
      
      actionButton(
        "manual_compare",
        "Compare All Algorithms",
        class = "btn-success"
      ),
      
      br(),
      br(),
      
      DTOutput("manual_comparison_table"),
      
      plotOutput("manual_comparison_plot")
      
    )
    
  )
  
)


# ============================================================
# 4. SERVER
# ============================================================

server <- function(input, output, session) {
  
  # Reactive storage
  
  selected_model_result <- reactiveVal(NULL)
  
  selected_evaluation <- reactiveVal(NULL)
  
  all_models_result <- reactiveVal(NULL)
  
  all_evaluations <- reactiveVal(NULL)
  
  manual_result <- reactiveVal(NULL)
  
  manual_comparison <- reactiveVal(NULL)
  
  
  # ----------------------------------------------------------
  # OVERVIEW
  # ----------------------------------------------------------
  
  output$available_models <- renderPrint({
    get_available_models()
  })
  
  
  output$overview_table <- renderDT({
    
    datatable(
      head(bike$cleaned, 10),
      options = list(
        scrollX = TRUE,
        pageLength = 5
      )
    )
    
  })
  
  
  # ----------------------------------------------------------
  # DATA EXPLORER
  # ----------------------------------------------------------
  
  output$data_table <- renderDT({
    
    datatable(
      bike$cleaned,
      options = list(
        scrollX = TRUE,
        pageLength = 10
      )
    )
    
  })
  
  
  output$distribution_plot <- renderPlot({
    
    ggplot(
      bike$cleaned,
      aes(x = cnt)
    ) +
      
      geom_histogram(bins = 40) +
      
      labs(
        title = "Distribution of Bike Rentals",
        x = "Bike Rentals",
        y = "Frequency"
      ) +
      
      theme_minimal()
    
  })
  
  
  output$temperature_plot <- renderPlot({
    
    ggplot(
      bike$cleaned,
      aes(x = temp, y = cnt)
    ) +
      
      geom_point(alpha = 0.3) +
      
      geom_smooth(method = "loess") +
      
      labs(
        title = "Temperature vs Bike Rentals",
        x = "Normalised Temperature",
        y = "Bike Rentals"
      ) +
      
      theme_minimal()
    
  })
  
  
  # ----------------------------------------------------------
  # MODEL TRAINING
  # ----------------------------------------------------------
  
  observeEvent(input$train_model, {
    
    tryCatch({
      
      parameters <- switch(
        
        input$selected_model,
        
        "Random Forest" = list(
          trees = input$rf_trees,
          mtry = input$rf_mtry,
          min_n = input$rf_min_n
        ),
        
        "Decision Tree" = list(
          tree_depth = input$dt_depth,
          min_n = input$dt_min_n,
          cost_complexity = input$dt_cost
        ),
        
        "K-Nearest Neighbours" = list(
          neighbors = input$knn_neighbors
        ),
        
        "Support Vector Regression" = list(
          cost = input$svr_cost,
          rbf_sigma = input$svr_sigma
        ),
        
        "XGBoost" = list(
          trees = input$xgb_trees,
          tree_depth = input$xgb_depth,
          learn_rate = input$xgb_rate
        ),
        
        list()
        
      )
      
      trained <- withProgress(
        
        message = "Training selected model",
        
        value = 0.5,
        
        train_ml_model(
          model_name = input$selected_model,
          training_data = training_data,
          recipe = bike_recipe,
          parameters = parameters
        )
        
      )
      
      evaluated <- evaluate_ml_model(
        trained,
        testing_data
      )
      
      selected_model_result(trained)
      
      selected_evaluation(evaluated)
      
    }, error = function(e) {
      
      showNotification(
        paste("Training error:", e$message),
        type = "error",
        duration = NULL
      )
      
    })
    
  })
  
  
  output$training_status <- renderPrint({
    
    req(selected_model_result())
    
    paste(
      "Trained:",
      selected_model_result()$model_name
    )
    
  })
  
  
  output$model_metrics <- renderTable({
    
    req(selected_evaluation())
    
    selected_evaluation()$metrics
    
  })
  
  
  output$actual_predicted_plot <- renderPlot({
    
    req(selected_evaluation())
    
    plot_actual_vs_predicted(
      selected_evaluation()
    )
    
  })
  
  
  output$residual_plot <- renderPlot({
    
    req(selected_evaluation())
    
    plot_residuals(
      selected_evaluation()
    )
    
  })
  
  
  # ----------------------------------------------------------
  # MODEL COMPARISON
  # ----------------------------------------------------------
  
  observeEvent(input$compare_models, {
    
    tryCatch({
      
      trained <- withProgress(
        
        message = "Training all models",
        
        train_all_models(
          training_data,
          bike_recipe
        )
        
      )
      
      evaluated <- evaluate_all_models(
        trained,
        testing_data
      )
      
      all_models_result(trained)
      
      all_evaluations(evaluated)
      
    }, error = function(e) {
      
      showNotification(
        paste("Comparison error:", e$message),
        type = "error",
        duration = NULL
      )
      
    })
    
  })
  
  
  output$comparison_status <- renderPrint({
    
    req(all_evaluations())
    
    paste(
      "Successfully evaluated",
      nrow(all_evaluations()$comparison),
      "models."
    )
    
  })
  
  
  output$comparison_table <- renderDT({
    
    req(all_evaluations())
    
    datatable(
      all_evaluations()$comparison,
      rownames = FALSE,
      options = list(
        pageLength = 10,
        scrollX = TRUE
      )
    )
    
  })
  
  
  output$comparison_plot <- renderPlot({
    
    req(all_evaluations())
    
    plot_model_comparison(
      all_evaluations()$comparison,
      metric = input$comparison_metric
    )
    
  })
  
  
  # ----------------------------------------------------------
  # TEST-SET PREDICTION
  # ----------------------------------------------------------
  
  observeEvent(input$make_test_prediction, {
    
    tryCatch({
      
      model <- NULL
      
      # Reuse the selected trained model if available
      if (
        !is.null(selected_model_result()) &&
        identical(
          selected_model_result()$model_name,
          input$test_model
        )
      ) {
        
        model <- selected_model_result()
        
      } else if (!is.null(all_models_result())) {
        
        model <- all_models_result()[[input$test_model]]
        
      } else {
        
        model <- train_ml_model(
          input$test_model,
          training_data,
          bike_recipe
        )
        
      }
      
      row_number <- input$prediction_row
      
      new_observation <- testing_data[
        row_number,
        ,
        drop = FALSE
      ]
      
      prediction <- predict_bike_demand(
        model,
        new_observation %>%
          select(-cnt)
      )
      
      output$test_prediction_result <- renderTable({
        
        tibble(
          Algorithm = input$test_model,
          Actual = new_observation$cnt,
          Predicted = prediction$predicted_bike_rentals,
          Absolute_Error = abs(
            new_observation$cnt -
              prediction$predicted_bike_rentals
          )
        )
        
      })
      
    }, error = function(e) {
      
      showNotification(
        paste("Prediction error:", e$message),
        type = "error"
      )
      
    })
    
  })
  
  
  # ==========================================================
  # MANUAL PREDICTION
  # ==========================================================
  
  # ----------------------------------------------------------
  # A. COLLECT MANUAL INPUTS
  # ----------------------------------------------------------
  
  manual_input <- reactive({
    
    prepare_manual_input(
      
      temperature = input$manual_temp,
      
      apparent_temperature = input$manual_atemp,
      
      humidity = input$manual_humidity,
      
      windspeed = input$manual_windspeed,
      
      season = input$manual_season,
      
      year = input$manual_year,
      
      month = input$manual_month,
      
      hour = input$manual_hour,
      
      holiday = input$manual_holiday,
      
      weekday = input$manual_weekday,
      
      workingday = input$manual_workingday,
      
      weather = input$manual_weather,
      
      training_data = training_data
      
    )
    
  })
  
  
  # ----------------------------------------------------------
  # B. TRAIN SELECTED MODEL AND PREDICT
  # ----------------------------------------------------------
  
  observeEvent(input$manual_predict, {
    
    tryCatch({
      
      new_observation <- manual_input()
      
      # Train the selected algorithm using default parameters
      
      trained <- withProgress(
        
        message = "Training selected algorithm",
        
        value = 0.5,
        
        train_ml_model(
          
          model_name = input$manual_model,
          
          training_data = training_data,
          
          recipe = bike_recipe
          
        )
        
      )
      
      # Generate prediction
      
      prediction <- predict_bike_demand(
        
        trained_model = trained,
        
        new_data = new_observation
        
      )
      
      manual_result(
        
        list(
          model = trained,
          prediction = prediction,
          input = new_observation
        )
        
      )
      
    }, error = function(e) {
      
      manual_result(NULL)
      
      showNotification(
        paste("Manual prediction error:", e$message),
        type = "error",
        duration = NULL
      )
      
    })
    
  })
  
  
  # ----------------------------------------------------------
  # C. DISPLAY MANUAL PREDICTION
  # ----------------------------------------------------------
  
  output$manual_prediction <- renderText({
    
    req(manual_result())
    
    paste(
      round(
        manual_result()$prediction$
          predicted_bike_rentals,
        0
      ),
      "bikes per hour"
    )
    
  })
  
  
  output$manual_model_used <- renderText({
    
    req(manual_result())
    
    paste(
      "Algorithm:",
      manual_result()$model$model_name
    )
    
  })
  
  
  output$manual_training_time <- renderText({
    
    req(manual_result())
    
    paste(
      "Training time:",
      round(
        manual_result()$model$training_time,
        3
      ),
      "seconds"
    )
    
  })
  
  
  output$manual_status <- renderPrint({
    
    req(manual_result())
    
    "Prediction generated successfully."
    
  })
  
  
  # ----------------------------------------------------------
  # D. COMPARE ALL ALGORITHMS ON MANUAL INPUT
  # ----------------------------------------------------------
  
  observeEvent(input$manual_compare, {
    
    tryCatch({
      
      new_observation <- manual_input()
      
      # Train all algorithms
      
      trained_models <- withProgress(
        
        message = "Training all algorithms",
        
        train_all_models(
          training_data,
          bike_recipe
        )
        
      )
      
      # Predict using all algorithms
      
      comparison <- predict_with_all_models(
        trained_models = trained_models,
        new_data = new_observation
      )
      
      manual_comparison(comparison)
      
    }, error = function(e) {
      
      manual_comparison(NULL)
      
      showNotification(
        paste("Comparison error:", e$message),
        type = "error",
        duration = NULL
      )
      
    })
    
  })
  
  
  # ----------------------------------------------------------
  # E. DISPLAY COMPARISON TABLE
  # ----------------------------------------------------------
  
  output$manual_comparison_table <- renderDT({
    
    req(manual_comparison())
    
    datatable(
      manual_comparison() %>%
        
        mutate(
          predicted_bike_rentals = round(
            predicted_bike_rentals,
            2
          )
        ),
      
      rownames = FALSE,
      
      options = list(
        pageLength = 10
      )
      
    )
    
  })
  
  
  # ----------------------------------------------------------
  # F. DISPLAY COMPARISON GRAPH
  # ----------------------------------------------------------
  
  output$manual_comparison_plot <- renderPlot({
    
    req(manual_comparison())
    
    ggplot(
      
      manual_comparison(),
      
      aes(
        x = reorder(
          model,
          predicted_bike_rentals
        ),
        
        y = predicted_bike_rentals
      )
      
    ) +
      
      geom_col() +
      
      coord_flip() +
      
      labs(
        
        title = "Predicted Bike Rentals by Algorithm",
        
        x = "Machine Learning Algorithm",
        
        y = "Predicted Rentals per Hour"
        
      ) +
      
      theme_minimal()
    
  })
  
}


# ============================================================
# 5. RUN APPLICATION
# ============================================================

shinyApp(
  ui = ui,
  server = server
)
