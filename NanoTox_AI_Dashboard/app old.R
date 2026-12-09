# NanoTox AI — R Shiny dashboard starter
# Run from this folder with: shiny::runApp()

required_packages <- c(
  "shiny",
  "bslib",
  "ggplot2",
  "DT",
  "scales",
  "readxl",
  "recipes",
  "xgboost"
)
missing_packages <- required_packages[
  !vapply(required_packages, requireNamespace, logical(1), quietly = TRUE)
]
if (length(missing_packages) > 0) {
  stop(
    "Please install these packages first: ",
    paste(missing_packages, collapse = ", "),
    "\nRun: install.packages(c(",
    paste(sprintf('"%s"', missing_packages), collapse = ", "),
    "))"
  )
}

library(shiny)
library(bslib)
library(ggplot2)
library(DT)
library(scales)
library(recipes)
library(xgboost)
library(readxl)

# Load nanoparticle toxicity dataset
# ---- Project paths ----

app_dir <- normalizePath(
  getwd(),
  winslash = "/",
  mustWork = TRUE
)

dataset_path <- file.path(
  app_dir,
  "Dataset",
  "Metal_Oxide_cytotoxicity.xlsx"
)

model_path <- file.path(
  app_dir,
  "models",
  "nanotox_xgb_a3_no_adasyn.rds"
)

# ---- Load dataset ----

if (!file.exists(dataset_path)) {
  stop("Dataset file not found: ", dataset_path)
}

dataset <- readxl::read_excel(dataset_path)

# ---- Load verified XGBoost model bundle ----

if (!file.exists(model_path)) {
  stop("Saved XGBoost model not found: ", model_path)
}

model_bundle <- readRDS(model_path)

# Verify essential model components

required_bundle_fields <- c(
  "model",
  "preprocessor",
  "raw_features",
  "model_features",
  "categorical_input_metadata",
  "numeric_input_metadata",
  "classification_threshold"
)

if (!all(required_bundle_fields %in% names(model_bundle))) {
  stop("The saved model bundle is missing required components.")
}

if (!inherits(model_bundle$model, "xgb.Booster")) {
  stop("The saved model is not an XGBoost Booster.")
}

cat("NanoTox AI model loaded successfully.\n")
# ---- Load saved test-set evaluation results ----

evaluation_path <- file.path(
  app_dir,
  "models",
  "nanotox_a3_test_evaluation.rds"
)

if (!file.exists(evaluation_path)) {
  stop("Saved test evaluation file not found: ", evaluation_path)
}

evaluation_bundle <- readRDS(evaluation_path)

evaluation_required_fields <- c(
  "confusion_matrix",
  "roc",
  "pr",
  "roc_auc",
  "pr_auc"
)

if (!all(evaluation_required_fields %in% names(evaluation_bundle))) {
  stop("The saved evaluation artifact is missing required fields.")
}

if (is.null(evaluation_bundle$pr$curve) ||
    ncol(evaluation_bundle$pr$curve) != 3) {
  stop("The saved precision-recall curve has an unexpected structure.")
}

cat("Test evaluation results loaded successfully.\n")

# Basic dataset information
total_observations <- nrow(dataset)
total_features <- ncol(dataset)
print(dim(dataset))
print(head(dataset))
print(names(dataset))
# ---- Dataset Summary ----
toxic_count <- sum(dataset$Toxicity == "Toxic", na.rm = TRUE)
nontoxic_count <- sum(dataset$Toxicity == "Nontoxic", na.rm = TRUE)

toxic_percentage <- toxic_count / total_observations * 100
nontoxic_percentage <- nontoxic_count / total_observations * 100

print(toxic_count)
print(nontoxic_count)
print(toxic_percentage)
print(nontoxic_percentage)

# ---- Theme ----
nano_theme <- bs_theme(
  version = 5,
  bg = "#F4F7F4",
  fg = "#20352A",
  primary = "#286344",
  secondary = "#6E8B78",
  success = "#2F855A",
  base_font = "Arial",
  heading_font = "Arial"
)

# ---- Reference results from the completed A3 test-set comparison ----
model_results <- data.frame(
  Model = c(
    "SVM (ADASYN)", "SVM (No ADASYN)",
    "KNN (ADASYN)", "KNN (No ADASYN)",
    "Random Forest (ADASYN)", "Random Forest (No ADASYN)",
    "XGBoost (No ADASYN)", "XGBoost (ADASYN)"
  ),
  Accuracy = c(0.9530, 0.9664, 0.7248, 0.8926, 0.9597, 0.9732, 0.9799, 0.9664),
  Sensitivity = c(1.0000, 0.8750, 1.0000, 0.0000, 1.0000, 0.9375, 1.0000, 1.0000),
  Specificity = c(0.9474, 0.9774, 0.6917, 1.0000, 0.9549, 0.9774, 0.9774, 0.9624),
  Precision = c(0.6957, 0.8235, 0.2807, NA, 0.7273, 0.8333, 0.8421, 0.7619),
  F1_Score = c(0.8205, 0.8485, 0.4384, NA, 0.8421, 0.8824, 0.9143, 0.8649),
  Balanced_Accuracy = c(0.9737, 0.9262, 0.8459, 0.5000, 0.9774, 0.9575, 0.9887, 0.9812),
  ROC_AUC = c(0.9958, 0.9859, 0.9589, 0.9572, 0.9991, 0.9977, 0.9981, 0.9986),
  PR_AUC = c(0.9730, 0.8978, 0.7612, 0.6509, 0.9929, 0.9848, 0.9858, 0.9899),
  check.names = FALSE
)

shap_preview <- data.frame(
  Feature = c(
    "Exposure_Dose",
    "Al force vector length (shell)",
    "peng_avg_shell",
    "O tangential component (core)",
    "Assay_LDH"
  ),
  Mean_Absolute_SHAP = c(1.22796080, 0.88104877, 0.53380456, 0.51604703, 0.45311962)
)

# ---- Reusable UI helpers ----
metric_card <- function(label, value, note = NULL) {
  div(
    class = "metric-card",
    div(class = "metric-label", label),
    div(class = "metric-value", value),
    if (!is.null(note)) div(class = "metric-note", note)
  )
}

section_header <- function(title, subtitle = NULL) {
  tagList(
    h2(class = "section-title", title),
    if (!is.null(subtitle)) p(class = "section-subtitle", subtitle)
  )
}

# ---- UI ----
ui <- page_fluid(
  theme = nano_theme,
  tags$head(
    tags$style(HTML("
      :root {
        --nt-forest: #153f30;
        --nt-green: #287653;
        --nt-mint: #e9f3ed;
        --nt-ink: #20352b;
        --nt-muted: #718078;
        --nt-line: #e2ebe5;
      }
      body {
        background: linear-gradient(135deg, #f3f7f4 0%, #edf4ef 55%, #f7f9f7 100%);
        color: var(--nt-ink);
        font-family: Arial, sans-serif;
      }
      .top-banner {
        position: relative; overflow: hidden;
        background: linear-gradient(115deg, #123729 0%, #1d5a40 58%, #2d8058 100%);
        color: white; padding: 30px 34px; border-radius: 22px;
        margin: 10px 0 24px 0; min-height: 132px;
        box-shadow: 0 14px 34px rgba(18,55,41,.16);
      }
      .top-banner:after {
        content: ''; position: absolute; width: 270px; height: 270px;
        border: 1px solid rgba(255,255,255,.13); border-radius: 50%;
        right: 7%; top: -155px;
        box-shadow: 0 0 0 28px rgba(255,255,255,.035),
                    0 0 0 58px rgba(255,255,255,.025);
      }
      .brand-title { font-size: 30px; letter-spacing: -.7px; font-weight: 800; margin: 0; }
      .brand-subtitle { color: #d9ebe0; margin: 8px 0 0 2px; font-size: 15px; }
      .sidebar {
        background: #f7faf8; border-right: 1px solid var(--nt-line);
      }
      .sidebar-card {
        background: white; border: 1px solid var(--nt-line);
        border-radius: 18px; padding: 18px; margin-bottom: 16px;
        box-shadow: 0 5px 18px rgba(27,61,43,.045);
      }
      .sidebar-card h4, .sidebar-card h5 { color: var(--nt-forest); font-weight: 750; }
      .metric-card {
        position: relative; overflow: hidden;
        background: white; border: 1px solid var(--nt-line); border-radius: 18px;
        padding: 20px 21px; min-height: 128px;
        box-shadow: 0 7px 22px rgba(26,60,42,.055);
        transition: transform .18s ease, box-shadow .18s ease;
        margin-bottom: 16px;
      }
      .metric-card:hover {
        transform: translateY(-3px);
        box-shadow: 0 12px 28px rgba(26,60,42,.10);
      }
      .metric-card:before {
        content: ''; position: absolute; left: 0; top: 0; bottom: 0;
        width: 4px; background: linear-gradient(#3a9568, #1b5b40);
      }
      .metric-label { color: var(--nt-muted); font-size: 12px; font-weight: 700; letter-spacing: .35px; text-transform: uppercase; }
      .metric-value { color: var(--nt-forest); font-size: 31px; font-weight: 800; margin-top: 9px; letter-spacing: -.7px; }
      .metric-note { color: #87948c; font-size: 11px; margin-top: 3px; }
      .panel-card {
        background: rgba(255,255,255,.96); border: 1px solid var(--nt-line);
        border-radius: 20px; padding: 23px 24px; margin-bottom: 18px;
        box-shadow: 0 7px 24px rgba(26,60,42,.045);
      }
      .panel-card h4 { color: var(--nt-forest); font-size: 19px; font-weight: 750; margin-bottom: 16px; }
      .section-title { font-size: 28px; letter-spacing: -.55px; font-weight: 800; color: var(--nt-forest); margin: 3px 0 6px; }
      .section-subtitle { color: var(--nt-muted); margin-bottom: 23px; font-size: 14px; }
      .small-note { color: var(--nt-muted); font-size: 12px; line-height: 1.55; }
      .result-placeholder {
        background: linear-gradient(135deg, #eff7f1, #e5f1e9);
        border: 1px dashed #9bbba5; padding: 30px;
        border-radius: 16px; text-align: center; color: #365d45;
      }
      .sidebar .form-group { margin-bottom: 8px; }
      .nav-choice label, .sidebar label { font-weight: 600; }
      .sidebar .shiny-options-group label { padding: 7px 9px; border-radius: 9px; }
      .sidebar .shiny-options-group label:hover { background: #eef6f0; }
      .disclaimer {
        background: #fff9eb; border: 1px solid #f0e4c6; color: #755d2a;
        border-radius: 13px; padding: 13px 16px; font-size: 12px; margin-top: 18px;
      }
      table.dataTable { border-collapse: separate !important; border-spacing: 0; }
      table.dataTable thead th {
        background: #eaf3ed !important; color: #294b37 !important;
        border-bottom: 1px solid #dce8df !important; padding: 13px 10px !important;
      }
      table.dataTable tbody td { padding: 11px 10px !important; }
      table.dataTable tbody tr:hover { background: #f0f7f2 !important; }
      .dataTables_wrapper .dataTables_paginate .paginate_button.current {
        background: #236746 !important; color: white !important;
        border: 1px solid #236746 !important; border-radius: 8px;
      }
      .btn-primary { background: #236746; border-color: #236746; }
      .btn-primary:hover { background: #174b33; border-color: #174b33; }
      .form-control, .selectize-input { border-radius: 10px !important; border-color: #d9e5dc !important; }
      a { color: #236746; }
      @media (max-width: 768px) {
        .top-banner { padding: 23px; border-radius: 16px; }
        .brand-title { font-size: 25px; }
        .panel-card { padding: 17px; border-radius: 16px; }
        .section-title { font-size: 24px; }
      }
    "))
  ),
  div(
    class = "top-banner",
    div(class = "brand-title", span(icon("atom")), "  NanoTox AI"),
    p(class = "brand-subtitle", "Explainable nanoparticle toxicity prediction  •  Research dashboard")
  ),
  layout_sidebar(
    sidebar = sidebar(
      width = 265,
      div(class = "sidebar-card",
          h4("Navigation"),
          radioButtons(
            "active_page", NULL,
            choices = c(
              "Overview" = "overview",
              "Toxicity Prediction" = "prediction",
              "Explainable AI (SHAP)" = "shap",
              "Model Comparison" = "models",
              "Dataset Information" = "dataset"
            ),
            selected = "overview"
          )
      ),
      div(class = "sidebar-card",
          h5("Selected model"),
          tags$strong("XGBoost — A3, no ADASYN"),
          p(class = "small-note", "Current preferred model based on the completed test-set comparison.")
      ),
      p(class = "small-note", "Research prototype • R Shiny")
    ),
    div(
      uiOutput("page_content"),
      div(class = "disclaimer",
          strong("Research-use notice: "),
          "Predictions are model estimates from the available dataset. They are not experimental confirmation, medical advice, or a validated safety assessment."
      )
    )
  )
)

# ---- Server ----
server <- function(input, output, session) {
  # ==========================================
# PREDICTION INPUT FORM
# ==========================================

output$prediction_form <- renderUI({

  numeric_metadata <- model_bundle$numeric_input_metadata

  categorical_metadata <- model_bundle$categorical_input_metadata

  # Categorical input fields

  categorical_inputs <- fluidRow(

    column(
      6,

      selectInput(
        "Cell_Name",
        "Cell name",
        choices = categorical_metadata$Cell_Name,
        selected = categorical_metadata$Cell_Name[1]
      )
    ),

    column(
      6,

      selectInput(
        "Assay",
        "Assay",
        choices = categorical_metadata$Assay,
        selected = categorical_metadata$Assay[1]
      )
    )
  )

  # Split the 13 numeric inputs into two columns

  numeric_groups <- split(
    seq_len(nrow(numeric_metadata)),
    ceiling(seq_len(nrow(numeric_metadata)) / 2)
  )

  numeric_rows <- lapply(numeric_groups, function(indices) {

    columns <- lapply(indices, function(i) {

      feature <- numeric_metadata$Feature[i]

      feature_id <- paste0("numeric_", i)

      column(
        6,

        numericInput(
          inputId = feature_id,
          label = feature,
          value = numeric_metadata$Median[i],
          step = "any"
        ),

        div(
          class = "small-note",

          paste0(
            "Training range: ",
            format(
              numeric_metadata$Minimum[i],
              scientific = TRUE,
              digits = 4
            ),
            " to ",
            format(
              numeric_metadata$Maximum[i],
              scientific = TRUE,
              digits = 4
            )
          )
        )
      )
    })

    do.call(fluidRow, columns)
  })

  tagList(

    categorical_inputs,

    h4("Numeric nanoparticle features"),

    numeric_rows
  )
})


# ==========================================
# RESET PREDICTION INPUTS
# ==========================================

observeEvent(input$reset_prediction, {

  metadata <- model_bundle$numeric_input_metadata

  for (i in seq_len(nrow(metadata))) {

    updateNumericInput(
      session,
      inputId = paste0("numeric_", i),
      value = metadata$Median[i]
    )
  }

  updateSelectInput(
    session,
    "Cell_Name",
    selected = model_bundle$categorical_input_metadata$Cell_Name[1]
  )

  updateSelectInput(
    session,
    "Assay",
    selected = model_bundle$categorical_input_metadata$Assay[1]
  )

})


# ==========================================
# GENERATE XGBOOST PREDICTION
# ==========================================

prediction_result <- eventReactive(
  input$predict_button,
  {

    metadata <- model_bundle$numeric_input_metadata

    # Collect numeric inputs

    numeric_values <- vapply(
      seq_len(nrow(metadata)),

      function(i) {

        value <- input[[paste0("numeric_", i)]]

        if (is.null(value)) {
          return(NA_real_)
        }

        as.numeric(value)
      },

      numeric(1)
    )

    # Validate numeric inputs

    validate(
      need(
        all(is.finite(numeric_values)),
        "Please provide valid values for all numeric features."
      )
    )

    validate(
      need(
        !is.null(input$Cell_Name) &&
          !is.null(input$Assay),
        "Please select both Cell Name and Assay."
      )
    )

    # Create input data using exact training feature names

    raw_input <- setNames(
      vector("list", length(model_bundle$raw_features)),
      model_bundle$raw_features
    )

    # Insert numeric variables

    for (i in seq_len(nrow(metadata))) {

      feature <- metadata$Feature[i]

      raw_input[[feature]] <- numeric_values[i]
    }

    # Insert categorical variables with training levels

    raw_input[["Cell_Name"]] <- factor(
      input$Cell_Name,
      levels = model_bundle$categorical_input_metadata$Cell_Name
    )

    raw_input[["Assay"]] <- factor(
      input$Assay,
      levels = model_bundle$categorical_input_metadata$Assay
    )

    # Convert to data frame without changing feature names

    new_data <- as.data.frame(
      raw_input,
      check.names = FALSE
    )

    # Verify original feature order

    validate(
      need(
        identical(
          names(new_data),
          model_bundle$raw_features
        ),
        "Input feature order does not match the trained model."
      )
    )

    # Apply saved training-time preprocessing

    processed_input <- recipes::bake(
      model_bundle$preprocessor,
      new_data = new_data,
      recipes::all_predictors()
    )

    processed_input <- as.data.frame(processed_input)

    # Verify encoded feature order

    validate(
      need(
        identical(
          names(processed_input),
          model_bundle$model_features
        ),
        "Processed features do not match the trained model."
      )
    )

    # Prepare model matrix

    model_matrix <- as.matrix(
      processed_input[
        ,
        model_bundle$model_features,
        drop = FALSE
      ]
    )

    # Generate probability of Toxic class (class 1)

    toxic_probability <- as.numeric(
      predict(
        model_bundle$model,
        model_matrix
      )
    )

    # Check prediction output

    validate(
      need(
        length(toxic_probability) == 1 &&
          is.finite(toxic_probability) &&
          toxic_probability >= 0 &&
          toxic_probability <= 1,
        "The model returned an invalid prediction probability."
      )
    )

    # Apply training experiment threshold

    predicted_class <- if (
      toxic_probability >= model_bundle$classification_threshold
    ) {
      "Toxic"
    } else {
      "Nontoxic"
    }

    # Check for inputs outside their training ranges

    outside_range <- (
      numeric_values < metadata$Minimum |
        numeric_values > metadata$Maximum
    )

    outside_features <- metadata$Feature[outside_range]

# ==========================================
# INDIVIDUAL SHAP CONTRIBUTIONS
# ==========================================

individual_shap <- predict(
  model_bundle$model,
  newdata = model_matrix,
  predcontrib = TRUE
)

shap_names <- colnames(individual_shap)

# Identify the SHAP bias (base value) column
bias_idx <- grep(
  "BIAS|BiasTerm|Intercept",
  shap_names,
  ignore.case = TRUE
)

if (length(bias_idx) != 1) {
  stop("Could not identify the SHAP bias column.")
}

# Extract the 15 feature contributions
feature_idx <- setdiff(
  seq_along(shap_names),
  bias_idx
)

shap_feature_names <- shap_names[feature_idx]

# Confirm feature order
if (!identical(
  shap_feature_names,
  model_bundle$model_features
)) {
  stop("SHAP feature order does not match the trained model.")
}

shap_feature_values <- as.numeric(
  individual_shap[1, feature_idx, drop = TRUE]
)

bias_value <- as.numeric(
  individual_shap[1, bias_idx]
)

# Verify SHAP additivity
raw_output <- as.numeric(
  predict(
    model_bundle$model,
    newdata = model_matrix,
    outputmargin = TRUE
  )
)

shap_additivity_error <- abs(
  sum(shap_feature_values) +
    bias_value -
    raw_output[1]
)

# Build individual explanation table
shap_contributions <- data.frame(
  Feature = shap_feature_names,
  SHAP_Contribution = shap_feature_values,
  Direction = ifelse(
    shap_feature_values >= 0,
    "Toward Toxic",
    "Toward Nontoxic"
  )
)


    # Return prediction information

    list(

      predicted_class = predicted_class,

      toxic_probability = toxic_probability,

      nontoxic_probability = 1 - toxic_probability,

      outside_features = outside_features,

      threshold = model_bundle$classification_threshold,

      shap_contributions = shap_contributions,

shap_bias = bias_value,

raw_output = raw_output[1],

shap_additivity_error = shap_additivity_error
    )

  },

  ignoreInit = TRUE
)



# ==========================================
# DISPLAY PREDICTION AND INDIVIDUAL SHAP
# ==========================================

output$prediction_result <- renderUI({

  result <- prediction_result()
  req(result)

  class_color <- if (
    result$predicted_class == "Toxic"
  ) {
    "#B4533C"
  } else {
    "#287653"
  }

  tagList(

    # ======================================
    # 1. PREDICTION RESULT PANEL
    # ======================================

    div(
      class = "panel-card",

      h4("Prediction result"),

      div(
        style = paste0(
          "padding:22px; border-radius:15px;",
          "background:#F2F7F3;",
          "border-left:5px solid ",
          class_color,
          ";"
        ),

        div(
          class = "metric-label",
          "Predicted toxicity class"
        ),

        div(
          style = paste0(
            "font-size:32px; font-weight:800;",
            "color:",
            class_color,
            "; margin-top:8px;"
          ),
          result$predicted_class
        )
      ),

      br(),

      h4("Model-estimated probabilities"),

      p(
        paste0(
          "Toxic: ",
          sprintf("%.2f%%", result$toxic_probability * 100)
        )
      ),

      div(
        style = paste0(
          "height:12px;",
          "background:#E5ECE7;",
          "border-radius:20px;",
          "overflow:hidden;"
        ),

        div(
          style = paste0(
            "height:12px;",
            "width:",
            result$toxic_probability * 100,
            "%;",
            "background:#B4533C;",
            "border-radius:20px;"
          )
        )
      ),

      br(),

      p(
        paste0(
          "Nontoxic: ",
          sprintf("%.2f%%", result$nontoxic_probability * 100)
        )
      ),

      p(
        class = "small-note",
        paste0(
          "Classification threshold: ",
          result$threshold
        )
      ),

      if (length(result$outside_features) > 0) {
        div(
          class = "disclaimer",
          strong("Input range warning: "),
          paste(
            "The following inputs fall outside their",
            "training-data ranges:",
            paste(result$outside_features, collapse = ", "),
            ". Predictions may involve extrapolation."
          )
        )
      } else {
        NULL
      }
    ),

    # ======================================
    # 2. INDIVIDUAL SHAP EXPLANATION PANEL
    # ======================================

    div(
      class = "panel-card",

      h4("Why did the model make this prediction?"),

      p(
        class = "small-note",
        "The following features show how individual inputs contributed to this specific XGBoost prediction."
      ),

      plotOutput(
        "individual_shap_plot",
        height = "430px"
      ),

      h4("Feature contribution details"),

      DTOutput("individual_shap_table"),

      p(
        class = "small-note",
        paste(
          "Positive contributions push the model output towards Toxic;",
          "negative contributions push it towards Nontoxic.",
          "Contributions are measured in raw model (log-odds) space."
        )
      )
    )

  )
})

# ==========================================
# INDIVIDUAL SHAP CONTRIBUTION BAR PLOT
# ==========================================

output$individual_shap_plot <- renderPlot({

  result <- prediction_result()
  req(result)

  shap_data <- result$shap_contributions

  validate(
    need(
      !is.null(shap_data) && nrow(shap_data) > 0,
      "Individual SHAP contributions are unavailable."
    )
  )

  # Rank features by absolute SHAP contribution

  shap_data <- shap_data[
    order(
      abs(shap_data$SHAP_Contribution),
      decreasing = TRUE
    ),
    ,
    drop = FALSE
  ]

  # Display the top 10 features

  shap_data <- head(shap_data, 10)

  ggplot(
    shap_data,
    aes(
      x = reorder(Feature, SHAP_Contribution),
      y = SHAP_Contribution,
      fill = Direction
    )
  ) +

    geom_col(width = 0.7) +

    geom_hline(
      yintercept = 0,
      color = "#65756B",
      linewidth = 0.4
    ) +

    coord_flip() +

    scale_fill_manual(
      values = c(
        "Toward Toxic" = "#B65F4D",
        "Toward Nontoxic" = "#43845D"
      )
    ) +

    labs(
      title = "Individual SHAP Contributions",
      subtitle = "Top 10 features influencing this prediction",
      x = NULL,
      y = "SHAP contribution (log-odds)",
      fill = "Contribution direction"
    ) +

    theme_minimal(base_size = 12) +

    theme(
      panel.grid.minor = element_blank(),
      axis.text = element_text(color = "#405447"),
      legend.position = "bottom",
      plot.title = element_text(
        face = "bold",
        color = "#153F30"
      )
    )

})

# ==========================================
# INDIVIDUAL SHAP CONTRIBUTION TABLE
# ==========================================

output$individual_shap_table <- renderDT({

  result <- prediction_result()
  req(result)

  shap_data <- result$shap_contributions

  validate(
    need(
      !is.null(shap_data) && nrow(shap_data) > 0,
      "Individual SHAP contributions are unavailable."
    )
  )

  # Sort by contribution magnitude

  shap_data <- shap_data[
    order(
      abs(shap_data$SHAP_Contribution),
      decreasing = TRUE
    ),
    ,
    drop = FALSE
  ]

  datatable(
    shap_data,
    rownames = FALSE,
    options = list(
      pageLength = 10,
      dom = "tip",
      scrollX = TRUE
    ),
    colnames = c(
      "Feature",
      "SHAP contribution",
      "Contribution direction"
    )
  ) |>

    formatRound(
      columns = "SHAP_Contribution",
      digits = 6
    )

})


  output$page_content <- renderUI({
    switch(
      input$active_page,

      overview = tagList(
        section_header("Project overview", "A single place to explore the dataset, model performance and explainability."),
        fluidRow(
  column(3, metric_card(
    "Dataset observations",
    format(total_observations, big.mark = ","),
    "Metal oxide cytotoxicity dataset"
  )),
  column(3, metric_card(
    "Input predictors",
    "15",
    "A3 model feature set after encoding"
  )),
  column(3, metric_card(
    "Preferred model accuracy",
    "97.99%",
    "Held-out test set; threshold 0.50"
  )),
  column(3, metric_card(
    "Preferred model F1-score",
    "0.9143",
    "XGBoost without ADASYN"
  ))
),
        fluidRow(
          column(6, div(class = "panel-card",
            h4("Target distribution"),
            plotOutput("class_plot", height = "260px"),
           p(
  class = "small-note",
  paste0(
    "Original dataset: ",
    nontoxic_count, " Nontoxic and ",
    toxic_count, " Toxic observations."
  )
)
          )),
          column(6, div(class = "panel-card",
            h4("Top SHAP features"),
            plotOutput("shap_top_plot", height = "260px"),
            p(class = "small-note", "Mean absolute SHAP values from the completed A3 XGBoost explanation.")
          ))
        ),
        div(class = "panel-card",
          h4("About this project"),
          p("This research project reproduces and extends a machine-learning workflow for predicting metal oxide nanoparticle cytotoxicity."),
          p("The A3 feature set combines 12 selected nanoparticle descriptors with exposure dose, cell name and assay information.")
        )
      ),

      prediction = tagList(
  section_header(
    "Toxicity prediction",
    "Enter nanoparticle properties to obtain an XGBoost model prediction."
  ),

  div(
    class = "panel-card",

    h4("Nanoparticle input"),

    p(
      class = "small-note",
      paste(
        "Enter the 12 nanoparticle descriptors, exposure dose,",
        "cell name and assay. Default numeric values are the",
        "training-set medians."
      )
    ),

    uiOutput("prediction_form"),

    div(
      style = "display:flex; gap:10px; flex-wrap:wrap; margin-top:20px;",

      actionButton(
        "predict_button",
        "Predict toxicity",
        class = "btn-primary"
      ),

      actionButton(
        "reset_prediction",
        "Reset values",
        class = "btn-outline-secondary"
      )
    )
  ),

  uiOutput("prediction_result"),

  div(
    class = "panel-card",
    h4("How to interpret the result"),
    p(
      "The XGBoost model returns the estimated probability",
      "of Toxicity. A probability of 0.50 or above is classified",
      "as Toxic using the selected classification threshold."
    ),
    p(
      class = "small-note",
      "These are model estimates, not experimental confirmation."
    )
  )
),

      
      shap = tagList(

        section_header(
          "Explainable AI (SHAP)",
          "Understand how nanoparticle properties influence the XGBoost model predictions."
        ),

        # ======================================
        # 1. GLOBAL FEATURE IMPORTANCE
        # ======================================

        div(
          class = "panel-card",

          h4("Global SHAP Feature Importance"),

          p(
            class = "small-note",
            "Features are ranked according to their mean absolute SHAP values. Larger values indicate greater average influence on the model output."
          ),

          
shap = tagList(

  section_header(
    "Explainable AI (SHAP)",
    "Understand how nanoparticle properties influence the XGBoost model predictions."
  ),

  # ROW 1: GLOBAL SHAP ANALYSIS

  fluidRow(

    column(
      6,
      div(
        class = "panel-card",

        h4("Global SHAP Feature Importance"),

        p(
          class = "small-note",
          "Features ranked by mean absolute SHAP values."
        ),

        tags$img(
          src = "shap_feature_importance.png",
          alt = "Global SHAP feature importance",
          style = paste0(
            "width:100%; max-height:450px;",
            "height:auto; object-fit:contain;",
            "display:block; margin:0 auto;"
          )
        )
      )
    ),

    column(
      6,
      div(
        class = "panel-card",

        h4("SHAP Summary (Beeswarm) Plot"),

        p(
          class = "small-note",
          "Distribution and direction of feature contributions."
        ),

        tags$img(
          src = "shap_beeswarm.png",
          alt = "SHAP beeswarm plot",
          style = paste0(
            "width:100%; max-height:450px;",
            "height:auto; object-fit:contain;",
            "display:block; margin:0 auto;"
          )
        )
      )
    )
  ),

  # ROW 2: DEPENDENCE ANALYSIS

  fluidRow(

    column(
      6,
      div(
        class = "panel-card",

        h4("SHAP Dependence: Exposure Dose"),

        p(
          class = "small-note",
          "Relationship between exposure dose and SHAP contributions."
        ),

        tags$img(
          src = "shap_exposure_dose.png",
          alt = "Exposure dose dependence plot",
          style = paste0(
            "width:100%; max-height:400px;",
            "height:auto; object-fit:contain;",
            "display:block; margin:0 auto;"
          )
        )
      )
    ),

    column(
      6,
      div(
        class = "panel-card",

        h4("SHAP Dependence: Al Force Vector Length"),

        p(
          class = "small-note",
          "Influence of the aluminium force-vector-length descriptor."
        ),

        tags$img(
          src = "shap_al_force_length.png",
          alt = "Al force vector dependence plot",
          style = paste0(
            "width:100%; max-height:400px;",
            "height:auto; object-fit:contain;",
            "display:block; margin:0 auto;"
          )
        )
      )
    )
  ),

  # ROW 3: DEPENDENCE AND INTERACTION ANALYSIS

  fluidRow(

    column(
      6,
      div(
        class = "panel-card",

        h4("SHAP Dependence: peng_avg_shell"),

        p(
          class = "small-note",
          "Relationship between peng_avg_shell and model contributions."
        ),

        tags$img(
          src = "shap_peng_avg_shell.png",
          alt = "peng_avg_shell dependence plot",
          style = paste0(
            "width:100%; max-height:400px;",
            "height:auto; object-fit:contain;",
            "display:block; margin:0 auto;"
          )
        )
      )
    ),

    column(
      6,
      div(
        class = "panel-card",

        h4("SHAP Interaction Importance Heatmap"),

        p(
          class = "small-note",
          "Feature interactions learned by the model, not causal relationships."
        ),

        tags$img(
          src = "shap_interaction_heatmap.png",
          alt = "SHAP interaction heatmap",
          style = paste0(
            "width:100%; max-height:400px;",
            "height:auto; object-fit:contain;",
            "display:block; margin:0 auto;"
          )
        )
      )
    )
  )

),
        ),

        # ======================================
        # 2. SHAP SUMMARY / BEESWARM
        # ======================================

        div(
          class = "panel-card",

          h4("SHAP Summary (Beeswarm) Plot"),

          p(
            class = "small-note",
            "This visualization shows the distribution of SHAP values for individual observations. It helps identify the direction and magnitude of feature contributions."
          ),

          tags$img(
            src = "shap_beeswarm.png",
            alt = "SHAP summary beeswarm plot",
            style = "width:100%; height:auto; display:block; border-radius:12px;"
          )
        ),

        # ======================================
        # 3. EXPOSURE DOSE DEPENDENCE
        # ======================================

        div(
          class = "panel-card",

          h4("SHAP Dependence: Exposure_Dose"),

          p(
            class = "small-note",
            "Explore how Exposure_Dose values relate to their SHAP contributions across the observations."
          ),

          tags$img(
            src = "shap_exposure_dose.png",
            alt = "Exposure Dose SHAP dependence plot",
            style = "width:100%; height:auto; display:block; border-radius:12px;"
          )
        ),

        # ======================================
        # 4. AL FORCE VECTOR DEPENDENCE
        # ======================================

        div(
          class = "panel-card",

          h4("SHAP Dependence: Al Force Vector Length"),

          p(
            class = "small-note",
            "Examine how variations in the aluminium force-vector-length descriptor are associated with changes in the model output."
          ),

          tags$img(
            src = "shap_al_force_length.png",
            alt = "Al force vector length SHAP dependence plot",
            style = "width:100%; height:auto; display:block; border-radius:12px;"
          )
        ),

        # ======================================
        # 5. PENG AVG SHELL DEPENDENCE
        # ======================================

        div(
          class = "panel-card",

          h4("SHAP Dependence: peng_avg_shell"),

          p(
            class = "small-note",
            "Explore the relationship between peng_avg_shell values and their contributions to the XGBoost model output."
          ),

          tags$img(
            src = "shap_peng_avg_shell.png",
            alt = "peng_avg_shell SHAP dependence plot",
            style = "width:100%; height:auto; display:block; border-radius:12px;"
          )
        ),

        # ======================================
        # 6. SHAP INTERACTION IMPORTANCE
        # ======================================

        div(
          class = "panel-card",

          h4("SHAP Interaction Importance Heatmap"),

          p(
            class = "small-note",
            "Explore interactions between nanoparticle features captured by the trained XGBoost model. These interactions describe model behaviour and should not be interpreted as causal relationships."
          ),

          tags$img(
            src = "shap_interaction_heatmap.png",
            alt = "SHAP interaction importance heatmap",
            style = "width:100%; height:auto; display:block; border-radius:12px;"
          )
        )

      ),


      models = tagList(
        section_header("Model comparison", "Held-out A3 test-set results for all eight configurations at a 0.50 classification threshold."),
        div(class = "panel-card",
          h4("Performance comparison"),
          DTOutput("model_table"),
          p(class = "small-note", "NA precision/F1 for KNN without ADASYN occurs because it predicted no Toxic cases.")
        ),
        div(class = "panel-card",
  h4("Accuracy by model"),
  plotOutput("model_accuracy_plot", height = "330px")
),

# Confusion Matrix
div(class = "panel-card",
  h4("Final XGBoost Confusion Matrix"),
  p(
    class = "small-note",
    "XGBoost A3 without ADASYN | Held-out test set (149 observations)"
  ),
  plotOutput("xgb_confusion_plot", height = "320px")
),

# ROC and Precision-Recall Curves
fluidRow(
  column(
    6,
    div(class = "panel-card",
      h4("ROC Curve"),
      plotOutput("xgb_roc_plot", height = "350px")
    )
  ),

  column(
    6,
    div(class = "panel-card",
      h4("Precision-Recall Curve"),
      plotOutput("xgb_pr_plot", height = "350px")
    )
  )
)
      ),

      dataset = tagList(
        section_header("Dataset information", "Overview of the dataset and the features used in the A3 model."),
        fluidRow(
         column(3, metric_card(
  "Total observations",
  format(total_observations, big.mark = ",")
)),
column(3, metric_card(
  "Nontoxic",
  nontoxic_count,
  paste0(round(nontoxic_percentage, 2), "%")
)),
column(3, metric_card(
  "Toxic",
  toxic_count,
  paste0(round(toxic_percentage, 2), "%")
)),
column(3, metric_card("A3 predictors", "15", "After encoding"))
        ),
        div(class = "panel-card",
          h4("A3 predictor set"),
          p("The model uses 12 selected nanoparticle descriptors, Exposure_Dose, Cell_Name and Assay. The categorical variables are represented through the model's training-time encoding."),
          DTOutput("feature_table")
        ),
        div(class = "panel-card",
          h4("Methodology notes"),
          tags$ul(
            tags$li("The target classes are Nontoxic and Toxic."),
            tags$li("The notebook's stratified split contains 345 training and 149 test observations."),
            tags$li("The current held-out test set contains 133 Nontoxic and 16 Toxic observations."),
            tags$li("The dashboard must use the exact preprocessing learned from the training data.")
          )
        )
      )
    )
  })

  output$class_plot <- renderPlot({
    class_data <- data.frame(
      Class = factor(c("Nontoxic", "Toxic"), levels = c("Nontoxic", "Toxic")),
      Count = c(nontoxic_count, toxic_count)
    )
    ggplot(class_data, aes(Class, Count, fill = Class)) +
      geom_col(width = 0.58, show.legend = FALSE) +
      scale_fill_manual(values = c("Nontoxic" = "#78A889", "Toxic" = "#D18A70")) +
      geom_text(aes(label = Count), vjust = -0.5, fontface = "bold", size = 5) +
      scale_y_continuous(expand = expansion(mult = c(0, .15))) +
      labs(x = NULL, y = "Observations") +
      theme_minimal(base_size = 12) +
      theme(panel.grid.minor = element_blank(), axis.text = element_text(color = "#405447"))
  })

  output$shap_top_plot <- renderPlot({
    ggplot(shap_preview, aes(x = reorder(Feature, Mean_Absolute_SHAP),
                             y = Mean_Absolute_SHAP)) +
      geom_col(fill = "#43845D", width = 0.68) +
      coord_flip() +
      labs(x = NULL, y = "Mean |SHAP value|") +
      theme_minimal(base_size = 12) +
      theme(panel.grid.minor = element_blank(), axis.text = element_text(color = "#405447"))
  })

  output$model_table <- renderDT({
    datatable(
      model_results,
      rownames = FALSE,
      options = list(pageLength = 8, dom = "tip", scrollX = TRUE),
      colnames = c("Model", "Accuracy", "Sensitivity", "Specificity",
                   "Precision", "F1-score", "Balanced accuracy", "ROC-AUC", "PR-AUC")
    ) |>
      formatPercentage(
        columns = c("Accuracy", "Sensitivity", "Specificity", "Precision",
                    "F1_Score", "Balanced_Accuracy"),
        digits = 2
      ) |>
      formatRound(columns = c("ROC_AUC", "PR_AUC"), digits = 4)
  })

  output$model_accuracy_plot <- renderPlot({
    ggplot(model_results, aes(x = reorder(Model, Accuracy), y = Accuracy)) +
      geom_col(fill = "#43845D", width = 0.68) +
      coord_flip() +
      scale_y_continuous(limits = c(0, 1), labels = scales::percent) +
      labs(x = NULL, y = "Test accuracy") +
      theme_minimal(base_size = 12) +
      theme(panel.grid.minor = element_blank(), axis.text = element_text(color = "#405447"))
  })
output$xgb_confusion_plot <- renderPlot({

  prediction_data <- evaluation_bundle[["predictions"]]

  cm_matrix <- table(
    Prediction = factor(
      prediction_data$Predicted,
      levels = c("Toxic", "Nontoxic")
    ),
    Actual = factor(
      prediction_data$Actual,
      levels = c("Toxic", "Nontoxic")
    )
  )

  cm_df <- as.data.frame(cm_matrix)

  names(cm_df) <- c(
    "Prediction",
    "Reference",
    "Count"
  )

  cm_df$Prediction <- factor(
    cm_df$Prediction,
    levels = c("Nontoxic", "Toxic")
  )

  cm_df$Reference <- factor(
    cm_df$Reference,
    levels = c("Toxic", "Nontoxic")
  )

  # Convert count to a discrete variable
  cm_df$Count_Group <- factor(cm_df$Count)

  ggplot(
    cm_df,
    aes(
      x = Reference,
      y = Prediction,
      fill = Count_Group
    )
  ) +
    geom_tile(
      color = "white",
      linewidth = 1.2
    ) +
    geom_text(
      aes(label = Count),
      fontface = "bold",
      size = 6,
      color = "#193B29"
    ) +
    scale_fill_manual(
      values = c(
        "0" = "#E9F3ED",
        "3" = "#C7DDCF",
        "16" = "#78A889",
        "130" = "#286344"
      )
    ) +
    labs(
      title = "Classification Results",
      x = "Actual class",
      y = "Predicted class",
      fill = "Count"
    ) +
    coord_equal() +
    theme_minimal(base_size = 12) +
    theme(
      panel.grid = element_blank(),
      plot.title = element_text(
        face = "bold",
        color = "#286344"
      )
    )
})

output$xgb_roc_plot <- renderPlot({

  roc_data <- data.frame(
    FPR = 1 - as.numeric(
      evaluation_bundle$roc$specificities
    ),
    TPR = as.numeric(
      evaluation_bundle$roc$sensitivities
    )
  )

  roc_data <- roc_data[
    order(roc_data$FPR, roc_data$TPR),
  ]

  ggplot(
    roc_data,
    aes(x = FPR, y = TPR)
  ) +
    geom_abline(
      intercept = 0,
      slope = 1,
      linetype = "dashed",
      color = "grey65"
    ) +
    geom_path(
      linewidth = 1.2,
      color = "#286344"
    ) +
    coord_equal(
      xlim = c(0, 1),
      ylim = c(0, 1)
    ) +
    scale_x_continuous(
      breaks = seq(0, 1, 0.2)
    ) +
    scale_y_continuous(
      breaks = seq(0, 1, 0.2)
    ) +
    labs(
      title = sprintf(
        "ROC-AUC = %.4f",
        evaluation_bundle$roc_auc
      ),
      x = "False Positive Rate",
      y = "True Positive Rate"
    ) +
    theme_minimal(base_size = 12) +
    theme(
      panel.grid.minor = element_blank(),
      plot.title = element_text(
        face = "bold",
        color = "#286344"
      )
    )
})

output$xgb_pr_plot <- renderPlot({

  # PRROC columns:
  # 1 = Recall
  # 2 = Precision
  # 3 = Threshold

  pr_matrix <- evaluation_bundle$pr$curve

  pr_data <- data.frame(
    Recall = as.numeric(pr_matrix[, 1]),
    Precision = as.numeric(pr_matrix[, 2]),
    Threshold = as.numeric(pr_matrix[, 3])
  )

  pr_data <- pr_data[
    order(pr_data$Recall, pr_data$Precision),
  ]

  ggplot(
    pr_data,
    aes(
      x = Recall,
      y = Precision
    )
  ) +
    geom_path(
      linewidth = 1.2,
      color = "#43845D"
    ) +
    coord_cartesian(
      xlim = c(0, 1),
      ylim = c(0, 1)
    ) +
    scale_x_continuous(
      breaks = seq(0, 1, 0.2)
    ) +
    scale_y_continuous(
      breaks = seq(0, 1, 0.2)
    ) +
    labs(
      title = sprintf(
        "PR-AUC = %.4f",
        evaluation_bundle$pr_auc
      ),
      x = "Recall",
      y = "Precision"
    ) +
    theme_minimal(base_size = 12) +
    theme(
      panel.grid.minor = element_blank(),
      plot.title = element_text(
        face = "bold",
        color = "#286344"
      )
    )
})


  feature_names <- c(
    "log(n_O_atoms_shell)",
    "peng_avg_shell (eV)",
    "NP diameter (A)",
    "NP volume(A^3)",
    "Lattice energy of NP /S_NP (eV/A^2)",
    "Al _force_vector_length_coordN_avg_shell (eV)",
    "O_force_vector_length_avg_core (eV)",
    "force_vector_surface_normal_component_avg_all (eV)",
    "O_force_vector_surface_normal_component_avg_core (eV)",
    "force_vector_surface_tangent_component_avg_all (eV)",
    "force_vector_surface_tangent_component_avg_shell (eV)",
    "O_force_vector_surface_tangent_component_avg_core (eV)",
    "Exposure_Dose",
    "Cell_Name (encoded)",
    "Assay (encoded)"
  )
  output$feature_table <- renderDT({
    datatable(
      data.frame(`A3 model input` = feature_names),
      rownames = FALSE,
      options = list(dom = "tip", pageLength = 15)
    )
  })
}

shinyApp(ui = ui, server = server)
