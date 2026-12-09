
# NanoTox AI

### An Explainable Machine Learning Framework for Nanoparticle Toxicity Prediction

Predict nanoparticle toxicity and explore machine learning insights through an interactive web application.

[![Launch Dashboard](https://img.shields.io/badge/Launch-NanoTox%20AI-0078D4?style=for-the-badge&logo=rocket&logoColor=white)](https://malavika-123.shinyapps.io/nanotox-ai-dashboard/)

**No installation required. Access directly from your web browser.**

## How to Use

1. Click the Launch Dashboard button above.
2. Enter the required nanoparticle properties.
3. Generate the toxicity prediction.
4. Explore model performance and SHAP explainability results.

## Dashboard Features

- Interactive nanoparticle toxicity prediction
- Machine learning model comparison
- Toxicity probability estimation
- SHAP-based feature importance
- Explainable AI visualizations



# NanoTox AI – Explainable Machine Learning for Nanoparticle Toxicity Prediction

## Project Overview

NanoTox AI is an explainable machine learning framework developed to predict the cytotoxicity of metal oxide nanoparticles based on their physicochemical properties and experimental conditions.

The project investigates feature selection, class imbalance handling, machine learning classification, and explainable artificial intelligence to improve toxicity prediction and model interpretability.

The framework also includes an interactive web-based dashboard developed using R Shiny, allowing users to explore nanoparticle toxicity predictions and model insights.

## Live Dashboard

Access the deployed application:

[NanoTox AI Dashboard](https://malavika-123.shinyapps.io/nanotox-ai-dashboard/)

## Project Objectives

- Predict nanoparticle toxicity using machine learning.
- Reproduce and investigate an existing research methodology.
- Evaluate different feature selection strategies.
- Address class imbalance in nanoparticle toxicity datasets.
- Compare multiple machine learning algorithms.
- Improve minority-class prediction performance.
- Interpret model predictions using SHAP.
- Develop and deploy an interactive toxicity prediction dashboard.

## Dataset

The project uses the Metal Oxide Cytotoxicity dataset, containing physicochemical descriptors and experimental properties of metal oxide nanoparticles.

### Key Features

- Exposure Dose
- Nanoparticle Size
- Exposure Time
- Physicochemical Properties
- Electronic Properties
- Atomic Descriptors
- Al Force Vector Length
- peng_avg_shell (eV)

### Target Variable

Nanoparticle toxicity is treated as a binary classification problem:

- Toxic
- Nontoxic

Cell viability is excluded from the predictive features to prevent target leakage.

## Methodology

```mermaid
flowchart TD
    A[Metal Oxide Cytotoxicity Dataset] --> B[Data Preprocessing]
    B --> C[Feature Selection]
    C --> D[Train-Test Split]
    D --> E[Class Imbalance Handling]
    E --> F[Machine Learning Models]
    F --> G[Cross-Validation and Evaluation]
    G --> H[Final Model Selection]
    H --> I[SHAP Explainability]
    H --> J[NanoTox AI Dashboard]
    I --> J
    J --> K[Web Deployment]
```

## Base Paper Implementation

The project initially reproduces an existing nanoparticle toxicity prediction methodology.

Subsequent experiments investigate alternative feature combinations, class imbalance techniques, and machine learning algorithms to improve predictive performance and reliability.

Base paper:

https://doi.org/10.1007/s00500-024-09774-0

## Feature Selection Experiments

Three experimental feature configurations were investigated:

- A1 – Initial feature configuration
- A2 – Alternative feature configuration
- A3 – Refined feature configuration

The A3 configuration was selected for further experimentation based on the observed model performance.

## Class Imbalance Handling

The dataset contains an unequal distribution of toxic and nontoxic samples.

The following approaches were investigated:

- Baseline without resampling
- SMOTE (Synthetic Minority Oversampling Technique)
- ADASYN (Adaptive Synthetic Sampling)
- Random Undersampling

Resampling was applied to training data rather than the independent test set.

## Machine Learning Algorithms

The following classification algorithms were investigated:

| Algorithm | Description |
|---|---|
| Logistic Regression | Statistical classification model |
| Support Vector Machine (RBF) | Nonlinear classification |
| K-Nearest Neighbors | Distance-based classification |
| Random Forest | Tree-based ensemble learning |
| XGBoost | Gradient boosting algorithm |

Models were evaluated using different feature configurations and class imbalance strategies.

## Model Evaluation

The models were evaluated using the following performance metrics:

- Accuracy
- Precision
- Recall / Sensitivity
- Specificity
- F1-Score
- ROC-AUC
- Precision-Recall AUC
- Confusion Matrix

Cross-validation was used to assess model performance and generalization.

## Key Research Findings

- Feature selection influenced nanoparticle toxicity prediction performance.
- The A3 feature configuration demonstrated promising results.
- ADASYN improved minority-class prediction for several models.
- The effectiveness of class imbalance handling varied across algorithms.
- XGBoost demonstrated strong predictive performance even without ADASYN.
- SHAP analysis helped identify influential nanoparticle properties.
- Accuracy alone was insufficient for evaluating imbalanced toxicity datasets.

## Explainable Artificial Intelligence (XAI)

SHAP (SHapley Additive exPlanations) was implemented to interpret model predictions and understand the contribution of individual features.

### SHAP Feature Importance

![SHAP Feature Importance](shap%20summary%20plot.png)

### SHAP Beeswarm Plot

![SHAP Beeswarm Plot](besharam%20plot.png)

### Exposure Dose Dependence Plot

![Exposure Dose](SHAP%20Dependence%20Plot%20-%20Exposure_Dose.png)

### Al Force Vector Length Dependence Plot

![Al Force Vector Length](SHAP%20Dependence%20Plot%20-%20Al%20Force%20Vector%20Length.png)

### peng_avg_shell Dependence Plot

![peng_avg_shell](SHAP%20Dependence%20Plot%20-%20peng_avg_shell%20%28eV%29.png)

### SHAP Interaction Importance

![SHAP Interaction](SHAP%20Interaction%20Importance%20Heatmap.png)

## NanoTox AI Dashboard

An interactive dashboard was developed using R Shiny to make the machine learning framework accessible through a web interface.

The dashboard supports the exploration of nanoparticle toxicity predictions, model performance, and explainability results.

Deployment platform: shinyapps.io

[Launch NanoTox AI](https://malavika-123.shinyapps.io/nanotox-ai-dashboard/)

## Technologies Used

| Category | Technology |
|---|---|
| Programming Language | R |
| Development Environment | Visual Studio Code |
| Notebook Environment | Jupyter Notebook |
| Machine Learning | caret, kernlab, randomForest, xgboost |
| Data Processing | dplyr, readxl |
| Class Imbalance | themis, ROSE |
| Explainable AI | fastshap, shapviz |
| Visualization | ggplot2 |
| Dashboard | R Shiny |
| Deployment | shinyapps.io |
| Version Control | Git and GitHub |

## Project Structure

```
Nanoparticle-toxicity-prediction/
│
├── Dataset/
│   └── Metal_Oxide_cytotoxicity.xlsx
│
├── Notebook/
│   ├── Project.ipynb
│   ├── Project 2.ipynb
│   ├── New.ipynb
│   ├── Final_Model_Comparison.csv
│   └── Model_Comparison_Results.csv
│
├── NanoTox_AI_Dashboard/
│   └── app.R
│
├── SHAP Dependence Plot - Al Force Vector Length.png
├── SHAP Dependence Plot - Exposure_Dose.png
├── SHAP Dependence Plot - peng_avg_shell (eV).png
├── SHAP Interaction Importance Heatmap.png
├── besharam plot.png
├── shap summary plot.png
├── .gitignore
└── README.md
```

## Running the Project Locally

### Clone the Repository

```bash
git clone https://github.com/Malavika-30/-nanoparticle-toxicity-prediction.git
```

### Run the Machine Learning Notebook

Open `Notebook/Project.ipynb` in VS Code or Jupyter Notebook using the R kernel.

Install the required R packages before executing the notebook.

### Run the Dashboard

From the project root directory, execute the following command in R:

```r
shiny::runApp("NanoTox_AI_Dashboard")
```

## Research Contributions

- Implementation and investigation of an existing nanoparticle toxicity prediction framework.
- Comparative analysis of different feature configurations.
- Evaluation of alternative class imbalance handling techniques.
- Comparative analysis of machine learning classifiers.
- Integration of SHAP-based model explainability.
- Development and deployment of an interactive web application.

## Project Status

- [x] Base paper implementation
- [x] Data preprocessing
- [x] Feature selection experiments
- [x] Class imbalance analysis
- [x] Machine learning model comparison
- [x] Cross-validation
- [x] SHAP explainability
- [x] Dashboard development
- [x] Dashboard deployment
- [x] Research paper preparation

## Future Scope

- Validation using larger and independent nanoparticle datasets.
- Investigation of additional nanoparticle descriptors.
- Extension to other nanoparticle materials.
- Evaluation of advanced ensemble and deep learning techniques.
- Integration of prediction uncertainty estimation.
- Experimental validation of predicted toxicity.

## Disclaimer

This project is developed for academic and research purposes. Model predictions should not be considered a replacement for experimental toxicity assessment or regulatory safety evaluation.

## Author

**Malavika**

GitHub: [Malavika-30](https://github.com/Malavika-30)



---

Developed as an explainable machine learning research project for nanoparticle toxicity prediction.
