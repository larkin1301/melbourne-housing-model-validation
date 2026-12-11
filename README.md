# Melbourne Housing: Regression & Model Validation

An exploration of regression modelling, model validation and predictive performance using Melbourne housing data.

This project was developed to consolidate practical understanding of supervised machine learning, with a particular focus on decision tree regression, model complexity, overfitting and validation techniques.

Rather than focusing solely on producing predictions, the project explores how different modelling approaches affect predictive accuracy and how model performance should be evaluated.

## Project Overview

The project uses property characteristics to predict Melbourne house prices.

The dataset contains information about individual properties, with `Price` serving as the prediction target. Selected features include:

- Number of rooms
- Number of bathrooms
- Land size
- Latitude and longitude

The project implements and evaluates two regression approaches:

- **Decision Tree Regression:** Exploring how restricting the maximum number of leaf nodes affects model complexity and predictive performance.
- **Random Forest Regression:** Comparing an ensemble-based approach against a single decision tree.

## Key Concepts & Implementation

### Data Exploration

Pandas is used to load and inspect the dataset, examine descriptive statistics and select relevant features for model training.

### Model Evaluation

Mean Absolute Error (MAE) is used to measure prediction error.

The project compares in-sample evaluation against validation using a train/validation split, demonstrating why evaluating a model against its training data alone can produce misleading assessments of predictive performance.

### Overfitting & Underfitting

Decision tree complexity is controlled through the `max_leaf_nodes` parameter.

Several candidate values are evaluated against validation data to identify a suitable model configuration.

This demonstrates the trade-off between model complexity and generalisation:

- Too little complexity can result in underfitting.
- Excessive complexity can result in overfitting.
- An appropriate balance can improve performance on unseen data.

### Random Forest Regression

A Random Forest Regressor is implemented as an alternative to a single decision tree.

The model combines predictions from multiple decision trees, providing an opportunity to examine how ensemble learning can improve predictive performance.

## Project Structure

```text
melbourne-housing-model-validation/
│
├── data/
│   └── melb_data.csv
│
├── data_exploration.py
├── debug.py
├── requirements.txt
└── README.md
```

## Requirements

- Python
- pandas
- scikit-learn

### Installation

Clone the repository:

```bash
git clone https://github.com/larkin1301/melbourne-housing-model-validation.git
cd melbourne-housing-model-validation
```

Create and activate a virtual environment:

```bash
python -m venv .venv
```

Windows:

```bash
.venv\Scripts\activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

### Running the project

Execute the main script:

```bash
python data_exploration.py
```

The script runs the data exploration, decision tree evaluation and Random Forest comparison.

Debug output can be enabled or disabled through the `DEBUG` setting in `debug.py`, which is configured from the main application.

## Design & Code Organisation

The project uses a small number of reusable functions to separate data loading, model fitting and evaluation.

A `ModelResult` dataclass provides a consistent structure for returning fitted models, their associated data, predictions and evaluation metrics.

A separate debugging module provides configurable diagnostic output without requiring debug statements to be individually commented out throughout the application.

The intention is to keep the implementation understandable and reusable without introducing unnecessary architectural complexity for a relatively small project.

## Limitations & Further Development

This is an educational project focused on understanding model validation and regression techniques.

Potential areas for further development include:

- Introducing a separate test dataset for independent final model evaluation.
- Exploring additional regression algorithms.
- Expanding feature selection and feature engineering.
- Implementing cross-validation for more robust model comparison.
- Exploring automated hyperparameter optimisation.
- Improving model result reporting and visualisation.

The current implementation uses a fixed train/validation split for model selection. Validation performance should therefore be interpreted in the context of that particular split, rather than as a definitive measure of real-world performance.

## Technologies

- Python
- pandas
- scikit-learn

## Data source

The Melbourne housing dataset was sourced from Kaggle:

Dansbecker. (n.d.). *Melbourne Housing Snapshot* [Dataset]. Kaggle. https://www.kaggle.com/datasets/dansbecker/melbourne-housing-snapshot