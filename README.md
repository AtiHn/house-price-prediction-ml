# House Price Prediction Using Machine Learning

## Overview

This project implements a multiple linear regression
model to predict house prices based on eight property
features. It also provides an interactive command-line
interface for predicting prices using user input.

## Features

- Overall Quality
- Living Area
- Garage Capacity
- Total Basement Area
- Year Built
- Number of Full Bathrooms
- Number of Bedrooms
- Lot Area

## Methodology

- Dataset loading using Pandas
- Feature and target separation
- Train-test split (80/20)
- Feature standardization using StandardScaler
- Model training using Linear Regression
- Model evaluation using R² Score
- Interactive house price prediction

## Model Performance

| Metric | Result |
|---|---:|
| R² Score | 0.9724 |
| Explained Variation | 97.24% |

The model explains approximately 97.24% of the
variation in house prices on the held-out test set.

## Example Prediction

| Feature | Value |
|---|---:|
| Overall Quality | 5 |
| Living Area | 1800 |
| Garage Cars | 2 |
| Total Basement Area | 1000 |
| Year Built | 2005 |
| Full Bath | 2 |
| Bedrooms | 3 |
| Lot Area | 8500 |

Predicted House Price: 241,544.38

## Technologies Used

- Python
- Pandas
- Scikit-learn

## Installation

```bash
pip install -r requirements.txt
```

## Usage

```bash
python main.py
```

## Limitations

- Evaluation is based on a single train-test split.
- The model assumes a linear relationship between
  the input features and house prices.
- Predictions depend on the quality and distribution
  of the training dataset.
- This project is intended for educational purposes
  and is not a professional property valuation tool.
