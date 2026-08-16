# NYC Airbnb Price Tier Prediction

A machine learning capstone that predicts whether a New York City Airbnb listing falls into a high price tier, comparing a traditional classifier against a neural network.

## Overview

This project frames a supervised binary classification problem: predicting whether a listing's price sits at or above the 75th percentile of all NYC listings (high) or below it (low). The scenario is modeled after a hospitality investment client who currently sorts listings into pricing tiers by hand. A reliable model would let the team flag premium acquisition targets faster and apply a consistent standard across every listing.

## Dataset

- **Source:** NYC Airbnb listings data, including host details, review scores, and listing characteristics across 51 columns
- **Label:** `price_category`, converted to a binary numeric column (1 for high, 0 for low)
- **Class balance:** approximately 74 percent low-priced listings and 26 percent high-priced listings

## Approach

**Data preparation**
- Dropped the raw `price` column along with `price_category`'s text version, since the label is derived directly from price and keeping it would leak the answer into the model
- Removed free-text and identifier columns such as `name`, `description`, `neighborhood_overview`, `host_name`, and `host_about`, since they offer no clean numeric signal for a traditional model
- Converted boolean fields like `host_is_superhost` and `instant_bookable` into 0 and 1
- One-hot encoded `neighbourhood_group_cleansed` and `room_type`
- Filled missing numeric values with each column's median, chosen over the mean because several columns showed heavy skew and outliers
- Split the data 80/20 with stratification to preserve the original class balance, then standardized features using `StandardScaler`, fitting only on the training set to avoid leakage

**Models**
1. **Logistic Regression** with `class_weight='balanced'` to account for the class imbalance, tuned using 5-fold grid search cross-validation on the regularization strength `C`
2. **Feedforward Neural Network** built with Keras: two hidden layers (64 and 32 units, ReLU activation), a sigmoid output layer, trained with SGD at a 0.01 learning rate over 100 epochs

## Results

| Model | Accuracy | F1 Score |
|---|---|---|
| Logistic Regression | 0.772 | 0.645 |
| Neural Network | 0.852 | 0.687 |

The neural network outperformed logistic regression on both metrics, suggesting it captured some nonlinear patterns the linear model missed. The gain came at a real cost in training time and interpretability, roughly 110 seconds of training versus under a second, and a much harder model to explain to a non-technical stakeholder.

## Recommendation

Logistic regression is the recommended model for deployment. For an investment decision, being able to explain why a listing is flagged as high-priced matters as much as raw accuracy. The linear model trains instantly and exposes clear coefficients, which is valuable when an analyst needs to justify a call to a client. The strongest positive drivers were the number of listings a host manages, a Manhattan location, and longer minimum stay requirements.

## Ethical Considerations

Neighborhood is one of the strongest predictors in this model, and location in New York City is closely tied to income and historical patterns of investment. A model trained this way could systematically undervalue listings in lower-income neighborhoods, steering acquisition and marketing attention toward areas that are already well-resourced. Before using this model in practice, error rates should be checked across boroughs to confirm the model is not penalizing any group unfairly.

## Tools and Libraries

- Python, Pandas, NumPy
- scikit-learn (Logistic Regression, GridSearchCV, StandardScaler, metrics)
- Keras / TensorFlow (neural network)
- Matplotlib, Seaborn (visualization)

## Project Context

This project was completed as part of the Break Through Tech AI/ML summer program at Cornell Tech, following the machine learning life cycle from problem definition through data preparation, modeling, evaluation, and comparison of two approaches.
