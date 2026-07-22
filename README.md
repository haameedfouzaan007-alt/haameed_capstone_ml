# Haameed Machine Learning Capstone

## Handwritten Digit Classification Using Machine Learning

This repository contains my final machine learning capstone project completed during my internship at Sohail Smart Solutions.

The capstone brings together the main topics I learned during the internship, including Python, data handling, exploratory data analysis, feature selection, machine learning, model comparison, cross-validation, model tuning, and evaluation.

## Project Question

**Can I predict a handwritten digit from its pixel intensity values?**

## Project Overview

The project uses the Digits dataset from scikit-learn.

The dataset contains small images of handwritten digits from 0 to 9. Each image is represented by an 8 × 8 grid, producing 64 numerical pixel features.

The goal is to train a machine learning model that can use these pixel intensity values to identify the correct handwritten digit.

## Task Type

This is a multiclass classification project.

It is a classification problem because the target is one of ten categories:

- 0
- 1
- 2
- 3
- 4
- 5
- 6
- 7
- 8
- 9

## Dataset

The project uses the Digits dataset available through scikit-learn.

The dataset contains:

- 1,797 handwritten digit examples
- 64 original numerical pixel features
- 10 target classes
- No missing values
- No duplicate rows

## Target Variable

The target variable, represented by `y`, is the correct handwritten digit from 0 to 9.

## Candidate Features

The original candidate features, represented by `X`, are the 64 pixel intensity columns:

`pixel_0` to `pixel_63`

These features describe the visual pattern of each handwritten digit.

After completing exploratory data analysis, three constant pixel features were identified:

- `pixel_0`
- `pixel_32`
- `pixel_39`

These columns contained the same value in every row, so they were removed from the final model inputs.

The final selected input data contains 61 pixel features.

## Success Metric

The main evaluation metric is accuracy.

Accuracy measures the percentage of handwritten digits predicted correctly.

Five-fold cross-validation is used to compare the models more reliably. The mean accuracy shows the average performance across the folds, while the standard deviation shows how much the result changes between folds.

A confusion matrix will also be used during the final evaluation stage to identify which digits are predicted correctly and which digits may be confused with one another.

## Initial Data Findings

The first inspection showed that the dataset was clean and suitable for the capstone.

The data contains numerical features, no missing values, and no duplicate rows. The target classes are also reasonably balanced.

Feature scaling was later applied to K-Nearest Neighbors and Logistic Regression using `StandardScaler` inside a machine learning pipeline.

## Why This Project Matters to Me

I selected this project because I am studying Artificial Intelligence and I want to understand how machine learning can identify patterns in image-based data.

Handwritten digit recognition is a beginner-friendly example of computer vision and pattern recognition. Similar ideas can be used in document reading, character recognition, postal code recognition, and automated form processing.

This project is helping me understand how visual data can be converted into numerical features and used by machine learning models.

# Capstone Progress

## Capstone Day 1 — Project Proposal

The first stage of the capstone focused on selecting the dataset and clearly defining the machine learning problem.

During this stage, I identified:

- The project question
- The classification task type
- The target variable
- The candidate features
- The success metric
- The initial condition of the dataset

A quick first look was completed using:

- `.head()`
- `.info()`
- `.describe()`

The first inspection confirmed that the dataset was suitable for continuing with the capstone.

## Capstone Day 2 — Data Preparation and EDA

The second stage of the capstone focused on cleaning, exploring, and preparing the Digits dataset before model training.

### Cleaning Results

The following checks were completed:

- Missing values: 0
- Duplicate rows: 0
- Incorrect data types: none
- Rows removed: 0
- Final number of rows: 1,797

The dataset was already clean, so all records were kept.

### Exploratory Data Analysis

The dataset was explored using:

- `.head()`
- `.info()`
- `.describe()`
- `.value_counts()`
- `.groupby()`

Three main charts were created:

1. Number of examples for each handwritten digit
2. Average pixel intensity for each digit
3. Average active pixel count for each digit

An additional handwritten digit image was displayed to show how the 64 pixel values form an 8 × 8 image.

### Main EDA Findings

The target classes were reasonably balanced, with approximately 174 to 183 examples for each digit.

Different digits showed differences in average pixel intensity and active pixel count. This suggested that the pixel features contained useful patterns that could help a model identify the correct digit.

### Feature Selection

Three constant pixel features were identified:

- `pixel_0`
- `pixel_32`
- `pixel_39`

These columns were removed because they contained the same value in every row and could not help the model make predictions.

Two temporary helper features were created for EDA:

- `average_pixel_intensity`
- `active_pixel_count`

These features were useful for understanding the data, but they were not selected for the first model because they summarised information already available in the original pixel features.

The final input data contains 61 selected pixel features.

The target column is kept separate from the model inputs to prevent data leakage.

### EDA Conclusion

The Digits dataset is clean and suitable for machine learning.

The EDA showed that the pixel features contain different patterns across the handwritten digit classes. It also helped identify and remove three features that contained no useful variation.

For the modelling stage:

- `X` contains the 61 selected pixel features
- `y` contains the correct handwritten digit
- The target remains separate from the features to prevent data leakage

## Capstone Day 3 — Model Building and Tuning

The third stage of the capstone focused on training, comparing, and tuning classification models.

### Prepared Data

The model inputs contained the 61 selected pixel features identified during the EDA stage.

The target contained the correct handwritten digit from 0 to 9.

### Train/Test Split

The dataset was divided into:

- 80% training data
- 20% held-out test data

The split used:

- `random_state=42`
- Stratification based on the target

Stratification helped maintain a similar digit-class distribution in both the training and testing sets.

The held-out test set was kept separate during model comparison and tuning.

### Models Compared

Three classification models were compared:

1. K-Nearest Neighbors
2. Logistic Regression
3. Decision Tree

K-Nearest Neighbors and Logistic Regression used `StandardScaler` inside a `Pipeline`.

The Decision Tree did not require scaling because it creates decision rules based on feature values.

### Cross-Validation Method

The models were compared using five-fold stratified cross-validation on the training data.

The same training data, folds, and evaluation metric were used for every model so that the comparison remained fair.

### Cross-Validation Results

| Model | Mean Accuracy | Standard Deviation |
|---|---:|---:|
| K-Nearest Neighbors | 97.56% | 0.99% |
| Logistic Regression | 96.80% | 0.74% |
| Decision Tree | 85.32% | 2.17% |

K-Nearest Neighbors achieved the highest average cross-validation accuracy and was selected for tuning.

### Model Tuning

The `n_neighbors` setting was tested using the following values:

- 1
- 3
- 5
- 7
- 9
- 11

The strongest setting was:

`n_neighbors = 3`

The tuned KNN model achieved approximately:

`97.63% ± 0.75%`

The improvement over the original KNN model was small, but three neighbours produced the highest average result among the settings tested.

### Final Model Choice

The tuned K-Nearest Neighbors model with `n_neighbors=3` was selected as the final model.

This decision was based on evidence from the cross-validation results rather than personal preference.

The reasons for selecting the model were:

- It achieved the highest cross-validation mean
- It performed consistently across the folds
- It improved slightly after tuning
- It worked well with the numerical pixel features

The held-out test set was not used during model selection or tuning. It will be used during the final evaluation stage to calculate the final test accuracy and confusion matrix.

### Day 3 Conclusion

The model comparison showed that K-Nearest Neighbors performed better than Logistic Regression and Decision Tree on the prepared Digits dataset.

Tuning the number of neighbours produced a small improvement. This showed that model tuning does not always create a large change, especially when the original model is already performing well.

The final tuned model is now ready for evaluation using the held-out test set.

## Current Project Status

The following capstone stages have been completed:

- Project proposal
- Dataset inspection
- Data cleaning
- Exploratory data analysis
- Data visualisation
- Feature selection
- Train/test split
- Model comparison
- Cross-validation
- KNN tuning
- Final model selection

The next stage is to evaluate the selected model using the held-out test set and prepare the final project conclusion.

## Repository Contents

- `capstone_project_proposal.ipynb` — Day 1 project proposal and initial data inspection
- `capstone_data_preparation_eda.ipynb` — Day 2 data cleaning, exploration, charts, and feature selection
- `capstone_modeling_tuning.ipynb` — Day 3 model comparison, cross-validation, and tuning
- `README.md` — Complete capstone project documentation
- `.gitignore` — Files excluded from Git tracking

More project files will be added as the capstone continues.

## Tools

- Python
- Google Colab
- Jupyter Notebook
- pandas
- NumPy
- matplotlib
- scikit-learn
- Visual Studio Code
- Git
- GitHub