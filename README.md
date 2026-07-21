# Haameed Machine Learning Capstone

## Handwritten Digit Classification Using Machine Learning

This repository contains my final machine learning capstone project completed during my internship at Sohail Smart Solutions.

The capstone brings together the main topics I learned during the internship, including Python, data handling, exploratory data analysis, machine learning, model training and model evaluation.

## Project Question

**Can I predict a handwritten digit from its pixel intensity values?**

## Project Overview

The project uses the Digits dataset from scikit-learn.

The dataset contains small images of handwritten digits from 0 to 9. Each digit image is represented by an 8 × 8 grid, producing 64 numerical pixel features.

The goal is to train a machine learning model that can use these pixel values to identify the correct handwritten digit.

## Task Type

This is a multiclass classification project.

It is a classification problem because the target is one of ten categories:

* 0
* 1
* 2
* 3
* 4
* 5
* 6
* 7
* 8
* 9

## Dataset

The project uses the Digits dataset available through scikit-learn.

The dataset contains:

* 1,797 handwritten digit examples
* 64 original numerical pixel features
* 10 target classes
* No missing values
* No duplicate rows

## Target Variable

The target variable, represented by `y`, is the correct handwritten digit from 0 to 9.

## Candidate Features

The original candidate features, represented by `X`, are the 64 pixel intensity columns:

`pixel_0` to `pixel_63`

These features describe the visual pattern of each handwritten digit.

After completing exploratory data analysis, three constant pixel features were identified:

* `pixel_0`
* `pixel_32`
* `pixel_39`

These columns contained the same value in every row, so they were removed from the final model inputs.

The final selected input data contains 61 pixel features.

## Success Metric

The main evaluation metric will be accuracy.

Accuracy will measure the percentage of handwritten digits that the final model predicts correctly.

A confusion matrix may also be used later to understand which digits are classified correctly and which digits are sometimes confused.

## Initial Data Findings

The first inspection showed that the dataset is clean and suitable for the capstone.

The data contains numerical features, no missing values and no duplicate rows. The target classes are also reasonably balanced.

Feature scaling may be considered later, especially when using models such as K-Nearest Neighbors and Logistic Regression.

## Why This Project Matters to Me

I selected this project because I am studying Artificial Intelligence and I want to understand how machine learning can identify patterns in image-based data.

Handwritten digit recognition is a beginner-friendly example of computer vision and pattern recognition. Similar ideas can be used in document reading, character recognition and automated form processing.

This project will help me understand how visual data can be converted into numerical features and used by machine learning models.

## Capstone Day 1 — Project Proposal

The first stage of the capstone focused on selecting the dataset and clearly defining the machine learning problem.

During this stage, I identified:

* The project question
* The classification task type
* The target variable
* The candidate features
* The success metric
* The initial condition of the dataset

A quick first look was completed using:

* `.head()`
* `.info()`
* `.describe()`

The first inspection confirmed that the dataset was suitable for continuing with the capstone.

## Capstone Day 2 — Data Preparation and EDA

The second stage of the capstone focused on cleaning, exploring and preparing the Digits dataset before model training.

### Cleaning Results

The following checks were completed:

* Missing values: 0
* Duplicate rows: 0
* Incorrect data types: none
* Rows removed: 0
* Final number of rows: 1,797

The dataset was already clean, so all records were kept.

### Exploratory Data Analysis

The dataset was explored using:

* `.head()`
* `.info()`
* `.describe()`
* `.value_counts()`
* `.groupby()`

Three main charts were created:

1. Number of examples for each handwritten digit
2. Average pixel intensity for each digit
3. Average active pixel count for each digit

An additional sample handwritten digit image was also displayed to show how the 64 pixel values form an 8 × 8 image.

### Main EDA Findings

The target classes were reasonably balanced, with approximately 174 to 183 examples for each digit.

Different digits showed differences in average pixel intensity and active pixel count. This suggests that the pixel features contain useful patterns that may help the model identify the correct digit.

### Feature Selection

Three constant pixel features were identified:

* `pixel_0`
* `pixel_32`
* `pixel_39`

These columns were removed because they contained the same value in every row and could not help the model make predictions.

Two temporary helper features were created for EDA:

* `average_pixel_intensity`
* `active_pixel_count`

These features were useful for understanding the data, but they were not selected for the first model because they summarize information already available in the original pixel features.

The final input data contains 61 selected pixel features.

The target column is kept separate from the model inputs to prevent data leakage.

### EDA Conclusion

The Digits dataset is clean and suitable for machine learning.

The EDA showed that the pixel features contain different patterns across the handwritten digit classes. It also helped identify and remove three features that contained no useful variation.

For the modeling stage:

* `X` will contain the 61 selected pixel features
* `y` will contain the correct handwritten digit
* The target will remain separate from the features to prevent data leakage

## Repository Contents

* `capstone_project_proposal.ipynb` — Day 1 project proposal and initial data inspection
* `capstone_data_preparation_eda.ipynb` — Day 2 data cleaning, exploration, charts and feature selection
* `README.md` — Capstone project documentation
* `.gitignore` — Files excluded from Git tracking

More notebooks and project files will be added as the capstone continues.

## Tools

* Python
* Google Colab
* pandas
* matplotlib
* scikit-learn
* Git
* GitHub