# Handwritten Digit Classification Using Machine Learning

## Final Machine Learning Capstone

This repository contains my final machine learning capstone project completed during my internship at Sohail Smart Solutions.

The project brings together the main skills I developed during the internship, including Python, data preparation, exploratory data analysis, feature selection, model comparison, cross-validation, model tuning, final evaluation, Git and GitHub documentation.

## Project Question

**Can I predict a handwritten digit from its pixel intensity values?**

## Project Overview

The project uses the Digits dataset from scikit-learn.

Each handwritten digit is represented as an 8 × 8 image. This creates 64 numerical pixel intensity values for every image.

The target is the correct digit from 0 to 9.

This is a multiclass classification project because the model predicts one of ten possible categories.

## Why This Project Matters

I selected this project because I am studying Artificial Intelligence and wanted to understand how machine learning can recognise patterns in image-based data.

Handwritten digit recognition is a beginner-friendly introduction to computer vision. Similar ideas can be used in document processing, postal code recognition, character recognition and automated form reading.

## Dataset

The Digits dataset contains:

- 1,797 handwritten digit examples
- 64 original pixel features
- Ten target classes
- Digits from 0 to 9
- No missing values
- No complete duplicate rows

## Project Workflow

The project followed this workflow:

**Question → Data inspection → Cleaning → EDA → Feature selection → Train/test split → Model comparison → Cross-validation → Model tuning → Final evaluation**

## Capstone Day 1 — Project Proposal

The first stage focused on:

- Selecting the dataset
- Defining the project question
- Identifying the task type
- Identifying X and y
- Choosing accuracy as the main metric
- Completing an initial data inspection

The initial inspection used:

- `.head()`
- `.info()`
- `.describe()`

## Capstone Day 2 — Data Preparation and EDA

The dataset was checked for:

- Missing values
- Duplicate rows
- Data types
- Class balance
- Constant features

The dataset contained no missing values or duplicate rows.

Three main charts were created:

1. Number of examples for each digit
2. Average pixel intensity by digit
3. Average active pixel count by digit

Three constant pixel features were identified:

- `pixel_0`
- `pixel_32`
- `pixel_39`

These features were removed because they contained the same value in every row.

The final input data contained 61 selected pixel features.

## Capstone Day 3 — Model Building and Tuning

The dataset was divided into:

- 80% training data
- 20% held-out test data

The split used:

- `random_state=42`
- Stratification based on the target

Three models were compared using five-fold stratified cross-validation:

| Model | Mean Accuracy | Standard Deviation |
|---|---:|---:|
| K-Nearest Neighbors | 97.56% | 0.99% |
| Logistic Regression | 96.80% | 0.74% |
| Decision Tree | 85.32% | 2.17% |

K-Nearest Neighbors achieved the highest cross-validation average.

The `n_neighbors` setting was tested using:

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

## Capstone Day 4 — Final Evaluation

The final tuned KNN model was evaluated using the held-out test set.

| Evaluation Item | Final Result |
|---|---:|
| Final model | K-Nearest Neighbors |
| Selected setting | `n_neighbors=3` |
| Test samples | 360 |
| Correct predictions | 348 |
| Incorrect predictions | 12 |
| Final test accuracy | 96.67% |

The model correctly recognised approximately 97 out of every 100 handwritten digits in the test data.

## Confusion Matrix Interpretation

Most values appeared along the main diagonal of the confusion matrix, showing that most digits were classified correctly.

Digits 0, 5 and 6 were correctly recognised in all test examples.

Digit 8 produced more mistakes than most other classes. Some digit 8 examples were predicted as digits 1 or 2.

The confusion matrix helped explain the types of errors rather than reporting only one accuracy value.

## Final Model Choice

The tuned K-Nearest Neighbors model was selected because:

- It achieved the highest cross-validation mean
- It performed consistently across the folds
- It improved slightly after tuning
- It performed strongly on the held-out test data
- The selection was based on evidence rather than personal preference

## Limitations

The project has several limitations:

- The images are only 8 × 8 pixels
- The dataset contains only 1,797 examples
- The data is clean and prepared
- Real handwritten images may contain noise or unclear writing
- Only three beginner models were compared
- Only a small set of KNN values was tested
- The project uses traditional machine learning rather than deep learning

A high result on this dataset does not guarantee the same performance on real handwritten forms or photographs.

## What I Would Do With More Time

With more time, I would:

- Test more classification models
- Tune additional model settings
- Use a larger digit dataset
- Test external handwritten images
- Create an interface for drawing or uploading digits
- Study neural networks and convolutional neural networks
- Compare traditional machine learning with deep learning
- Deploy the final model as a small application

## How to Run the Project

1. Clone or download this repository.

2. Open the notebooks using Google Colab, Jupyter Notebook or VS Code.

3. Run the notebooks in this order:

   1. `capstone_project_proposal.ipynb`
   2. `capstone_data_preparation_eda.ipynb`
   3. `capstone_modeling_tuning.ipynb`
   4. `capstone_final_evaluation.ipynb`

4. Run every notebook from top to bottom.

The Digits dataset loads directly from scikit-learn, so no external CSV file is required.

## Repository Structure

```text
haameed_capstone_ml/
│
├── .gitignore
├── README.md
├── capstone_project_proposal.ipynb
├── capstone_data_preparation_eda.ipynb
├── capstone_modeling_tuning.ipynb
└── capstone_final_evaluation.ipynb