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
* 64 numerical pixel features
* 10 target classes
* No missing values
* No duplicate rows

## Target Variable

The target variable, represented by y, is the correct handwritten digit from 0 to 9.

## Candidate Features

The candidate features, represented by X, are the 64 pixel intensity columns:

`pixel_0` to `pixel_63`

These features describe the visual pattern of each handwritten digit.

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

## Repository Contents

* `capstone_project_proposal.ipynb` — Day 1 project proposal and initial data inspection
* `README.md` — Capstone project overview and documentation

More notebooks and project files will be added as the capstone continues.

## Tools

* Python
* Google Colab
* pandas
* scikit-learn
* Git
* GitHub
