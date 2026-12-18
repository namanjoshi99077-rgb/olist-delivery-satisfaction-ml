# Olist E-Commerce Delivery & Customer Satisfaction Prediction

An end-to-end Machine Learning project that predicts e-commerce delivery time and identifies orders at risk of receiving poor customer reviews.

## Project Objectives

- Predict delivery time in days.
- Identify customers likely to give 1–2 star reviews.
- Analyze the relationship between delivery performance and customer satisfaction.
- Identify problematic regions and product categories.
- Provide an interactive Streamlit dashboard.

## Tech Stack

- Python
- Pandas & NumPy
- Matplotlib & Seaborn
- Scikit-learn
- Streamlit

## Dataset

Brazilian E-Commerce Public Dataset by Olist.

Download: https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce

Extract the nine CSV files into a folder named `data` in the project directory.

## Installation

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
cd project_so
pip install -r requirements.txt
```

## Run the Application

```bash
streamlit run app.py
```

Open http://localhost:8501

## Machine Learning Models

### Delivery Time Prediction
- Median Baseline
- Random Forest Regressor
- Extra Trees Regressor

### Poor Review Prediction
- Majority Class Baseline
- Random Forest Classifier
- Extra Trees Classifier

## Features

- Data integration and preprocessing
- Exploratory Data Analysis
- Delivery time prediction
- Poor review risk prediction
- Model evaluation
- Interactive dashboard

## Author

Naman Joshi