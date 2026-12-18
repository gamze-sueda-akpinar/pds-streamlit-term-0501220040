# Predicting Student Dropout and Academic Success

**Course:** Programming for Data Science  
**Student Name:** Gamze Sueda AKPINAR  
**Student Number:** 0501220040  
**Repository:** `pds-streamlit-term-0501220040`

## Live Streamlit App

- **Streamlit Community Cloud:** https://pds-app-term-0501220040-28dbz3a3scqhpg6why5cvh.streamlit.app/

## Project Overview

This is a 6-tab interactive Streamlit classification application built to explore student academic data and predict whether a student will **Dropout**, remain **Enrolled**, or **Graduate** using a Random Forest classifier.

### App Tabs
1. **Data Overview** — Dataset summary, shape, data types, descriptive statistics, and `Target` class distribution.
2. **Data Visualization** — Interactive histogram, box plot of 1st-semester grades by `Target`, and scatter plot of two selected numeric features.
3. **Data Pre-processing** — Missing value check, correlation heatmap, one-hot encoding example, and feature scale check.
4. **Feature Importance** — Train/test split (`80/20`, stratified) and Random Forest feature importance ranking on the training set.
5. **Classification Model** — Scikit-learn `Pipeline` (`ColumnTransformer` + `RandomForestClassifier`), test accuracy, error rate, confusion matrix, and classification report.
6. **Make a Prediction** — Interactive form using the top 10 features to predict a student's outcome and class probabilities.

## Dataset

- **Name:** Predict Students' Dropout and Academic Success
- **Source:** [UCI Machine Learning Repository (Dataset #697)](https://archive.ics.uci.edu/dataset/697)
- **File Location:** `data/students.csv`
- **Description:** Contains 4,424 student records with 36 predictor variables (demographic, socio-economic, macroeconomic, and 1st/2nd semester academic performance) and the target column `Target` (`Dropout`, `Enrolled`, `Graduate`).

## How to Run Locally

1. Clone this repository and navigate into the project folder:
   ```bash
   git clone https://github.com/gamze-sueda-akpinar/pds-streamlit-term-0501220040.git
   cd pds-streamlit-term-0501220040
   ```
2. Install the required packages:
   ```bash
   pip install -r requirements.txt
   ```
3. Run the Streamlit app:
   ```bash
   streamlit run app.py
   ```

## References

- **Dataset:** Realinho, V., Vieira Martins, M., Machado, J., & Baptista, L. (2021). *Predict Students' Dropout and Academic Success*. UCI Machine Learning Repository. DOI: `10.24432/C5MC89` (CC BY 4.0).
- **Streamlit Documentation:** https://docs.streamlit.io
- **scikit-learn Documentation:** https://scikit-learn.org/stable/documentation.html

## AI Use Statement

AI tools were used as a helper for structuring Streamlit tabs, checking scikit-learn Pipeline syntax, and debugging. All code and results were run, reviewed, and verified myself.
