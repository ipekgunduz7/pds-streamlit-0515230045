# Early Warning for Student Dropout — Streamlit Classification App

- **Student:** İpek Gündüz
- **Student number:** 0515230045
- **Course:** Programming for Data Science — Term Project
- **Live app:** https://student-dropout-0515230045.streamlit.app

## Project

University dropout costs students years of their lives and costs institutions and taxpayers
money. This app builds an **end-of-first-year early-warning system**: given a student's
enrolment information and first-year academic results, a **Random Forest** classifier
predicts whether the student will **drop out** or not, so that student-support staff can
step in early.

The app walks through the full workflow in six tabs:

1. **Data Overview**: problem, data preview, data types, `describe()`, class distribution
2. **Visualization**: histogram, box plot, scatter plot and bar chart, each explained
3. **Pre-processing**: missing values, correlation heatmap, one-hot encoding, age binning,
   IQR outlier check, scale check / normalization decision
4. **Feature Importance**: Random Forest importance, chi-squared test, correlation with the
   target (all on the training set), plus top-k feature selection with cross-validation
5. **Model**: stratified 80/20 split, leakage-free scikit-learn Pipeline, accuracy, error rate,
   confusion matrix, comparison with kNN
6. **Prediction**: form for a new student, predicted class and class probabilities

## Dataset

- **Name:** Predict Students' Dropout and Academic Success
- **Creators:** V. Realinho, J. Machado, L. Baptista, M. V. Martins (Polytechnic Institute of Portalegre)
- **Source:** UCI Machine Learning Repository: https://archive.ics.uci.edu/dataset/697/predict+students+dropout+and+academic+success
- **License:** CC BY 4.0
- **Size:** 4,424 students (rows), 36 predictors, no missing values
- **Each row:** one student enrolled in an undergraduate degree (2008/09–2018/19)
- **Original target:** `Target` = Dropout / Enrolled / Graduate
- **Target used:** `Outcome` = Dropout vs. No dropout (Enrolled + Graduate)
- The data file is `data/students.csv` (original `data.csv`, semicolon-separated, unchanged).

## Run locally

```bash
git clone https://github.com/ipekgunduz7/pds-streamlit-0515230045.git
cd pds-streamlit-0515230045
pip install -r requirements.txt
streamlit run app.py
```

The first start takes about 20–60 seconds because the models are trained and then cached.

## Repository structure

```
app.py              Streamlit application
requirements.txt    Python packages
data/students.csv   Dataset
README.md           This file
```

## References

1. Realinho, V., Machado, J., Baptista, L., & Martins, M. V. (2022). Predicting Student Dropout
   and Academic Success. *Data*, 7(11), 146. https://doi.org/10.3390/data7110146
2. UCI Machine Learning Repository: Predict Students' Dropout and Academic Success.
   https://archive.ics.uci.edu/dataset/697/predict+students+dropout+and+academic+success
3. Streamlit documentation: https://docs.streamlit.io
4. scikit-learn documentation (Pipeline, ColumnTransformer, OneHotEncoder, RandomForestClassifier,
   cross_val_score): https://scikit-learn.org/stable/
5. SciPy `chi2_contingency`: https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.chi2_contingency.html
6. Course materials, Programming for Data Science.

## AI Use Statement

I used **Claude (Anthropic)** in this project.

- **Which parts:** Claude suggested the dataset and generated a first version of `app.py`
  (all six tabs), `requirements.txt` and this README, following the project instructions.
- **What I did myself:** I downloaded the dataset, ran the app locally with the real data,
  tested every tab and read through the code and the explanations. When the app crashed with
  a missing-package error (`jinja2`), I reported it and fixed it together with Claude. I created
  the GitHub repository and deployed the app on Streamlit Community Cloud.
- **How I checked the output:** I ran the app with the real data and checked that every tab
  works without errors. I compared the numbers in the explanations with the tables and charts,
  checked that all data-dependent steps (encoding, imputation, feature selection, model) are
  fitted on the training set only, and made sure I can explain each step.
