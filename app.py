"""
Programming for Data Science - Term Project
Predicting Student Dropout with a Random Forest classifier (Streamlit app)

Dataset: Predict Students' Dropout and Academic Success
(Realinho, Machado, Baptista & Martins, UCI Machine Learning Repository, CC BY 4.0)

Run locally:  streamlit run app.py
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import streamlit as st
from scipy.stats import chi2_contingency
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import (accuracy_score, classification_report,
                             confusion_matrix)
from sklearn.model_selection import (StratifiedKFold, cross_val_score,
                                     train_test_split)
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# ---------------------------------------------------------------------------
# 0. Settings and constants
# ---------------------------------------------------------------------------
st.set_page_config(page_title="Student Dropout Prediction", page_icon="🎓", layout="wide")
sns.set_theme(style="whitegrid")

DATA_PATH = Path(__file__).parent / "data" / "students.csv"   # relative path -> works on Streamlit Cloud
RANDOM_STATE = 42
TEST_SIZE = 0.2
ORIGINAL_TARGET = "Target"          # Dropout / Enrolled / Graduate (original 3 classes)
TARGET = "Outcome"                  # our binary target: Dropout vs. No dropout
POS, NEG = "Dropout", "No dropout"
DATASET_URL = "https://archive.ics.uci.edu/dataset/697/predict+students+dropout+and+academic+success"
PAPER_URL = "https://doi.org/10.3390/data7110146"

# Columns that are numbers in the file but are really category CODES (no order, no distance)
NOMINAL = ["Marital status", "Application mode", "Course", "Previous qualification",
           "Nationality", "Mother's qualification", "Father's qualification",
           "Mother's occupation", "Father's occupation"]
# 0/1 yes-no columns
BINARY = ["Daytime/evening attendance", "Displaced", "Educational special needs", "Debtor",
          "Tuition fees up to date", "Gender", "Scholarship holder", "International"]

# Readable labels for some codes (from the UCI variable table)
CODE_LABELS = {
    "Marital status": {1: "Single", 2: "Married", 3: "Widower", 4: "Divorced",
                       5: "Facto union", 6: "Legally separated"},
    "Course": {33: "Biofuel Production Technologies", 171: "Animation and Multimedia Design",
               8014: "Social Service (evening)", 9003: "Agronomy", 9070: "Communication Design",
               9085: "Veterinary Nursing", 9119: "Informatics Engineering", 9130: "Equinculture",
               9147: "Management", 9238: "Social Service", 9254: "Tourism", 9500: "Nursing",
               9556: "Oral Hygiene", 9670: "Advertising and Marketing Management",
               9773: "Journalism and Communication", 9853: "Basic Education",
               9991: "Management (evening)"},
    "Gender": {1: "Male", 0: "Female"},
    "Daytime/evening attendance": {1: "Daytime", 0: "Evening"},
}

DESCRIPTIONS = {
    "Marital status": "Marital status of the student (code)",
    "Application mode": "How the student applied (e.g. 1st phase general contingent, over-23 exam; code)",
    "Application order": "Preference rank of the course in the application (0 = first choice)",
    "Course": "Degree programme (code)",
    "Daytime/evening attendance": "1 = daytime, 0 = evening classes",
    "Previous qualification": "Type of education completed before university (code)",
    "Previous qualification (grade)": "Grade of the previous qualification (0-200)",
    "Nationality": "Nationality (code)",
    "Mother's qualification": "Education level of the mother (code)",
    "Father's qualification": "Education level of the father (code)",
    "Mother's occupation": "Occupation of the mother (code)",
    "Father's occupation": "Occupation of the father (code)",
    "Admission grade": "University admission grade (0-200)",
    "Displaced": "1 = student lives away from home",
    "Educational special needs": "1 = student has special educational needs",
    "Debtor": "1 = student owes money to the institution",
    "Tuition fees up to date": "1 = tuition fees are paid on time",
    "Gender": "1 = male, 0 = female",
    "Scholarship holder": "1 = student has a scholarship",
    "Age at enrollment": "Age when the student enrolled",
    "International": "1 = international student",
    "Unemployment rate": "Portuguese unemployment rate (%) in the enrolment year",
    "Inflation rate": "Portuguese inflation rate (%) in the enrolment year",
    "GDP": "Portuguese GDP growth (%) in the enrolment year",
}
for _sem in ["1st", "2nd"]:
    DESCRIPTIONS.update({
        f"Curricular units {_sem} sem (credited)": f"Course units credited (recognised) in the {_sem} semester",
        f"Curricular units {_sem} sem (enrolled)": f"Course units the student enrolled in ({_sem} semester)",
        f"Curricular units {_sem} sem (evaluations)": f"Number of exams/evaluations taken ({_sem} semester)",
        f"Curricular units {_sem} sem (approved)": f"Number of course units passed ({_sem} semester)",
        f"Curricular units {_sem} sem (grade)": f"Average grade in the {_sem} semester (0-20)",
        f"Curricular units {_sem} sem (without evaluations)": f"Units with no evaluation ({_sem} semester)",
    })


def code_label(col, value):
    """Readable text for a coded value (falls back to the code itself)."""
    if col in BINARY and col not in CODE_LABELS:
        return {1: "Yes", 0: "No"}.get(int(value), str(value))
    return CODE_LABELS.get(col, {}).get(int(value), f"Code {value}")


def show(fig):
    """Display a matplotlib figure and free its memory."""
    st.pyplot(fig)
    plt.close(fig)


# ---------------------------------------------------------------------------
# 1. Data loading (cached)
# ---------------------------------------------------------------------------
@st.cache_data
def load_data():
    df = pd.read_csv(DATA_PATH, sep=";")
    if df.shape[1] == 1:                          # file was saved with commas instead
        df = pd.read_csv(DATA_PATH)
    df.columns = df.columns.str.strip()           # some original names end with a hidden tab
    df = df.rename(columns={"Nacionality": "Nationality"})   # typo in the original file
    # Binary target: we want an early-warning system for dropout
    df[TARGET] = np.where(df[ORIGINAL_TARGET] == "Dropout", POS, NEG)
    return df


df = load_data()
FEATURES = [c for c in df.columns if c not in (ORIGINAL_TARGET, TARGET)]  # target never used as predictor
NOMINAL = [c for c in NOMINAL if c in FEATURES]
BINARY = [c for c in BINARY if c in FEATURES]
NUMERIC = [c for c in FEATURES if c not in NOMINAL + BINARY]
AGE = "Age at enrollment"


def var_type(col):
    if col in NOMINAL:
        return "Categorical (nominal code)"
    if col in BINARY:
        return "Binary (0/1)"
    return "Numeric"


# ---------------------------------------------------------------------------
# 2. Train/test split - done ONCE, before any step that learns from the data
# ---------------------------------------------------------------------------
@st.cache_data
def split_data(data):
    X = data[FEATURES]
    y = (data[TARGET] == POS).astype(int)          # 1 = Dropout, 0 = No dropout
    return train_test_split(X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y)


X_train, X_test, y_train, y_test = split_data(df)


def make_preprocessor(features, scale=False):
    """Builds the pre-processing part of the Pipeline for a given list of features.
    Everything here is fitted on the training data only when the Pipeline is fitted."""
    num = [c for c in features if c in NUMERIC]
    binary = [c for c in features if c in BINARY]
    nom = [c for c in features if c in NOMINAL]
    num_steps = [("impute", SimpleImputer(strategy="median"))]
    if scale:
        num_steps.append(("scale", StandardScaler()))
    transformers = []
    if num:
        transformers.append(("num", Pipeline(num_steps), num))
    if binary:
        transformers.append(("bin", SimpleImputer(strategy="most_frequent"), binary))
    if nom:
        transformers.append(("cat", Pipeline([
            ("impute", SimpleImputer(strategy="most_frequent")),
            # min_frequency groups rare codes; handle_unknown='ignore' for unseen codes
            ("onehot", OneHotEncoder(handle_unknown="ignore", min_frequency=20, sparse_output=False)),
        ]), nom))
    return ColumnTransformer(transformers)


def make_rf(features, n_estimators=300):
    return Pipeline([
        ("prep", make_preprocessor(features)),
        ("classifier", RandomForestClassifier(n_estimators=n_estimators, random_state=RANDOM_STATE,
                                              class_weight="balanced", n_jobs=-1)),
    ])


def make_knn(features):
    return Pipeline([
        ("prep", make_preprocessor(features, scale=True)),   # kNN NEEDS scaling
        ("classifier", KNeighborsClassifier(n_neighbors=15)),
    ])


# ---------------------------------------------------------------------------
# 3. Feature importance (training set only) - cached
# ---------------------------------------------------------------------------
@st.cache_resource
def rf_importance():
    """Random Forest importance on the TRAINING set. One-hot columns of the same
    original variable are summed so that every original variable gets one score."""
    model = make_rf(FEATURES).fit(X_train, y_train)
    prep = model.named_steps["prep"]
    names = prep.get_feature_names_out()
    imp = model.named_steps["classifier"].feature_importances_
    scores = {}
    for name, value in zip(names, imp):
        block, col = name.split("__", 1)
        if block == "cat":   # e.g. "Course_9500" -> "Course"
            col = max((c for c in NOMINAL if col.startswith(c + "_")), key=len)
        scores[col] = scores.get(col, 0) + value
    return pd.Series(scores).sort_values(ascending=False)


AGE_BINS = [0, 20, 25, 35, 200]
AGE_LABELS = ["17-20", "21-25", "26-35", "36+"]


def age_groups(age):
    # fixed, domain-based bins -> no information learned from the data -> leakage-safe
    return pd.cut(age, bins=AGE_BINS, labels=AGE_LABELS)


@st.cache_data
def chi2_table():
    """Chi-squared test of independence between each categorical predictor and the
    target, computed on the TRAINING set only."""
    data = X_train.copy()
    data["Age group"] = age_groups(data[AGE])
    rows = []
    for col in NOMINAL + BINARY + ["Age group"]:
        x = data[col].astype(str)
        rare = x.value_counts(normalize=True) < 0.01          # merge very rare codes
        x = x.where(~x.isin(rare[rare].index), "Other")
        table = pd.crosstab(x, y_train)
        chi2, p, dof, _ = chi2_contingency(table)
        cramers_v = np.sqrt(chi2 / (table.values.sum() * (min(table.shape) - 1)))
        rows.append({"Feature": col, "Chi2": chi2, "p-value": p, "Cramer's V": cramers_v})
    return pd.DataFrame(rows).sort_values("Chi2", ascending=False).reset_index(drop=True)


@st.cache_data
def target_correlation():
    """Pearson correlation (point-biserial) of numeric predictors with the 0/1 target (TRAINING set)."""
    corr = X_train[NUMERIC].corrwith(y_train)
    return corr.reindex(corr.abs().sort_values(ascending=False).index)


K_CANDIDATES = [5, 8, 10, 15, 20]


@st.cache_resource
def select_k():
    """Chooses how many top features to keep with 5-fold cross-validation on the
    TRAINING set (the test set is not touched, so the choice is not biased)."""
    ranking = rf_importance().index.tolist()
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    results = []
    for k in K_CANDIDATES + [len(ranking)]:
        feats = ranking[:k]
        scores = cross_val_score(make_rf(feats, n_estimators=150), X_train[feats], y_train,
                                 cv=cv, scoring="accuracy")
        results.append({"k (top features)": k, "CV accuracy": scores.mean(), "CV std": scores.std()})
    res = pd.DataFrame(results)
    best = res["CV accuracy"].max()
    # smallest k whose accuracy is within 1 percentage point of the best -> simpler model, same quality
    k_final = int(res.loc[res["CV accuracy"] >= best - 0.01, "k (top features)"].min())
    return res, k_final, ranking[:k_final]


# ---------------------------------------------------------------------------
# 4. Final models (trained on the training set, evaluated once on the test set)
# ---------------------------------------------------------------------------
@st.cache_resource
def train_models():
    _, k_final, selected = select_k()
    final = make_rf(selected).fit(X_train[selected], y_train)
    full = make_rf(FEATURES).fit(X_train, y_train)
    knn = make_knn(selected).fit(X_train[selected], y_train)
    out = {
        "model": final,
        "selected": selected,
        "pred": final.predict(X_test[selected]),
        "acc": accuracy_score(y_test, final.predict(X_test[selected])),
        "acc_full": accuracy_score(y_test, full.predict(X_test)),
        "acc_knn": accuracy_score(y_test, knn.predict(X_test[selected])),
        "acc_train": accuracy_score(y_train, final.predict(X_train[selected])),
    }
    return out


with st.spinner("Training the models (only the first time the app starts)..."):
    M = train_models()
model, SELECTED = M["model"], M["selected"]
ACC = M["acc"]
ERR = 1 - ACC

# ---------------------------------------------------------------------------
# Sidebar - model performance always visible
# ---------------------------------------------------------------------------
with st.sidebar:
    st.header("📊 Model performance")
    st.caption("Random Forest, evaluated on the held-out test set")
    st.metric("Test accuracy", f"{ACC:.1%}")
    st.metric("Test error rate (1 - accuracy)", f"{ERR:.1%}")
    st.write(f"**Features used:** {len(SELECTED)} of {len(FEATURES)}")
    st.write(f"**Train / test:** {len(X_train)} / {len(X_test)} students")
    st.divider()
    st.caption(f"Data: [UCI ML Repository]({DATASET_URL}) · CC BY 4.0")

# ---------------------------------------------------------------------------
# Title and tabs
# ---------------------------------------------------------------------------
st.title("🎓 Early Warning for Student Dropout")
st.write("Can we tell, by the end of the first year, which university students are at risk "
         "of dropping out? This app walks through the whole data science workflow on a real "
         "dataset of Portuguese higher-education students.")

tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs([
    "1 · Data Overview", "2 · Visualization", "3 · Pre-processing",
    "4 · Feature Importance", "5 · Model", "6 · Prediction"])

# ===========================================================================
# TAB 1 - DATA OVERVIEW
# ===========================================================================
with tab1:
    st.header("Data Overview")
    left, right = st.columns([3, 2])
    with left:
        st.subheader("The problem and why it matters")
        st.markdown(f"""
**Dataset:** *Predict Students' Dropout and Academic Success* - Realinho, Machado, Baptista &
Martins (2022), Polytechnic Institute of Portalegre, Portugal.
Source: [UCI Machine Learning Repository]({DATASET_URL}) · paper: [Data 7(11), 146]({PAPER_URL}) ·
licence: CC BY 4.0.

**Why it matters today:** university dropout wastes years of a young person's life, public
money and family savings, and reduces the number of qualified graduates a country needs.
Reducing early leaving from education is an explicit EU education target, and universities
increasingly use *learning analytics* to find students who need help **before** they leave.

**Who benefits:** student-support / tutoring offices and academic advisors can use the
classifier as an *early-warning system*: students flagged as "Dropout" after the first year
can be offered tutoring, financial counselling or mentoring. The model supports - it does
not replace - a human advisor's decision.
""")
    with right:
        st.subheader("What is in the data?")
        st.markdown(f"""
- **Each row** = one student enrolled in an undergraduate degree (academic years
  2008/09 - 2018/19).
- **Predictive variables ({len(FEATURES)}):** information known at enrolment (demographics,
  socio-economic background, previous education, admission grade), academic results of the
  1st and 2nd semester, and macro-economic indicators.
- **Original target `Target`:** student's status at the end of the normal course duration -
  *Dropout*, *Enrolled* (still studying) or *Graduate*.
- **Our target `Outcome`:** **Dropout** vs. **No dropout** (Enrolled + Graduate).
""")
        st.info("**Why binary?** The practical question for an advisor is *\"is this student "
                "going to drop out?\"*. Students who are still enrolled and those who graduated "
                "have both stayed in the system, so we merge them. The small and fuzzy "
                "'Enrolled' class would otherwise be hard to predict and less useful.")

    st.subheader("Data preview")
    st.dataframe(df.head(20), width="stretch")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Rows (students)", df.shape[0])
    c2.metric("Columns", df.shape[1] - 1, help="36 predictors + original target")
    c3.metric("Predictors", len(FEATURES))
    c4.metric("Missing values", int(df.isna().sum().sum()))
    st.caption("Note: the original file names the column 'Nacionality'; we renamed it to 'Nationality'.")

    st.subheader("Variables: types and meaning")
    var_table = pd.DataFrame({
        "Variable": FEATURES,
        "pandas dtype": [str(df[c].dtype) for c in FEATURES],
        "Role / type": [var_type(c) for c in FEATURES],
        "Description": [DESCRIPTIONS.get(c, "") for c in FEATURES],
    })
    st.dataframe(var_table, width="stretch", hide_index=True, height=350)
    st.caption("All columns are stored as numbers, but the 9 'nominal code' columns are categories "
               "(e.g. Course 9500 = Nursing). They are treated as categorical in Tab 3.")

    st.subheader("Summary statistics - describe()")
    st.dataframe(df[FEATURES].describe().T.round(2), width="stretch")

    st.subheader("Class distribution of the target")
    c1, c2 = st.columns(2)
    with c1:
        counts3 = df[ORIGINAL_TARGET].value_counts()
        fig, ax = plt.subplots(figsize=(5, 3.2))
        sns.barplot(x=counts3.index, y=counts3.values, ax=ax,
                    palette=["#4C72B0", "#C44E52", "#8C8C8C"], hue=counts3.index, legend=False)
        ax.set_title("Original target (3 classes)")
        ax.set_xlabel("Status at end of course")
        ax.set_ylabel("Number of students")
        for i, v in enumerate(counts3.values):
            ax.text(i, v, f"{v}\n({v / len(df):.0%})", ha="center", va="bottom", fontsize=8)
        ax.set_ylim(0, counts3.max() * 1.25)
        show(fig)
    with c2:
        counts2 = df[TARGET].value_counts()
        fig, ax = plt.subplots(figsize=(5, 3.2))
        sns.barplot(x=counts2.index, y=counts2.values, ax=ax,
                    palette={POS: "#C44E52", NEG: "#4C72B0"}, hue=counts2.index, legend=False)
        ax.set_title("Our target (binary)")
        ax.set_xlabel("Outcome")
        ax.set_ylabel("Number of students")
        for i, v in enumerate(counts2.values):
            ax.text(i, v, f"{v}\n({v / len(df):.0%})", ha="center", va="bottom", fontsize=8)
        ax.set_ylim(0, counts2.max() * 1.25)
        show(fig)
    drop_share = (df[TARGET] == POS).mean()
    st.write(f"About **{drop_share:.0%}** of the students dropped out. The classes are moderately "
             f"imbalanced, so a model that always says 'No dropout' would already reach "
             f"**{1 - drop_share:.0%}** accuracy - this is the baseline our model must clearly beat. "
             f"We therefore use a **stratified** train/test split and `class_weight='balanced'`.")

# ===========================================================================
# TAB 2 - VISUALIZATION
# ===========================================================================
PALETTE = {POS: "#C44E52", NEG: "#4C72B0"}

with tab2:
    st.header("Data Visualization")
    st.caption("Exploration only - charts use the whole dataset; nothing here changes the data used by the model.")

    # --- Chart 1: histogram ------------------------------------------------
    st.subheader("1 · Histogram - Age at enrollment")
    c1, c2 = st.columns([3, 2])
    with c1:
        fig, ax = plt.subplots(figsize=(7, 3.8))
        sns.histplot(data=df, x=AGE, hue=TARGET, bins=30, multiple="stack", palette=PALETTE, ax=ax)
        ax.set_title("Distribution of age at enrollment by outcome")
        ax.set_xlabel("Age at enrollment (years)")
        ax.set_ylabel("Number of students")
        show(fig)
    with c2:
        age = df[AGE]
        young = df[age <= 20]
        older = df[age > 25]
        st.markdown(f"""
**What it shows:** how old students are when they start, split by outcome.

**Observation:** the distribution is strongly **right-skewed** (skewness = {age.skew():.2f}):
median age is {age.median():.0f}, but there is a long tail of mature students up to
{age.max():.0f}. The dropout rate is **{(young[TARGET] == POS).mean():.0%}** for students aged
≤ 20 but **{(older[TARGET] == POS).mean():.0%}** for students older than 25.

**Meaning for classification:** age carries signal - older students (often working, with
families) are at higher risk. The skew suggests age groups (Tab 3) are a natural way to look at it.
""")

    # --- Chart 2: box plot -------------------------------------------------
    st.subheader("2 · Box plot - Approved course units in the 2nd semester")
    var_box = "Curricular units 2nd sem (approved)"
    c1, c2 = st.columns([3, 2])
    with c1:
        fig, ax = plt.subplots(figsize=(7, 3.8))
        sns.boxplot(data=df, x=TARGET, y=var_box, hue=TARGET, palette=PALETTE, ax=ax,
                    order=[NEG, POS], legend=False)
        ax.set_title("Course units passed in the 2nd semester by outcome")
        ax.set_xlabel("Outcome")
        ax.set_ylabel("Units passed (2nd semester)")
        show(fig)
    with c2:
        med = df.groupby(TARGET)[var_box].median()
        zero_drop = (df.loc[df[TARGET] == POS, var_box] == 0).mean()
        zero_stay = (df.loc[df[TARGET] == NEG, var_box] == 0).mean()
        st.markdown(f"""
**What it shows:** the distribution of the number of course units a student passed in the
2nd semester, for each outcome.

**Observation:** students who did not drop out passed a median of **{med[NEG]:.0f}** units,
dropouts only **{med[POS]:.0f}**. **{zero_drop:.0%}** of dropouts passed *no* unit at all,
compared with {zero_stay:.0%} of the others. The boxes barely overlap; a few high values
are outliers (students taking many units).

**Meaning for classification:** academic progress in the first year separates the classes
very well - we expect it to be one of the strongest predictors.
""")

    # --- Chart 3: scatter plot ---------------------------------------------
    st.subheader("3 · Scatter plot - 1st vs. 2nd semester average grade")
    g1, g2 = "Curricular units 1st sem (grade)", "Curricular units 2nd sem (grade)"
    c1, c2 = st.columns([3, 2])
    with c1:
        fig, ax = plt.subplots(figsize=(7, 4.2))
        sns.scatterplot(data=df.sample(frac=1, random_state=RANDOM_STATE), x=g1, y=g2, hue=TARGET,
                        palette=PALETTE, alpha=0.45, s=18, ax=ax, edgecolor=None)
        ax.set_title("Average grade: 1st vs. 2nd semester")
        ax.set_xlabel("1st semester average grade (0-20)")
        ax.set_ylabel("2nd semester average grade (0-20)")
        show(fig)
    with c2:
        both_zero = (df[g1] == 0) & (df[g2] == 0)
        r = df[[g1, g2]].corr().iloc[0, 1]
        st.markdown(f"""
**What it shows:** each dot is a student; position = average grade in the two semesters,
colour = outcome.

**Observation:** the grades of the two semesters are strongly related (r = {r:.2f}). A
separate cluster sits at **(0, 0)**: {both_zero.sum()} students with no grade at all, and
**{(df.loc[both_zero, TARGET] == POS).mean():.0%}** of them dropped out. Among students with
grades, dropouts are more frequent in the lower-left area.

**Meaning for classification:** a 0 grade means "no exam passed / did not attend" rather
than a real low grade - a strong dropout signal. The high correlation between the two
semesters means these features are partly **redundant** (see the heatmap in Tab 3).
""")

    # --- Chart 4: categorical variable vs target --------------------------
    st.subheader("4 · Bar chart - Dropout rate by financial situation")
    c1, c2 = st.columns([3, 2])
    fin_cols = ["Tuition fees up to date", "Debtor", "Scholarship holder"]
    rates = []
    for col in fin_cols:
        for v in [0, 1]:
            sub = df[df[col] == v]
            rates.append({"Variable": col, "Value": "Yes" if v == 1 else "No",
                          "Dropout rate": (sub[TARGET] == POS).mean(), "n": len(sub)})
    rates = pd.DataFrame(rates)
    with c1:
        fig, ax = plt.subplots(figsize=(7, 3.8))
        sns.barplot(data=rates, x="Variable", y="Dropout rate", hue="Value",
                    palette={"Yes": "#55A868", "No": "#8172B2"}, ax=ax)
        ax.set_title("Share of students who dropped out")
        ax.set_xlabel("")
        ax.set_ylabel("Dropout rate")
        ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
        show(fig)
    with c2:
        def rate(col, v):
            mask = (rates["Variable"] == col) & (rates["Value"] == v)
            return rates.loc[mask, "Dropout rate"].iloc[0]
        st.markdown(f"""
**What it shows:** the share of dropouts for students with/without each financial condition.

**Observation:** students whose tuition fees are **not** up to date drop out at a rate of
**{rate('Tuition fees up to date', 'No'):.0%}** vs. {rate('Tuition fees up to date', 'Yes'):.0%}.
Debtors: {rate('Debtor', 'Yes'):.0%} vs. {rate('Debtor', 'No'):.0%}. Scholarship holders drop
out less often ({rate('Scholarship holder', 'Yes'):.0%} vs. {rate('Scholarship holder', 'No'):.0%}).

**Meaning for classification:** financial difficulties are a clear risk factor - the binary
financial variables should be useful, and they suggest concrete support actions.
""")

    # --- Optional explorer -------------------------------------------------
    with st.expander("🔎 Explore any numeric variable yourself"):
        c1, c2 = st.columns(2)
        var = c1.selectbox("Variable", NUMERIC, index=NUMERIC.index("Admission grade") if "Admission grade" in NUMERIC else 0)
        kind = c2.radio("Chart type", ["Histogram", "Box plot"], horizontal=True)
        fig, ax = plt.subplots(figsize=(7, 3.5))
        if kind == "Histogram":
            sns.histplot(data=df, x=var, hue=TARGET, bins=30, palette=PALETTE, ax=ax, element="step")
            ax.set_ylabel("Number of students")
        else:
            sns.boxplot(data=df, x=TARGET, y=var, hue=TARGET, palette=PALETTE, ax=ax, legend=False)
            ax.set_xlabel("Outcome")
        ax.set_title(f"{var} by outcome")
        show(fig)
        m = df.groupby(TARGET)[var].median()
        st.write(f"Median - Dropout: **{m[POS]:.2f}**, No dropout: **{m[NEG]:.2f}**. "
                 f"Skewness: {df[var].skew():.2f}.")

# ===========================================================================
# TAB 3 - PRE-PROCESSING
# ===========================================================================
with tab3:
    st.header("Data Pre-processing")
    st.warning("**Data leakage rule.** The techniques are *demonstrated* here on the whole dataset "
               "to understand the data. For the model, every step that learns from the data "
               "(imputer, encoder, scaler, bins from quantiles, feature selection) is placed in a "
               "scikit-learn **Pipeline** and fitted on the **training set only** (Tab 5).")

    # --- 3.1 Missing values -------------------------------------------------
    st.subheader("3.1 Missing values and duplicates")
    na = df[FEATURES].isna().sum()
    c1, c2 = st.columns([2, 3])
    with c1:
        st.dataframe(na.rename("Missing values").to_frame().head(12), width="stretch")
        st.caption(f"... showing 12 of {len(FEATURES)} columns")
    with c2:
        if na.sum() == 0:
            st.success(f"**The dataset has no missing values** (0 of {df[FEATURES].size:,} cells). "
                       f"Duplicate rows: {df.duplicated().sum()}.")
        else:
            st.warning(f"{na.sum()} missing values found.")
        st.markdown("""
No imputation is needed for the training data. We still include a `SimpleImputer`
(median for numeric, most frequent for categorical) **inside the Pipeline**: it learns its fill
values from the training set only and protects the app if a value is ever missing in new data.
""")

    # --- 3.2 Correlation --------------------------------------------------
    st.subheader("3.2 Correlation analysis of numeric variables")
    corr = df[NUMERIC].corr()
    c1, c2 = st.columns([3, 2])
    with c1:
        short = {c: c.replace("Curricular units ", "CU ").replace(" sem ", " ") for c in NUMERIC}
        fig, ax = plt.subplots(figsize=(9, 7.5))
        sns.heatmap(corr.rename(index=short, columns=short), cmap="coolwarm", center=0, vmin=-1, vmax=1,
                    annot=True, fmt=".1f", annot_kws={"size": 6}, ax=ax, cbar_kws={"label": "Pearson r"})
        ax.set_title("Correlation heatmap of numeric predictors (CU = curricular units)")
        ax.tick_params(labelsize=7)
        show(fig)
    with c2:
        pairs = (corr.where(np.triu(np.ones(corr.shape, dtype=bool), k=1)).stack()
                 .rename("r").reset_index())
        pairs.columns = ["Variable 1", "Variable 2", "r"]
        pairs = pairs.reindex(pairs["r"].abs().sort_values(ascending=False).index)
        strong = pairs[pairs["r"].abs() >= 0.7]
        st.write(f"**Strongly correlated pairs (|r| ≥ 0.7): {len(strong)}**")
        st.dataframe(strong.round(2).head(12), width="stretch", hide_index=True)
        st.markdown("""
**Interpretation:** the strongest pairs are the *same* measure in the 1st and the 2nd semester
(units enrolled, approved, grade) and related measures within a semester (enrolled ↔ approved).
A student who does well in the 1st semester usually does well in the 2nd. These variables are
therefore partly **redundant**. Random Forest copes with redundancy (it does not break like
linear models), but importance gets shared between correlated twins - we keep this in mind when
reading Tab 4. Macro-economic variables are almost unrelated to the student variables.
""")

    # --- 3.3 Encoding --------------------------------------------------------
    st.subheader("3.3 Encoding of categorical variables (one-hot)")
    st.markdown("""
Nine columns (Course, Application mode, parents' occupation, ...) are stored as **integer codes**.
If we fed them to a model as numbers, it would assume that Course 9500 (Nursing) is "bigger"
than Course 33 (Biofuel) - which is meaningless. We therefore **one-hot encode** them: one 0/1
column per category. Rare codes (fewer than 20 training students) are grouped into one
"infrequent" column to avoid dozens of almost-empty columns, and `handle_unknown='ignore'`
handles codes never seen in training.
""")
    enc_demo = OneHotEncoder(handle_unknown="ignore", min_frequency=20, sparse_output=False)
    enc_demo.fit(X_train[["Course"]])                       # fitted on training data
    sample = X_test[["Course"]].head(5)
    after = pd.DataFrame(enc_demo.transform(sample), columns=enc_demo.get_feature_names_out(),
                         index=sample.index).astype(int)
    c1, c2 = st.columns([1, 3])
    with c1:
        st.write("**Before** (code)")
        st.dataframe(sample.assign(Name=sample["Course"].map(lambda v: code_label("Course", v))),
                     width="stretch")
    with c2:
        st.write("**After** (one-hot columns, encoder fitted on the training set)")
        st.dataframe(after, width="stretch")
    enc_all = OneHotEncoder(handle_unknown="ignore", min_frequency=20, sparse_output=False).fit(X_train[NOMINAL])
    n_after = len(enc_all.get_feature_names_out())
    raw_levels = sum(X_train[c].nunique() for c in NOMINAL)
    st.write(f"For all 9 nominal variables: **{raw_levels} distinct codes → {n_after} one-hot columns** "
             f"after grouping rare codes. Binary 0/1 columns are already numeric and are kept as they are.")

    # --- 3.4 Discretization ---------------------------------------------------
    st.subheader("3.4 Discretization (binning) of age")
    c1, c2 = st.columns([3, 2])
    df_age = df[[AGE, TARGET]].copy()
    df_age["Age group"] = age_groups(df_age[AGE])
    with c1:
        fig, axes = plt.subplots(1, 2, figsize=(9, 3.4))
        sns.histplot(df_age[AGE], bins=30, ax=axes[0], color="#8C8C8C")
        axes[0].set_title("Before: age (continuous)")
        axes[0].set_xlabel("Age at enrollment")
        axes[0].set_ylabel("Number of students")
        grp = df_age.groupby("Age group", observed=False)[TARGET].apply(lambda s: (s == POS).mean())
        sns.barplot(x=grp.index.astype(str), y=grp.values, ax=axes[1], color="#C44E52")
        axes[1].set_title("After: dropout rate per age group")
        axes[1].set_xlabel("Age group")
        axes[1].set_ylabel("Dropout rate")
        axes[1].yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
        fig.tight_layout()
        show(fig)
    with c2:
        st.dataframe(df_age["Age group"].value_counts().sort_index().rename("Students"),
                     width="stretch")
        st.markdown("""
Age is very skewed, so we group it into **life-stage bins**: typical school-leavers (17-20),
young adults (21-25), adults (26-35) and mature students (36+). The edges are **fixed and
domain-based** - they are not learned from the data, so they cannot leak test information.
The grouped version shows the risk pattern much more clearly and is used for the chi-squared
test in Tab 4. (The model itself keeps the original age, because a tree can find its own split
points.)
""")

    # --- 3.5 Outliers ---------------------------------------------------------
    st.subheader("3.5 Outlier detection (IQR rule)")
    q1, q3 = df[NUMERIC].quantile(0.25), df[NUMERIC].quantile(0.75)
    iqr = q3 - q1
    out_counts = ((df[NUMERIC] < q1 - 1.5 * iqr) | (df[NUMERIC] > q3 + 1.5 * iqr)).sum()
    out_counts = out_counts[out_counts > 0].sort_values(ascending=False)
    c1, c2 = st.columns([2, 3])
    with c1:
        st.dataframe(out_counts.rename("Outliers (IQR)").head(10), width="stretch")
    with c2:
        st.markdown(f"""
The IQR rule flags values below Q1 − 1.5·IQR or above Q3 + 1.5·IQR. Most flags come from
age (mature students), the number of units (students with heavier study plans) and 0 grades.

**Decision: we keep the outliers.** They are real, plausible students, not errors (the data
authors already removed anomalies), and they carry exactly the information we need - e.g. a
0 grade or an unusual age is a risk signal. Random Forest splits on thresholds and is robust to
extreme values, so no capping is necessary.
""")

    # --- 3.6 Scale check -----------------------------------------------------
    st.subheader("3.6 Scale check - do we need normalization?")
    rng_table = df[NUMERIC].describe().T[["min", "max", "mean", "std"]]
    rng_table["range"] = rng_table["max"] - rng_table["min"]
    c1, c2 = st.columns([3, 2])
    with c1:
        st.dataframe(rng_table.sort_values("range", ascending=False).round(2), width="stretch", height=300)
    with c2:
        st.markdown(f"""
The numeric variables live on **very different scales**: admission grade ranges up to
{df['Admission grade'].max():.0f}, semester grades are 0-20, unit counts are small integers
and GDP growth is around zero (even negative).

**Decision:** our model is a **Random Forest**. Trees split one variable at a time on a
threshold ("grade < 10?"), so the scale of a variable does not change the result →
**no normalization is needed**.

For comparison we also train a **kNN** model in Tab 5. kNN is distance-based: without scaling,
admission grade (range ≈ {rng_table.loc['Admission grade', 'range']:.0f}) would dominate the
distance and GDP (range ≈ {rng_table.loc['GDP', 'range']:.1f}) would be ignored. There we use
`StandardScaler` **inside the Pipeline**, fitted on the training set only.
""")
    st.write("**Demonstration - z-score standardization (fitted on the training set):**")
    demo_cols = ["Admission grade", "Curricular units 1st sem (grade)", "GDP"]
    scaler = StandardScaler().fit(X_train[demo_cols])
    before = X_test[demo_cols].describe().T[["mean", "std", "min", "max"]]
    after = pd.DataFrame(scaler.transform(X_test[demo_cols]), columns=demo_cols).describe().T[["mean", "std", "min", "max"]]
    c1, c2 = st.columns(2)
    c1.write("Before (test set, raw)")
    c1.dataframe(before.round(2), width="stretch")
    c2.write("After (test set, scaled with training mean/std)")
    c2.dataframe(after.round(2), width="stretch")
    st.caption("After scaling, all three variables are on a comparable scale (mean ≈ 0, std ≈ 1). "
               "The test set's mean is not exactly 0 because it was scaled with the *training* statistics - "
               "exactly what avoiding data leakage looks like.")

# ===========================================================================
# TAB 4 - FEATURE IMPORTANCE & SELECTION
# ===========================================================================
with tab4:
    st.header("Feature Importance & Selection")
    st.markdown(f"""
All scores below are computed on the **training set only** ({len(X_train)} students). We use
three techniques because our data has both numeric and categorical variables:

| Technique | Applied to | Why |
|---|---|---|
| **Random Forest importance** | all {len(FEATURES)} predictors | uses the same algorithm as our model and works with every variable type |
| **Chi-squared test** | categorical & binary predictors (+ age groups) | tests whether a category and the outcome are independent |
| **Correlation coefficient** | numeric predictors | strength and direction of the linear relation with the 0/1 target |
""")

    imp = rf_importance()
    st.subheader("4.1 Random Forest feature importance")
    c1, c2 = st.columns([3, 2])
    with c1:
        top = imp.head(20)
        fig, ax = plt.subplots(figsize=(7, 6))
        colors = ["#C44E52" if c in SELECTED else "#8C8C8C" for c in top.index]
        ax.barh(top.index[::-1], top.values[::-1], color=colors[::-1])
        ax.set_title("Top 20 features - Random Forest importance (training set)")
        ax.set_xlabel("Mean decrease in impurity (sum over one-hot columns)")
        ax.tick_params(axis="y", labelsize=8)
        show(fig)
        st.caption(f"Red = the {len(SELECTED)} features selected for the final model (see 4.4).")
    with c2:
        imp_table = imp.rename("Importance").to_frame()
        imp_table["Rank"] = range(1, len(imp_table) + 1)
        imp_table["Type"] = [var_type(c) for c in imp_table.index]
        st.dataframe(imp_table[["Rank", "Importance", "Type"]].round(4), width="stretch", height=420)

    st.subheader("4.2 Chi-squared test (categorical predictors)")
    chi = chi2_table()
    c1, c2 = st.columns([3, 2])
    with c1:
        fig, ax = plt.subplots(figsize=(7, 4.5))
        ax.barh(chi["Feature"][::-1], chi["Chi2"][::-1], color="#4C72B0")
        ax.set_title("Chi-squared statistic vs. outcome (training set)")
        ax.set_xlabel("Chi-squared statistic (higher = stronger dependence)")
        ax.tick_params(axis="y", labelsize=8)
        show(fig)
    with c2:
        chi_show = chi.copy()
        chi_show["p-value"] = chi_show["p-value"].map(lambda p: f"{p:.1e}")
        chi_show["Significant (p<0.05)"] = chi["p-value"] < 0.05
        st.dataframe(chi_show.round(3), width="stretch", hide_index=True, height=420)
        st.caption("Cramér's V (0-1) is an effect size that does not depend on the number of categories. "
                   "Codes with < 1% of students were merged into 'Other' so the test is valid.")

    st.subheader("4.3 Correlation with the target (numeric predictors)")
    tc = target_correlation()
    c1, c2 = st.columns([3, 2])
    with c1:
        fig, ax = plt.subplots(figsize=(7, 5))
        ax.barh(tc.index[::-1], tc.values[::-1], color=["#C44E52" if v > 0 else "#4C72B0" for v in tc.values[::-1]])
        ax.axvline(0, color="black", lw=0.8)
        ax.set_title("Correlation with Dropout (1 = Dropout, training set)")
        ax.set_xlabel("Pearson r (point-biserial)")
        ax.tick_params(axis="y", labelsize=7)
        show(fig)
    with c2:
        st.dataframe(tc.rename("r with Dropout").round(3).to_frame(), width="stretch", height=420)
        st.caption("Negative r = higher values → lower dropout risk (e.g. more units passed).")

    # --- interpretation --------------------------------------------------
    st.subheader("Interpretation")
    top5 = imp.head(5).index.tolist()
    bottom5 = imp.tail(5).index.tolist()
    academic_top = [c for c in top5 if c.startswith("Curricular units")]
    tuition_rank = imp.index.get_loc("Tuition fees up to date") + 1
    chi_top3 = chi["Feature"].head(3).tolist()
    corr_top3 = tc.index[:3].tolist()
    st.markdown(f"""
- **Most important (Random Forest):** {', '.join(f'*{c}*' for c in top5)}.
  {f'{len(academic_top)} of the top 5 describe **academic performance in the first year**' if academic_top else 'The top features'}
  - this matches Tab 2, where dropouts passed far fewer units and often had 0 grades. It makes
  sense: a student who does not pass courses is losing contact with the programme.
- **Financial situation:** *Tuition fees up to date* is rank **{tuition_rank}** in the forest and among
  the top variables of the chi-squared test ({', '.join(chi_top3)}), confirming the bar chart in Tab 2.
- **Correlation analysis** agrees: the strongest numeric relations are {', '.join(f'*{c}*' for c in corr_top3)},
  all **negative** (more units passed / higher grades → less dropout). Age has a **positive** correlation
  (older → more risk), as seen in the histogram.
- **Least important:** {', '.join(f'*{c}*' for c in bottom5)}. These are either very rare conditions
  (e.g. special needs, international students) or variables that have the same value for most students,
  so they help little with individual predictions.
- **Comparison of techniques:** all three methods point to the same story - first-year academic
  results and tuition-fee status matter most. Differences come from what each method measures:
  the chi-squared test cannot see numeric variables and correlation only sees linear effects of numeric
  ones, while the forest also uses interactions. Correlated twins (1st/2nd semester, Tab 3) share
  their importance, which is why both semesters appear near the top.
- **Caution:** impurity-based importance slightly favours variables with many categories or many
  distinct values (e.g. parents' occupation, after summing their one-hot columns). If such a variable
  ranks high in the forest but has a small Cramér's V in the chi-squared test, its importance is
  probably inflated - comparing the techniques helps us spot this.
""")
    st.info("**Note on usage:** the 2nd-semester variables are only known at the end of the first year. "
            "The model is therefore an *end-of-first-year* early-warning tool - still early enough to "
            "intervene, since dropout is recorded at the end of the normal course duration.")

    # --- feature selection ---------------------------------------------------
    st.subheader("4.4 Feature selection: how many features do we need?")
    cv_res, k_final, _ = select_k()
    c1, c2 = st.columns([3, 2])
    with c1:
        fig, ax = plt.subplots(figsize=(7, 3.5))
        ax.errorbar(cv_res["k (top features)"], cv_res["CV accuracy"], yerr=cv_res["CV std"],
                    marker="o", capsize=4, color="#4C72B0")
        ax.axvline(k_final, ls="--", color="#C44E52", label=f"chosen k = {k_final}")
        ax.set_title("5-fold cross-validation accuracy on the training set")
        ax.set_xlabel("Number of top-ranked features (k)")
        ax.set_ylabel("Mean CV accuracy")
        ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.1%}"))
        ax.legend()
        show(fig)
    with c2:
        st.dataframe(cv_res.round(4), width="stretch", hide_index=True)
        st.markdown(f"""
We train the forest with the top-k ranked features and compare k with **5-fold cross-validation
on the training set** (the test set stays untouched, so the choice is not biased).
We keep the **smallest k within 1 percentage point of the best** score: **k = {k_final}**.

Fewer inputs → a simpler model and a much shorter form in Tab 6, at practically the same accuracy.
On the test set: all {len(FEATURES)} features **{M['acc_full']:.1%}** vs. top {k_final} **{ACC:.1%}**.
""")
    st.write("**Selected features:** " + ", ".join(SELECTED))
    st.caption("PCA was not used: the forest handles the correlated variables well, and keeping the "
               "original variables makes the model and the prediction form interpretable.")

# ===========================================================================
# TAB 5 - MODEL
# ===========================================================================
with tab5:
    st.header("Classification Model - Random Forest")
    main, side = st.columns([3, 2])
    with main:
        st.subheader("Train / test split")
        st.markdown(f"""
- **80 % training / 20 % test**, `random_state={RANDOM_STATE}`, **stratified** by the outcome,
  so both sets keep the same dropout share
  (train: {y_train.mean():.1%}, test: {y_test.mean():.1%}).
- Training set: **{len(X_train)}** students · test set: **{len(X_test)}** students.
- The split is done **first**; every later step that learns from the data uses only the training set.
""")
        st.subheader("Why Random Forest?")
        st.markdown(f"""
- Works with a **mix of numeric, binary and one-hot categorical** variables without scaling (Tab 3 scale check).
- **Robust to outliers and correlated features**, both present in our data (Tab 3).
- Captures **non-linear effects and interactions** (e.g. low grades *and* unpaid fees).
- Gives **feature importances** (Tab 4) and **class probabilities** (Tab 6).
- Settings: `n_estimators=300`, `class_weight='balanced'` (dropouts are the minority class),
  `random_state={RANDOM_STATE}` for reproducible results.
""")
        st.subheader("Leakage-free Pipeline")
        st.code(f"""Pipeline([
  ("prep", ColumnTransformer([
      ("num", SimpleImputer(strategy="median"),           <numeric features>),
      ("bin", SimpleImputer(strategy="most_frequent"),    <binary features>),
      ("cat", Pipeline([SimpleImputer("most_frequent"),
                        OneHotEncoder(handle_unknown="ignore", min_frequency=20)]),
                                                          <nominal features>),
  ])),
  ("classifier", RandomForestClassifier(n_estimators=300, class_weight="balanced",
                                        random_state={RANDOM_STATE}))
])
model.fit(X_train[selected], y_train)       # imputer + encoder + forest learn from TRAIN only
y_pred = model.predict(X_test[selected])    # test set transformed with training statistics""",
                language="python")
        st.caption("No scaler: Random Forest is scale-invariant (decision in Tab 3). "
                   "The same fitted Pipeline is used for the user's input in Tab 6.")

    with side:
        st.subheader("📊 Performance on the test set")
        c1, c2 = st.columns(2)
        c1.metric("Accuracy", f"{ACC:.1%}")
        c2.metric("Error rate", f"{ERR:.1%}")
        baseline = 1 - y_test.mean()
        st.write(f"Baseline (always 'No dropout'): **{baseline:.1%}**. "
                 f"Our model is **{(ACC - baseline) * 100:.1f} percentage points** better.")
        st.write(f"Training accuracy: {M['acc_train']:.1%}. A random forest fits its training data "
                 f"almost perfectly by design; the honest measure is the **test** accuracy.")

        cm = confusion_matrix(y_test, M["pred"])
        fig, ax = plt.subplots(figsize=(4.2, 3.4))
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=False, ax=ax,
                    xticklabels=[NEG, POS], yticklabels=[NEG, POS])
        ax.set_title("Confusion matrix (test set)")
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")
        show(fig)
        tn, fp, fn, tp = cm.ravel()
        st.write(f"Of the **{tp + fn}** real dropouts in the test set, the model found **{tp}** "
                 f"(recall {tp / (tp + fn):.0%}); {fn} were missed. {fp} students were flagged "
                 f"although they stayed - for an early-warning system, a false alarm (an extra "
                 f"conversation with an advisor) is cheaper than a missed dropout.")

    st.subheader("Detailed report")
    rep = pd.DataFrame(classification_report(y_test, M["pred"], target_names=[NEG, POS],
                                             output_dict=True)).T
    st.dataframe(rep.round(3), width="stretch")

    st.subheader("Comparison with kNN")
    comp = pd.DataFrame({
        "Model": [f"Random Forest - top {len(SELECTED)} features (final)",
                  f"Random Forest - all {len(FEATURES)} features",
                  f"kNN (k=15, StandardScaler in Pipeline) - top {len(SELECTED)} features"],
        "Test accuracy": [ACC, M["acc_full"], M["acc_knn"]],
    })
    comp["Error rate"] = 1 - comp["Test accuracy"]
    for col in ["Test accuracy", "Error rate"]:
        comp[col] = comp[col].map(lambda v: f"{v:.1%}")
    st.dataframe(comp, width="stretch", hide_index=True)
    st.caption("kNN needs scaling and treats every one-hot column as a distance dimension; Random Forest "
               "is the better fit for this mixed-type data, which confirms our choice.")

# ===========================================================================
# TAB 6 - PREDICTION
# ===========================================================================
with tab6:
    st.header("Make a Prediction")
    form_col, result_col = st.columns([3, 2])

    with form_col:
        st.write(f"Enter the student's values for the **{len(SELECTED)} selected features**. "
                 f"Defaults are the training-set median (numeric) or most frequent value (categorical).")
        with st.form("prediction_form"):
            inputs = {}
            cols = st.columns(2)
            for i, feat in enumerate(SELECTED):
                box = cols[i % 2]
                col_train = X_train[feat]
                help_text = DESCRIPTIONS.get(feat)
                if feat in NOMINAL or feat in BINARY:
                    options = sorted(col_train.unique().tolist())
                    default = col_train.mode()[0]
                    inputs[feat] = box.selectbox(feat, options, index=options.index(default),
                                                 format_func=lambda v, f=feat: code_label(f, v),
                                                 help=help_text)
                elif pd.api.types.is_integer_dtype(col_train):
                    inputs[feat] = box.number_input(feat, min_value=int(col_train.min()),
                                                    max_value=int(col_train.max()),
                                                    value=int(col_train.median()), step=1, help=help_text)
                else:
                    inputs[feat] = box.number_input(feat, min_value=float(col_train.min()),
                                                    max_value=float(col_train.max()),
                                                    value=float(round(col_train.median(), 2)),
                                                    step=0.1, format="%.2f", help=help_text)
            submitted = st.form_submit_button("🔮 Predict", type="primary", width="stretch")

    with result_col:
        st.subheader("Result")
        st.caption(f"Model reliability on unseen test data: accuracy **{ACC:.1%}**, error rate **{ERR:.1%}**")
        if submitted:
            x_new = pd.DataFrame([inputs])[SELECTED]
            # the SAME fitted Pipeline -> same imputation and encoding as the training data
            proba = model.predict_proba(x_new)[0]
            p_drop = proba[list(model.classes_).index(1)]
            label = POS if model.predict(x_new)[0] == 1 else NEG
            if label == POS:
                st.error(f"### ⚠️ Predicted: {POS}")
                st.write("This student shows a **high risk** profile. Suggested action: contact by the "
                         "tutoring office, check financial situation and study plan.")
            else:
                st.success(f"### ✅ Predicted: {NEG}")
                st.write("This student's profile resembles students who stayed or graduated.")
            fig, ax = plt.subplots(figsize=(5, 1.6))
            ax.barh([NEG, POS], [1 - p_drop, p_drop], color=[PALETTE[NEG], PALETTE[POS]])
            for yv, v in enumerate([1 - p_drop, p_drop]):
                ax.text(min(v + 0.02, 0.88), yv, f"{v:.0%}", va="center")
            ax.set_xlim(0, 1)
            ax.set_title("Predicted class probabilities")
            ax.set_xlabel("Probability")
            show(fig)
            st.caption("Probability = share of the forest's trees voting for each class.")
        else:
            st.info("Fill in the form and click **Predict**.")
        c1, c2 = st.columns(2)
        c1.metric("Accuracy", f"{ACC:.1%}")
        c2.metric("Error rate", f"{ERR:.1%}")
        st.caption("A prediction is a risk estimate to support an advisor, not a final judgement about a student.")
