import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import streamlit as st
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

# Set the page title and layout
st.set_page_config(
    page_title="Student Dropout & Academic Success",
    layout="wide"
)

st.title("Predict Students' Dropout and Academic Success")
st.caption("Programming for Data Science | Student Number: 0501220040")


# Load the dataset from the relative path and cache it
@st.cache_data
def load_data(file_path):
    # Read the first line to check whether the separator is ';' or ','
    with open(file_path, "r", encoding="utf-8") as f:
        first_line = f.readline()

    separator = ";" if ";" in first_line else ","
    df = pd.read_csv(file_path, sep=separator)

    # Remove any extra leading/trailing spaces from column names
    df.columns = df.columns.str.strip()
    return df


DATA_PATH = "data/students.csv"

# Check if the dataset file exists before loading
if not os.path.exists(DATA_PATH):
    st.error(f"Dataset not found at `{DATA_PATH}`. Please place `students.csv` inside the `data/` folder.")
    st.stop()

df = load_data(DATA_PATH)

# Split the dataset at module level so Tab 4 and Tab 5 reuse the same split
X = df.drop("Target", axis=1)
y = df["Target"]
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Create the 6 tabs for the application
tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs([
    "Data Overview",
    "Data Visualization",
    "Data Pre-processing",
    "Feature Importance",
    "Classification Model",
    "Make a Prediction",
])

# ---------------------------------------------------------
# TAB 1: Data Overview
# ---------------------------------------------------------
with tab1:
    st.header("Data Overview")

    # Dataset name and source link
    st.markdown("**Dataset Name:** Predict Students' Dropout and Academic Success")
    st.markdown("**Source:** [UCI Machine Learning Repository (Dataset #697)](https://archive.ics.uci.edu/dataset/697)")

    # Short paragraph on why student dropout matters and who benefits
    st.subheader("Why This Problem Matters")
    st.write(
        "Student dropout is a major challenge in higher education today, affecting graduation rates, "
        "institutional resources, and students' long-term career opportunities. By identifying students "
        "who may be struggling early in their studies, **universities** can allocate academic support "
        "more effectively, **tutors and advisors** can reach out with timely guidance, and **students** "
        "can receive the help they need to stay on track and graduate."
    )

    # Explain rows, target variable, and predictor variables
    st.subheader("Dataset Structure")
    st.markdown("- **What one row represents:** One enrolled higher-education student.")
    st.markdown(
        "- **Target variable (`Target`):** The student's academic outcome at the end of the normal "
        "duration of the course (`Dropout`, `Enrolled`, or `Graduate`)."
    )
    predictor_cols = [col for col in df.columns if col != "Target"]
    st.markdown(
        f"- **Predictor variables ({len(predictor_cols)} features):** Demographic, socio-economic, "
        "macroeconomic, and first/second-semester academic performance attributes."
    )

    # Preview of the dataset
    st.subheader("Dataset Preview")
    st.dataframe(df.head(20), use_container_width=True)

    # Shape of the dataset
    st.subheader("Dataset Shape")
    col1, col2 = st.columns(2)
    col1.metric("Number of Rows (Students)", df.shape[0])
    col2.metric("Number of Columns", df.shape[1])

    # Data types of all columns
    st.subheader("Column Data Types (`dtypes`)")
    dtypes_df = pd.DataFrame({
        "Column": df.dtypes.index,
        "Data Type": df.dtypes.astype(str).values
    })
    st.dataframe(dtypes_df, use_container_width=True)

    # Summary statistics
    st.subheader("Summary Statistics (`describe()`)")
    st.dataframe(df.describe(), use_container_width=True)

    # Class distribution bar chart of Target with counts
    st.subheader("Target Class Distribution")
    target_counts = df["Target"].value_counts()

    fig, ax = plt.subplots(figsize=(7, 4))
    bars = ax.bar(target_counts.index, target_counts.values, color=["#4C72B0", "#DD8452", "#55A868"])
    ax.set_title("Distribution of Student Outcomes (Target)")
    ax.set_xlabel("Target Class")
    ax.set_ylabel("Number of Students")

    # Add exact count labels above each bar
    for bar in bars:
        height = bar.get_height()
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            height + 20,
            f"{int(height)}",
            ha="center",
            va="bottom",
            fontsize=10
        )

    ax.set_ylim(0, target_counts.max() * 1.15)
    st.pyplot(fig)
    plt.close(fig)

# ---------------------------------------------------------
# TAB 2: Data Visualization
# ---------------------------------------------------------
with tab2:
    st.header("Data Visualization")

    # Get all numeric column names for the dropdown menus
    numeric_cols = df.select_dtypes(include=np.number).columns.tolist()

    # --- Chart 1: Histogram of a numeric variable ---
    st.subheader("1. Distribution of a Numeric Feature (Histogram)")
    default_hist_idx = numeric_cols.index("Admission grade") if "Admission grade" in numeric_cols else 0
    hist_col = st.selectbox("Select a numeric variable for the histogram:", numeric_cols, index=default_hist_idx)

    col1, col2 = st.columns([2, 1])
    with col1:
        fig, ax = plt.subplots(figsize=(7, 4))
        ax.hist(df[hist_col].dropna(), bins=25, color="#4C72B0", edgecolor="white")
        ax.set_title(f"Distribution of {hist_col}")
        ax.set_xlabel(hist_col)
        ax.set_ylabel("Number of Students")
        st.pyplot(fig)
        plt.close(fig)

    with col2:
        st.markdown("**What this chart shows:**")
        st.write(
            "For the default variable (Admission grade), most students score between 118 and 135, "
            "with an average around 127 out of 190. The distribution is roughly bell-shaped with a "
            "small tail toward higher scores, showing that very high admission grades (above 160) are rare. "
            "You can switch the dropdown to inspect how other numeric features are spread across students."
        )

    st.divider()

    # --- Chart 2: Box plot of 1st semester grade grouped by Target ---
    st.subheader("2. 1st Semester Grade by Student Outcome (Box Plot)")

    col1, col2 = st.columns([2, 1])
    with col1:
        target_order = ["Dropout", "Enrolled", "Graduate"]
        grouped_grades = [df[df["Target"] == t]["Curricular units 1st sem (grade)"].dropna() for t in target_order]

        fig, ax = plt.subplots(figsize=(7, 4))
        ax.boxplot(grouped_grades, patch_artist=True)
        ax.set_xticklabels(target_order)
        ax.set_title("Curricular Units 1st Sem (Grade) by Target")
        ax.set_xlabel("Target Class")
        ax.set_ylabel("1st Semester Grade")
        st.pyplot(fig)
        plt.close(fig)

    with col2:
        st.markdown("**What this chart shows:**")
        st.write(
            "Graduate students have the highest median 1st-semester grade (about 13.0), followed by "
            "Enrolled students (12.0) and Dropout students (about 10.9). The Dropout box stretches all "
            "the way down to 0 because 570 dropout students received a grade of 0 in their first semester. "
            "For Graduate and Enrolled students, the few grades at 0 appear as low outliers below the main box."
        )

    st.divider()

    # --- Chart 3: Scatter plot of two numeric variables coloured by Target ---
    st.subheader("3. Relationship Between Two Numeric Features (Scatter Plot)")
    default_x_idx = numeric_cols.index("Curricular units 1st sem (grade)") if "Curricular units 1st sem (grade)" in numeric_cols else 0
    default_y_idx = numeric_cols.index("Curricular units 2nd sem (grade)") if "Curricular units 2nd sem (grade)" in numeric_cols else 1

    sc1, sc2 = st.columns(2)
    with sc1:
        x_col = st.selectbox("Select X-axis variable:", numeric_cols, index=default_x_idx, key="scatter_x")
    with sc2:
        y_col = st.selectbox("Select Y-axis variable:", numeric_cols, index=default_y_idx, key="scatter_y")

    col1, col2 = st.columns([2, 1])
    with col1:
        fig, ax = plt.subplots(figsize=(7, 4))
        colors = {"Dropout": "#E15759", "Enrolled": "#F28E2B", "Graduate": "#59A14F"}

        for target_name, color in colors.items():
            subset = df[df["Target"] == target_name]
            ax.scatter(subset[x_col], subset[y_col], label=target_name, color=color, alpha=0.5, s=20)

        ax.set_title(f"{y_col} vs. {x_col}")
        ax.set_xlabel(x_col)
        ax.set_ylabel(y_col)
        ax.legend(title="Target")
        st.pyplot(fig)
        plt.close(fig)

    with col2:
        st.markdown("**What this chart shows:**")
        st.write(
            "When comparing 1st and 2nd semester grades, there is a strong positive trend (correlation ~0.84): "
            "students who score well in the first semester usually score well in the second semester too. "
            "Graduate students (green) cluster in the upper-right region with consistently high grades. "
            "In contrast, Dropout students (red) often sit near 0 on one or both axes, showing early academic struggle."
        )

# ---------------------------------------------------------
# TAB 3: Data Pre-processing
# ---------------------------------------------------------
with tab3:
    st.header("Data Pre-processing")

    # Clear note about data leakage
    st.info(
        "**Important Note:** The checks and examples in this tab run on the whole dataset for exploration only. "
        "In **Tab 5 (Classification Model)**, the real model uses a scikit-learn `Pipeline` fitted on the "
        "**training set only** to avoid data leakage."
    )

    # --- 1. Missing Value Check ---
    st.subheader("1. Missing Value Check")
    missing_counts = df.isnull().sum()
    total_missing = int(missing_counts.sum())

    col1, col2 = st.columns(2)
    with col1:
        st.markdown("**Before:**")
        st.write(f"Total missing values across all {df.shape[1]} columns: **{total_missing}**")
        missing_df = pd.DataFrame({"Column": missing_counts.index, "Missing Values": missing_counts.values})
        st.dataframe(missing_df, use_container_width=True, height=250)

    with col2:
        st.markdown("**After:**")
        st.success(
            "There are **0 missing values** in this dataset, so no rows or columns needed to be "
            "dropped or filled (imputed). The dataset is already complete before and after this check."
        )

    st.divider()

    # --- 2. Correlation Heatmap ---
    st.subheader("2. Correlation Heatmap of Numeric Variables")
    numeric_df = df.select_dtypes(include=np.number)
    corr_matrix = numeric_df.corr()

    fig, ax = plt.subplots(figsize=(12, 8))
    sns.heatmap(corr_matrix, cmap="coolwarm", center=0, linewidths=0.2, ax=ax)
    ax.set_title("Correlation Heatmap of Numeric Features")
    st.pyplot(fig)
    plt.close(fig)

    st.write(
        "**Interpretation:** Most features have weak correlations with each other, except for the "
        "1st and 2nd semester academic columns. For example, 1st semester and 2nd semester approved "
        "curricular units, evaluations, and grades are strongly positively correlated (around 0.80–0.90), "
        "because students who pass or perform well in the first semester tend to do similarly in the second semester."
    )

    st.divider()

    # --- 3. One-Hot Encoding Example ---
    st.subheader("3. Encoding Categorical Integer Codes (Before / After)")
    st.write(
        "Several columns such as `Marital status`, `Application mode`, and `Course` are stored as "
        "integer codes, even though they represent categories rather than numbers with order. "
        "Below is a small 5-row sample showing how One-Hot Encoding (`pd.get_dummies`) converts them into binary columns:"
    )

    sample_cols = ["Marital status", "Course"]
    sample_before = df[sample_cols].head(5)
    sample_after = pd.get_dummies(sample_before, columns=sample_cols, dtype=int)

    col1, col2 = st.columns(2)
    with col1:
        st.markdown("**Before (Integer Codes):**")
        st.dataframe(sample_before, use_container_width=True)
    with col2:
        st.markdown("**After (`pd.get_dummies` One-Hot Encoding):**")
        st.dataframe(sample_after, use_container_width=True)

    st.divider()

    # --- 4. Scale Check ---
    st.subheader("4. Feature Scale Check (Before / Decision)")
    st.markdown("**Numeric Feature Summary (`describe()`):**")
    st.dataframe(numeric_df.describe().T[["min", "mean", "std", "max"]], use_container_width=True, height=250)

    # Box plot of a few representative features with different scales
    scale_cols = [
        "Admission grade",
        "Previous qualification (grade)",
        "Age at enrollment",
        "Curricular units 1st sem (grade)",
        "GDP"
    ]
    available_scale_cols = [c for c in scale_cols if c in numeric_df.columns]

    col1, col2 = st.columns([2, 1])
    with col1:
        fig, ax = plt.subplots(figsize=(8, 4))
        ax.boxplot([numeric_df[c].dropna() for c in available_scale_cols])
        ax.set_xticklabels(available_scale_cols)
        ax.set_title("Comparison of Feature Scales (Box Plot)")
        ax.set_ylabel("Value Range")
        plt.xticks(rotation=20, ha="right")
        st.pyplot(fig)
        plt.close(fig)

    with col2:
        st.markdown("**Before vs. After Decision:**")
        st.write(
            "Before scaling, features have very different ranges (for example, `Admission grade` goes up "
            "to 190, `Curricular units 1st sem (grade)` is 0–20, and `GDP` is between -4 and 4)."
        )
        st.success(
            "**Decision:** I will use **Random Forest**, which splits data using thresholds and is not "
            "sensitive to feature scale, so **no normalization is needed** (after this check, values are kept "
            "in their original scale). By contrast, a distance-based model like **kNN** would require scaling."
        )

# ---------------------------------------------------------
# TAB 4: Feature Importance
# ---------------------------------------------------------
with tab4:
    st.header("Feature Importance")

    st.write(
        f"The dataset is split into **{X_train.shape[0]} training rows (80%)** and "
        f"**{X_test.shape[0]} test rows (20%)** using `stratify=y` so each class keeps its original proportion. "
        "To avoid data leakage, feature importance is calculated on the **training set only**."
    )

    # Fit Random Forest on the training set only
    rf_fi = RandomForestClassifier(random_state=42)
    rf_fi.fit(X_train, y_train)

    # Create a sorted DataFrame of feature importances
    importance_df = pd.DataFrame({
        "Feature": X_train.columns,
        "Importance": rf_fi.feature_importances_
    }).sort_values("Importance", ascending=False).reset_index(drop=True)

    # Save the top 10 feature names for later use
    top_features = importance_df["Feature"].head(10).tolist()

    # Display sorted table and horizontal bar chart of top 15 features
    col1, col2 = st.columns([1, 2])
    with col1:
        st.subheader("Sorted Feature Importance")
        st.dataframe(importance_df, use_container_width=True, height=450)

    with col2:
        st.subheader("Top 15 Most Important Features")
        top15 = importance_df.head(15).sort_values("Importance", ascending=True)

        fig, ax = plt.subplots(figsize=(8, 6))
        ax.barh(top15["Feature"], top15["Importance"], color="#4C72B0")
        ax.set_title("Top 15 Features (Random Forest on Training Set)")
        ax.set_xlabel("Importance Score")
        ax.set_ylabel("Feature")
        st.pyplot(fig)
        plt.close(fig)

    st.divider()

    # Compare with correlation to an encoded target on the training set
    st.subheader("Comparison with Target Correlation")
    y_train_encoded = y_train.map({"Dropout": 0, "Enrolled": 1, "Graduate": 2})
    numeric_train = X_train.select_dtypes(include=np.number)
    target_corr = numeric_train.corrwith(y_train_encoded).abs().sort_values(ascending=False)

    corr_df = pd.DataFrame({
        "Feature": target_corr.index,
        "Abs Correlation with Target": target_corr.values
    })

    c1, c2 = st.columns(2)
    with c1:
        st.markdown("**Top 10 by Target Correlation (Training Set):**")
        st.dataframe(corr_df.head(10), use_container_width=True)
    with c2:
        st.markdown("**Top 10 Saved in `top_features` (Random Forest):**")
        st.write(top_features)

    # Interpretation based on actual results
    st.subheader("Interpretation")
    top_3 = importance_df["Feature"].head(3).tolist()
    least_3 = importance_df["Feature"].tail(3).tolist()
    st.write(
        f"In the Random Forest ranking, the most important predictors are **{top_3[0]}**, **{top_3[1]}**, "
        f"and **{top_3[2]}**, while the least important predictors include **{least_3[0]}**, **{least_3[1]}**, "
        f"and **{least_3[2]}**. This makes strong practical sense: a student's recent academic performance "
        "(approved units and grades in the 2nd and 1st semesters) and whether their tuition fees are up to date "
        "directly reflect whether they are progressing toward graduation or at risk of dropping out. "
        "Comparing with target correlation shows the same overall pattern—semester approved units and grades rank "
        "near the top in both methods—though Random Forest also gives higher importance to continuous/multi-level "
        "features like `Course` or `Admission grade` that may have non-linear relationships with `Target`."
    )

# ---------------------------------------------------------
# TAB 5: Classification Model
# ---------------------------------------------------------
# Categorical-coded columns in the UCI student dataset
CATEGORICAL_CODED_COLS = [
    "Marital status",
    "Application mode",
    "Course",
    "Daytime/evening attendance",
    "Previous qualification",
    "Nacionality",
    "Mother's qualification",
    "Father's qualification",
    "Mother's occupation",
    "Father's occupation",
    "Displaced",
    "Educational special needs",
    "Debtor",
    "Tuition fees up to date",
    "Gender",
    "Scholarship holder",
    "International",
]


@st.cache_resource
def train_rf_pipeline(_X_train, _y_train, feature_list):
    # Separate selected features into categorical-coded and numeric columns
    cat_cols = [c for c in feature_list if c in CATEGORICAL_CODED_COLS]
    num_cols = [c for c in feature_list if c not in CATEGORICAL_CODED_COLS]

    # One-hot encode categorical-coded columns; pass numeric columns through unchanged
    preprocessor = ColumnTransformer(
        transformers=[
            ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols),
            ("num", "passthrough", num_cols),
        ]
    )

    # Build the Pipeline with Random Forest
    pipe = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("classifier", RandomForestClassifier(random_state=42)),
        ]
    )

    # Fit on training data only
    pipe.fit(_X_train[feature_list], _y_train)
    return pipe


# Train the main Pipeline using the top 10 features from Tab 4
model = train_rf_pipeline(X_train, y_train, top_features)
y_pred = model.predict(X_test[top_features])
test_accuracy = accuracy_score(y_test, y_pred)
test_error_rate = 1 - test_accuracy

# Display test accuracy and error rate in the sidebar
st.sidebar.header("Model Performance (Test Set)")
st.sidebar.metric("Test Accuracy", f"{test_accuracy:.2%}")
st.sidebar.metric("Test Error Rate", f"{test_error_rate:.2%}")
st.sidebar.caption("Random Forest Pipeline (Top 10 Features)")

with tab5:
    st.header("Classification Model")

    # Why Random Forest
    st.subheader("Why I Chose Random Forest")
    st.write(
        "I chose a **Random Forest Classifier** because this dataset has mixed feature types "
        "(both categorical codes and numeric grades/counts). Random Forest works very well on "
        "tabular data, captures non-linear patterns, and does not require feature scaling or normalization. "
        "Using a scikit-learn `Pipeline` with `ColumnTransformer` ensures that one-hot encoding is "
        "fitted on the training set only."
    )

    # Test metrics in the tab
    st.subheader("Test Set Evaluation (Top 10 Features)")
    m1, m2 = st.columns(2)
    m1.metric("Accuracy", f"{test_accuracy:.4f} ({test_accuracy:.2%})")
    m2.metric("Error Rate (1 - Accuracy)", f"{test_error_rate:.4f} ({test_error_rate:.2%})")

    # Confusion Matrix and Classification Report
    c1, c2 = st.columns(2)
    with c1:
        st.subheader("Confusion Matrix")
        class_labels = ["Dropout", "Enrolled", "Graduate"]
        cm = confusion_matrix(y_test, y_pred, labels=class_labels)

        fig, ax = plt.subplots(figsize=(6, 4.5))
        sns.heatmap(
            cm,
            annot=True,
            fmt="d",
            cmap="Blues",
            xticklabels=class_labels,
            yticklabels=class_labels,
            ax=ax,
        )
        ax.set_title("Confusion Matrix (Test Set)")
        ax.set_xlabel("Predicted Label")
        ax.set_ylabel("True Label")
        st.pyplot(fig)
        plt.close(fig)

    with c2:
        st.subheader("Classification Report")
        report_dict = classification_report(y_test, y_pred, output_dict=True)
        report_df = pd.DataFrame(report_dict).T.round(3)
        st.dataframe(report_df, use_container_width=True)

    st.divider()

    # Optional comparison: Top-10 features vs All features
    st.subheader("Comparison: Top-10 Features vs. All Features")
    all_features = X_train.columns.tolist()
    model_all = train_rf_pipeline(X_train, y_train, all_features)
    y_pred_all = model_all.predict(X_test[all_features])
    acc_all = accuracy_score(y_test, y_pred_all)
    err_all = 1 - acc_all

    comparison_df = pd.DataFrame({
        "Feature Set": ["Top 10 Features", f"All Features ({len(all_features)})"],
        "Test Accuracy": [round(test_accuracy, 4), round(acc_all, 4)],
        "Test Error Rate": [round(test_error_rate, 4), round(err_all, 4)],
    })
    st.dataframe(comparison_df, use_container_width=True)

# ---------------------------------------------------------
# TAB 6: Make a Prediction
# ---------------------------------------------------------
with tab6:
    st.header("Make a Prediction")
    st.write("Enter a student's values for the **top 10 most important features** below and click **Predict**.")

    # Build an input form for top_features only
    with st.form("prediction_form"):
        user_inputs = {}
        form_col1, form_col2 = st.columns(2)

        for i, col in enumerate(top_features):
            target_col = form_col1 if i % 2 == 0 else form_col2

            with target_col:
                if col in CATEGORICAL_CODED_COLS:
                    # Use selectbox for categorical integer codes
                    options = sorted(df[col].dropna().unique().tolist())
                    default_val = df[col].mode()[0]
                    default_idx = options.index(default_val) if default_val in options else 0
                    user_inputs[col] = st.selectbox(col, options, index=default_idx)
                elif pd.api.types.is_integer_dtype(df[col]):
                    # Use integer number_input with min, max, and median default
                    min_val = int(df[col].min())
                    max_val = int(df[col].max())
                    default_val = int(df[col].median())
                    user_inputs[col] = st.number_input(
                        col, min_value=min_val, max_value=max_val, value=default_val, step=1
                    )
                else:
                    # Use float number_input with min, max, and median default
                    min_val = float(df[col].min())
                    max_val = float(df[col].max())
                    default_val = round(float(df[col].median()), 2)
                    user_inputs[col] = st.number_input(
                        col, min_value=min_val, max_value=max_val, value=default_val, step=0.5
                    )

        submitted = st.form_submit_button("Predict Student Outcome")

    # Run prediction when the user submits the form
    if submitted:
        input_df = pd.DataFrame([user_inputs])
        prediction = model.predict(input_df)[0]
        probabilities = model.predict_proba(input_df)[0]
        class_names = model.classes_

        st.subheader("Prediction Result")
        res_col1, res_col2 = st.columns([2, 1])

        with res_col1:
            if prediction == "Graduate":
                st.success(f"Predicted Outcome: **{prediction}**")
            elif prediction == "Enrolled":
                st.warning(f"Predicted Outcome: **{prediction}**")
            else:
                st.warning(f"Predicted Outcome: **{prediction}** (High Risk)")

            # Probability bar chart
            fig, ax = plt.subplots(figsize=(6, 3.5))
            bars = ax.bar(class_names, probabilities * 100, color=["#E15759", "#F28E2B", "#59A14F"])
            ax.set_title("Prediction Probabilities (%)")
            ax.set_xlabel("Outcome Class")
            ax.set_ylabel("Probability (%)")
            ax.set_ylim(0, 110)

            for bar in bars:
                height = bar.get_height()
                ax.text(
                    bar.get_x() + bar.get_width() / 2,
                    height + 2,
                    f"{height:.1f}%",
                    ha="center",
                    va="bottom",
                    fontsize=10
                )

            st.pyplot(fig)
            plt.close(fig)

        with res_col2:
            st.markdown("**Model Reliability (Test Set)**")
            st.metric("Model Accuracy", f"{test_accuracy:.2%}")
            st.metric("Model Error Rate", f"{test_error_rate:.2%}")
            st.caption(
                "These metrics come from the Random Forest Pipeline evaluated on the 20% test set in Tab 5."
            )
