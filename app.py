import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import streamlit as st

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

# Placeholders for the remaining 5 tabs
with tab2:
    st.info("Data Visualization will be implemented next.")

with tab3:
    st.info("Data Pre-processing will be implemented next.")

with tab4:
    st.info("Feature Importance will be implemented next.")

with tab5:
    st.info("Classification Model will be implemented next.")

with tab6:
    st.info("Make a Prediction will be implemented next.")
