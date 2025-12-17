import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# Streamlit page setup
st.set_page_config(page_title="Health & Lifestyle Analysis", layout="wide")

# Dark theme for plots
plt.style.use('dark_background')
sns.set(style="darkgrid")

st.title("📊 Health & Lifestyle Data Analysis Dashboard")

# File uploader
uploaded_file = st.file_uploader("Upload your health_activity_data.csv file", type=["csv"])

if uploaded_file:
    df = pd.read_csv(uploaded_file)

    # Clean columns
    df.columns = df.columns.str.strip()\
        .str.replace("_", " ", regex=False)\
        .str.replace("(", "", regex=False)\
        .str.replace(")", "", regex=False)\
        .str.replace(",", "", regex=False)\
        .str.replace("’", "", regex=False)\
        .str.replace("'", "", regex=False)\
        .str.replace(".", "", regex=False)

    st.success("File uploaded successfully!")
    st.write("### 🔍 Dataset Preview")
    st.dataframe(df.head())

    # -----------------------------
    # VISUALS
    # -----------------------------

    # Gender Distribution
    if 'Gender' in df.columns:
        st.subheader("👥 Gender Distribution")
        fig, ax = plt.subplots(figsize=(6, 4))
        sns.countplot(data=df, x='Gender', hue='Gender', palette='Set3', legend=False, ax=ax)
        st.pyplot(fig)

    # Age Distribution
    if 'Age' in df.columns:
        st.subheader("🎚 Age Distribution")
        fig, ax = plt.subplots(figsize=(10, 4))
        sns.histplot(df['Age'], bins=20, kde=True, color='cyan', ax=ax)
        st.pyplot(fig)

    # BMI Distribution
    if 'BMI' in df.columns:
        st.subheader("⚖ BMI Distribution")
        fig, ax = plt.subplots(figsize=(10, 4))
        sns.histplot(df['BMI'], kde=True, bins=20, color='orange', ax=ax)
        st.pyplot(fig)

    # BMI vs Exercise Hours
    if {'BMI', 'Exercise Hours per Week'}.issubset(df.columns):
        st.subheader("🏋️ Exercise Hours vs BMI")
        fig, ax = plt.subplots(figsize=(8, 6))
        sns.scatterplot(
            data=df,
            x='Exercise Hours per Week',
            y='BMI',
            hue='Gender' if 'Gender' in df.columns else None,
            palette='husl',
            ax=ax
        )
        st.pyplot(fig)

    # Heart Rate by Age Group
    if {'Age', 'Heart Rate'}.issubset(df.columns):
        df['Age Group'] = pd.cut(df['Age'], bins=[0, 20, 40, 60, 80, 100],
                                 labels=["<20", "21-40", "41-60", "61-80", "80+"])
        st.subheader("💓 Heart Rate by Age Group")
        fig, ax = plt.subplots(figsize=(8, 6))
        sns.boxplot(
            data=df, x='Age Group', y='Heart Rate',
            hue='Age Group', palette='viridis', legend=False, ax=ax
        )
        st.pyplot(fig)

    # Calories vs Physical Activity
    if {'Calories Intake', 'Physical Activity'}.issubset(df.columns):
        st.subheader("🔥 Calories Intake vs Physical Activity")
        fig, ax = plt.subplots(figsize=(8, 6))
        sns.scatterplot(
            data=df, x='Calories Intake', y='Physical Activity',
            color='lime', ax=ax
        )
        st.pyplot(fig)

    # Diabetes & Heart Disease
    for feature in ['Diabetic', 'Heart Disease']:
        if feature in df.columns:
            st.subheader(f"🩺 {feature} Distribution")
            fig, ax = plt.subplots(figsize=(6, 4))
            sns.countplot(
                data=df, x=feature, hue=feature, palette='Set2', legend=False, ax=ax
            )
            st.pyplot(fig)

    # Gender vs Exercise Hours
    if {'Gender', 'Exercise Hours per Week'}.issubset(df.columns):
        st.subheader("🧍 Exercise Hours per Week by Gender")
        fig, ax = plt.subplots(figsize=(8, 6))
        sns.boxplot(
            data=df, x='Gender', y='Exercise Hours per Week',
            hue='Gender', palette='cool', legend=False, ax=ax
        )
        st.pyplot(fig)

    # Correlation Heatmap
    st.subheader("🔗 Correlation Heatmap")
    numeric_df = df.select_dtypes(include=np.number)
    correlation = numeric_df.corr()

    fig, ax = plt.subplots(figsize=(12, 8))
    sns.heatmap(correlation, annot=True, cmap='cubehelix', fmt=".2f", ax=ax)
    st.pyplot(fig)

    # Summary
    st.subheader("📌 Dataset Summary")
    st.write(f"**Rows:** {df.shape[0]} — **Columns:** {df.shape[1]}")
    st.write(df.describe())

    # Pair Plot (no warnings)
    key_features = ['Age', 'BMI', 'Calories Intake', 'Physical Activity', 'Exercise Hours per Week', 'Heart Rate']
    existing = [c for c in key_features if c in df.columns]

    if existing:
        st.subheader("📈 Pair Plot")
        st.info("This may take a few seconds to render.")
        fig = sns.pairplot(
            df[existing],
            corner=True,
            diag_kind='kde',
            plot_kws={'alpha': 0.6}
        )
        st.pyplot(fig)

    # Violin plot BMI by Gender (fixed warning)
    if {'BMI', 'Gender'}.issubset(df.columns):
        st.subheader("🎻 BMI Distribution by Gender")
        fig, ax = plt.subplots(figsize=(8, 6))
        sns.violinplot(
            data=df, x='Gender', y='BMI',
            hue='Gender', palette='Set2', legend=False, ax=ax
        )
        st.pyplot(fig)

else:
    st.warning("📁 Please upload a CSV file to start.")
