
# =====================================================
# PROJECT: EXPLORATORY DATA ANALYSIS (EDA)
# LANGUAGE: PYTHON
# =====================================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os

print("=" * 55)
print("       EXPLORATORY DATA ANALYSIS PROJECT")
print("=" * 55)

# 1. CREATE SAMPLE DATASET
np.random.seed(42)

data = {
    "Student_ID": range(1, 101),
    "Age": np.random.randint(18, 25, 100),
    "Study_Hours": np.random.uniform(1, 10, 100).round(2),
    "Attendance": np.random.uniform(50, 100, 100).round(2),
    "Marks": np.random.randint(35, 100, 100),
    "Department": np.random.choice(
        ["AI & DS", "CSE", "ECE", "IT"], 100
    )
}

df = pd.DataFrame(data)

# Add some missing values for cleaning demonstration
df.loc[5, "Marks"] = np.nan
df.loc[12, "Attendance"] = np.nan
df.loc[20, "Study_Hours"] = np.nan

# Add duplicate record for demonstration
df = pd.concat([df, df.iloc[[0]]], ignore_index=True)

# Save original dataset
df.to_csv("student_dataset.csv", index=False)

print("\nDataset created successfully!")

# 2. UNDERSTANDING DATASET
print("\n========== DATASET INFORMATION ==========")

print("\nFirst 5 Records:")
print(df.head())

print("\nDataset Shape:")
print(df.shape)

print("\nColumn Information:")
print(df.info())

# 3. CHECK MISSING VALUES
print("\n========== MISSING VALUE ANALYSIS ==========")

print(df.isnull().sum())

# 4. CHECK DUPLICATE VALUES
print("\n========== DUPLICATE ANALYSIS ==========")

print("Duplicate Records:", df.duplicated().sum())

# 5. DATA CLEANING
print("\n========== DATA CLEANING ==========")

df = df.drop_duplicates()

df["Marks"] = df["Marks"].fillna(df["Marks"].median())
df["Attendance"] = df["Attendance"].fillna(
    df["Attendance"].median()
)
df["Study_Hours"] = df["Study_Hours"].fillna(
    df["Study_Hours"].median()
)

print("Missing values handled successfully!")
print("Duplicate records removed!")

# Save cleaned dataset
df.to_csv("cleaned_student_dataset.csv", index=False)

# 6. STATISTICAL ANALYSIS
print("\n========== STATISTICAL SUMMARY ==========")

print(df.describe())

print("\nAverage Marks:",
      round(df["Marks"].mean(), 2))

print("Highest Marks:", df["Marks"].max())

print("Lowest Marks:", df["Marks"].min())

print("Average Study Hours:",
      round(df["Study_Hours"].mean(), 2))

print("Average Attendance:",
      round(df["Attendance"].mean(), 2))

# 7. DEPARTMENT ANALYSIS
print("\n========== DEPARTMENT ANALYSIS ==========")

department_marks = df.groupby(
    "Department"
)["Marks"].mean()

print(department_marks)

# 8. VISUALIZATION - MARKS HISTOGRAM
plt.figure(figsize=(8, 5))

plt.hist(
    df["Marks"],
    bins=10,
    edgecolor="black"
)

plt.title("Distribution of Student Marks")
plt.xlabel("Marks")
plt.ylabel("Number of Students")
plt.grid(axis="y")
plt.tight_layout()
plt.savefig("marks_distribution.png")
plt.show()

# 9. VISUALIZATION - DEPARTMENT BAR CHART
plt.figure(figsize=(8, 5))

department_marks.plot(kind="bar")

plt.title("Average Marks by Department")
plt.xlabel("Department")
plt.ylabel("Average Marks")
plt.xticks(rotation=0)
plt.tight_layout()
plt.savefig("department_analysis.png")
plt.show()

# 10. VISUALIZATION - STUDY HOURS VS MARKS
plt.figure(figsize=(8, 5))

plt.scatter(
    df["Study_Hours"],
    df["Marks"],
    alpha=0.7
)

plt.title("Study Hours vs Student Marks")
plt.xlabel("Study Hours")
plt.ylabel("Marks")
plt.grid(True)
plt.tight_layout()
plt.savefig("study_hours_analysis.png")
plt.show()

# 11. CORRELATION HEATMAP
numerical_data = df.select_dtypes(
    include=["number"]
).drop(columns=["Student_ID"])

correlation = numerical_data.corr()

plt.figure(figsize=(8, 6))

plt.imshow(correlation, cmap="coolwarm", vmin=-1, vmax=1)

plt.colorbar(label="Correlation")

plt.xticks(
    range(len(correlation.columns)),
    correlation.columns,
    rotation=45
)

plt.yticks(
    range(len(correlation.columns)),
    correlation.columns
)

for i in range(len(correlation.columns)):
    for j in range(len(correlation.columns)):
        plt.text(
            j, i,
            f"{correlation.iloc[i, j]:.2f}",
            ha="center",
            va="center"
        )

plt.title("Correlation Heatmap")
plt.tight_layout()
plt.savefig("correlation_heatmap.png")
plt.show()

# 12. FINAL INSIGHTS
print("\n========== FINAL EDA INSIGHTS ==========")

print("Total Students:", len(df))

print("Average Student Marks:",
      round(df["Marks"].mean(), 2))

print("Department with Highest Average Marks:",
      department_marks.idxmax())

print("Department with Lowest Average Marks:",
      department_marks.idxmin())

print("Correlation between Study Hours and Marks:",
      round(
          df["Study_Hours"].corr(df["Marks"]),
          2
      ))

print("\nGenerated Files:")
print("1. student_dataset.csv")
print("2. cleaned_student_dataset.csv")
print("3. marks_distribution.png")
print("4. department_analysis.png")
print("5. study_hours_analysis.png")
print("6. correlation_heatmap.png")

print("\nEDA PROJECT COMPLETED SUCCESSFULLY!")
print("=" * 55)
