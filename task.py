# Import libraries
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.datasets import load_iris

# Load the Iris dataset
iris = load_iris()
df = pd.DataFrame(data=iris.data, columns=iris.feature_names)
df['species'] = pd.Categorical.from_codes(iris.target, iris.target_names)

# Task 1: Explore and Clean
print("First 5 rows:")
print(df.head())

print("\nData types and structure:")
print(df.info())

print("\nMissing values:")
print(df.isnull().sum())

# No missing values, but here's how you'd clean if needed
df_cleaned = df.dropna()

# Task 2: Basic Analysis
print("\nStatistical summary:")
print(df_cleaned.describe())

# Group by species and compute mean of numerical columns
grouped = df_cleaned.groupby('species').mean()
print("\nAverage measurements per species:")
print(grouped)

# Insight: Virginica has the largest petal measurements, Setosa the smallest

# Task 3: Visualizations
sns.set(style="whitegrid")

# 1️.Line chart: Sepal length over sample index
plt.figure(figsize=(8, 4))
plt.plot(df_cleaned.index, df_cleaned['sepal length (cm)'], label='Sepal Length')
plt.title('Sepal Length Over Samples')
plt.xlabel('Sample Index')
plt.ylabel('Sepal Length (cm)')
plt.legend()
plt.tight_layout()
plt.show()

# 2️.Bar chart: Average petal length per species
plt.figure(figsize=(6, 4))
sns.barplot(x=grouped.index, y=grouped['petal length (cm)'].values)
plt.title('Average Petal Length by Species')
plt.xlabel('Species')
plt.ylabel('Petal Length (cm)')
plt.tight_layout()
plt.show()

# 3️.Histogram: Distribution of sepal width
plt.figure(figsize=(6, 4))
sns.histplot(df_cleaned['sepal width (cm)'], bins=20, kde=True)
plt.title('Distribution of Sepal Width')
plt.xlabel('Sepal Width (cm)')
plt.ylabel('Frequency')
plt.tight_layout()
plt.show()

# 4.Scatter plot: Sepal vs Petal Length
plt.figure(figsize=(6, 4))
sns.scatterplot(x='sepal length (cm)', y='petal length (cm)', hue='species', data=df_cleaned)
plt.title('Sepal vs Petal Length by Species')
plt.xlabel('Sepal Length (cm)')
plt.ylabel('Petal Length (cm)')
plt.tight_layout()
plt.show()
