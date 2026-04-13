import pandas as pd

#day 2 
df = pd.read_csv("Titanic-Dataset.csv")

print("Shape:", df.shape)
print("Columns:", df.columns.tolist())
print("\nFirst 5 rows:")
print(df.head())
print("\nData types:")
print(df.dtypes)

# day 3
print("--Summary Stas--")
print(df.describe())
print("--missing values--")
print(df.isnull().sum())   #counts the number of empty values in a column
print("--percentage of missing values--")  # % of missing values. if it's large, then that column is prolly useless
print((df.isnull().sum()/len(df) * 100).round(2))   #calculated it by dividing the no. of empty boxes by the total boxes multiplied by 100 ofc. then rounded it off to 2 decimal places
print("\n -- Unique Values Per Column --")     # How many unique values in each column
print(df.nunique())
print("--survival count--")
print(df["Survived"].value_counts())    #how many times is a particular value is being repeated
print("-- travel class of passenger--")
print(df["Pclass"].value_counts())

#day4

import matplotlib.pyplot as plt 
import seaborn as sns

sns.set_style("whitegrid")
#Chart 1: Age distribution
plt.figure(figsize=(8,5))
sns.histplot(df["Age"].dropna(), bins=30, color="steelblue")
plt.title("Age Distribution of Passengers")
plt.xlabel("Age")
plt.ylabel("Count")
plt.savefig("chart_age.png")
plt.close()
print("Saved: chart_age.png")

#Chart 2: Survival Count
plt.figure(figsize=(6, 4))
sns.countplot(x="Survived", data=df, palette="pastel")
plt.title("Survival Stats")
plt.savefig("chart_survival.png")
plt.close()
print("Saved: chart_survival.png")

#Chart 3: Passenger's Class
plt.figure(figsize=(6, 4))
sns.countplot(x="Pclass", data=df, palette="pastel")
plt.title("Passenger class distribution")
plt.savefig("chart_pclass.png")
plt.close()
print("Saved: chart_pclass.png")

#Chart 4:Correlation Heatmap
plt.figure(figsize=(10, 6))
sns.heatmap(df.select_dtypes(include="number").corr(), annot=True, cmap="coolwarm", fmt=".2f")   #"Take my dataset, keep only the number columns, calculate how correlated every pair of columns is, then draw that as a colour-coded grid with the numbers printed inside each cell, using red-white-blue colours, rounded to 2 decimal places."
plt.title("Correlation heatmap")
plt.savefig("chart_heatmap.png")
plt.close()
print("Saved: chart_heatmap.png")

print("\nAll charts saved!")

# Day 5 

from ydata_profiling import ProfileReport
profile=ProfileReport(df, title="Titanic EDA Report")
profile.to_file("EDA Report.html")

print("html report generated")

