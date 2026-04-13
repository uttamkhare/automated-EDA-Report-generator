import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from ydata_profiling import ProfileReport
import argparse

def load_data(filepath):
    df=pd.read_csv(filepath)
    print(f"Loaded {df.shape[0]} rows and {df.shape[1]} columns")
    return df

def generate_charts(df):
    sns.set_style("whitegrid")

    plt.figure(figsize=(8,5))
    sns.histplot(df.select_dtypes(include="number").iloc[:, 0].dropna(), bins = 30)
    plt.title("Distribution of first numeric column")
    plt.savefig("Chart_distribution.png")
    plt.close()

def generate_report(df):
    profile=ProfileReport(df, title="EDA Report")
    profile.to_file("EDA Report.html")

def main():
    parser = argparse.ArgumentParser(description="Automated EDA tool")
    parser.add_argument("filepath", help="Path to your CSV file")
    args = parser.parse_args()

    df = load_data(args.filepath)
    generate_charts(df)
    generate_report(df)

main()



