import pandas as pd

df = pd.read_csv("data/employee_data.csv")

print(df.head())
print("\nColumns:\n", df.columns)
print("\nShape:", df.shape)
print(df.info())
print(df.isnull().sum())
print(df.columns.tolist())