import pandas as pd

df = pd.read_csv("dataset/creditcard.csv")
print(df.head())
print("Dataset Shape: ",df.shape)
df.info()
print("\nDataset Description:")
print(df.describe())
print("\nMissing Values:")
print(df.isnull().sum().sum())
print("\nDuplicate Rows:")
print(df.duplicated().sum())
print("\nTransaction Class Distribution:")
print(df["Class"].value_counts())
print("\nTransaction Class Percentage:")
print(df["Class"].value_counts(normalize=True) * 100)

df_clean=df.copy()
df_clean=df_clean.drop_duplicates()

print("Original Dataset:",df.shape)
print("Clean Dataset:",df_clean.shape)
print("Duplicate After Cleaning:",df_clean.duplicated().sum())
