import pandas as pd

df = pd.read_csv("data/telco_churn.csv")

blanks = df[df["TotalCharges"].str.strip() == ""]

print(f"Number of blank rows: {len(blanks)}")
print(blanks[["tenure", "MonthlyCharges", "TotalCharges"]])

# print(df)