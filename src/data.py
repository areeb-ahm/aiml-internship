import pandas as pd

def load_data(filepath: str) -> pd.DataFrame:
    dtypes = {
        "customerID": "string",
        "SeniorCitizen": "int64"
    }
    df = pd.read_csv(filepath, dtype=dtypes)
    return df

def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    df["TotalCharges"] = df["TotalCharges"].fillna(0)
    return df


if __name__ == "__main__":
    # print(df.shape)
    # print(df)
    # print(df.isna().sum())
    # print(df.duplicated().sum())
    # print(df["Churn"].value_counts(normalize=True) * 100)
    loaded_df = load_data("data/telco_churn.csv")
    cleaned_data = clean_data(loaded_df)

    cleaned_data.info()
    print(cleaned_data.isna().sum())