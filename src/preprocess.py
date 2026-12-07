import pandas as pd
from sklearn.model_selection import train_test_split
from src.config import DATA_RAW, TARGET_COLUMN, TEST_SIZE, RANDOM_STATE


def load_and_clean():
    df = pd.read_csv(DATA_RAW)

    # Fix TotalCharges (spaces where values are missing)
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    df.dropna(inplace=True)

    # Drop customerID — not a feature
    df.drop(columns=["customerID"], inplace=True)

    # Encode target
    df["Churn"] = (df["Churn"] == "Yes").astype(int)

    # One-hot encode categoricals
    df = pd.get_dummies(df, drop_first=True)

    return df


def split(df):
    X = df.drop(columns=[TARGET_COLUMN])
    y = df[TARGET_COLUMN]
    return train_test_split(X, y, test_size=TEST_SIZE,
                            random_state=RANDOM_STATE, stratify=y)