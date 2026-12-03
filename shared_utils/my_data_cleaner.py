"""Reusable data cleaning functions."""

import pandas as pd


# 1. Clean column names
def clean_column_names(df):
    df = df.copy()

    df.columns = (
        df.columns.astype(str)
        .str.strip()
        .str.upper()
        .str.replace(r"\s+", "_", regex=True)
        .str.replace(r"[^A-Z0-9_]", "", regex=True)
    )

    return df


# 2. Remove duplicate rows
def remove_duplicates(df, subset=None, keep="first"):
    return df.drop_duplicates(
        subset=subset,
        keep=keep
    ).reset_index(drop=True)


# 3. Remove empty rows
def remove_empty_rows(df):
    return df.dropna(how="all").reset_index(drop=True)


# 4. Remove empty columns
def remove_empty_columns(df):
    return df.dropna(axis=1, how="all")


# 5. Remove extra spaces from text
def strip_whitespace(df):
    df = df.copy()

    for col in df.select_dtypes(include=["object", "string"]):
        df[col] = df[col].map(
            lambda x: x.strip() if isinstance(x, str) else x
        )

    return df


# 6. Replace empty strings with missing values
def replace_empty_strings(df):
    return df.replace(r"^\s*$", pd.NA, regex=True)


# 7. Fill missing values
def fill_missing_values(df, values):
    return df.fillna(values)


# 8. Drop missing values
def drop_missing_values(df, subset=None):
    return df.dropna(subset=subset).reset_index(drop=True)


# 9. Convert columns to numeric
def convert_to_numeric(df, columns):
    df = df.copy()

    for col in columns:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    return df


# 10. Convert columns to datetime
def convert_to_datetime(df, columns, date_format=None):
    df = df.copy()

    for col in columns:
        df[col] = pd.to_datetime(
            df[col],
            format=date_format,
            errors="coerce"
        )

    return df


# 11. Standardize text case
def standardize_text(df, columns, case="lower"):
    df = df.copy()

    if case not in ["lower", "upper", "title"]:
        raise ValueError("Use lower, upper, or title.")

    for col in columns:
        df[col] = df[col].astype("string")
        df[col] = getattr(df[col].str, case)()

    return df


# 12. Basic automated data cleaning
def basic_cleaning(df):
    df = clean_column_names(df)
    df = strip_whitespace(df)
    df = replace_empty_strings(df)
    df = remove_empty_rows(df)
    df = remove_empty_columns(df)
    df = remove_duplicates(df)

    return df