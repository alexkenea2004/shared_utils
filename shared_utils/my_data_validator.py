"""Reusable data validation functions."""

import pandas as pd


# 1. Get dataset overview
def data_overview(df):
    return {
        "rows": df.shape[0],
        "columns": df.shape[1],
        "duplicate_rows": int(df.duplicated().sum()),
        "missing_values": int(df.isna().sum().sum()),
        "memory_usage_mb": round(
            df.memory_usage(deep=True).sum() / 1024**2, 2
        )
    }


# 2. Check missing values
def check_missing_values(df):
    report = pd.DataFrame({
        "missing_count": df.isna().sum(),
        "missing_percentage": df.isna().mean() * 100
    })

    return report.round(2).sort_values(
        "missing_percentage", ascending=False
    )


# 3. Check duplicate rows
def check_duplicates(df, subset=None):
    return df[df.duplicated(subset=subset, keep=False)]


# 4. Check data types
def check_data_types(df):
    return df.dtypes.astype(str).to_frame("data_type")


# 5. Check required columns
def check_required_columns(df, required_columns):
    missing = [
        col for col in required_columns
        if col not in df.columns
    ]

    return {
        "valid": len(missing) == 0,
        "missing_columns": missing
    }


# 6. Check unique values
def check_unique_values(df):
    return df.nunique().to_frame("unique_count")


# 7. Check duplicate column names
def check_duplicate_columns(df):
    return df.columns[df.columns.duplicated()].tolist()


# 8. Check numeric ranges
def check_numeric_range(df, column, min_value, max_value):
    return df[
        (df[column] < min_value) |
        (df[column] > max_value)
    ]


# 9. Check negative values
def check_negative_values(df, column):
    return df[df[column] < 0]


# 10. Check invalid categories
def check_invalid_categories(df, column, valid_values):
    return df[
        df[column].notna() &
        ~df[column].isin(valid_values)
    ]


# 11. Detect outliers using IQR
def detect_outliers_iqr(df, column, multiplier=1.5):
    q1 = df[column].quantile(0.25)
    q3 = df[column].quantile(0.75)

    iqr = q3 - q1

    lower_bound = q1 - multiplier * iqr
    upper_bound = q3 + multiplier * iqr

    return df[
        (df[column] < lower_bound) |
        (df[column] > upper_bound)
    ]


# 12. Generate a data quality report
def data_quality_report(df):
    return {
        "overview": data_overview(df),
        "missing_values": check_missing_values(df),
        "duplicate_rows": check_duplicates(df),
        "data_types": check_data_types(df),
        "unique_values": check_unique_values(df),
        "duplicate_columns": check_duplicate_columns(df)
    }