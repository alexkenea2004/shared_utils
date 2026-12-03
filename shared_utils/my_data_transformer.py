"""Reusable data transformation functions."""

import pandas as pd
import numpy as np


# 1. Rename columns
def rename_columns(df, column_mapping):
    return df.rename(columns=column_mapping)


# 2. Select specific columns
def select_columns(df, columns):
    return df[columns].copy()


# 3. Drop unnecessary columns
def drop_columns(df, columns):
    return df.drop(columns=columns)


# 4. Change data types
def change_data_types(df, dtype_mapping):
    return df.astype(dtype_mapping)


# 5. Filter rows based on a condition
def filter_rows(df, condition):
    return df.loc[condition].copy()


# 6. Sort data
def sort_data(df, columns, ascending=True):
    return df.sort_values(
        by=columns,
        ascending=ascending
    ).reset_index(drop=True)


# 7. Create a calculated column
def create_calculated_column(df, column_name, calculation):
    df = df.copy()
    df[column_name] = calculation(df)

    return df


# 8. Extract date components
def extract_date_parts(df, column):
    df = df.copy()

    df[column] = pd.to_datetime(
        df[column], errors="coerce"
    )

    df[f"{column}_YEAR"] = df[column].dt.year
    df[f"{column}_MONTH"] = df[column].dt.month
    df[f"{column}_MONTH_NAME"] = df[column].dt.month_name()
    df[f"{column}_DAY"] = df[column].dt.day
    df[f"{column}_QUARTER"] = df[column].dt.quarter
    df[f"{column}_DAY_NAME"] = df[column].dt.day_name()

    return df


# 9. Group and aggregate data
def group_and_aggregate(df, group_columns, aggregations):
    return (
        df.groupby(group_columns, dropna=False)
        .agg(aggregations)
        .reset_index()
    )


# 10. Merge two datasets
def merge_dataframes(
    left_df,
    right_df,
    on=None,
    how="inner",
    **kwargs
):
    return pd.merge(
        left_df,
        right_df,
        on=on,
        how=how,
        **kwargs
    )


# 11. Combine multiple datasets
def concatenate_dataframes(dataframes, axis=0):
    return pd.concat(
        dataframes,
        axis=axis,
        ignore_index=(axis == 0)
    )


# 12. Create a pivot table
def create_pivot_table(
    df,
    index,
    values,
    columns=None,
    aggfunc="sum",
    fill_value=0
):
    return pd.pivot_table(
        df,
        index=index,
        values=values,
        columns=columns,
        aggfunc=aggfunc,
        fill_value=fill_value
    )


# 13. Unpivot data
def unpivot_data(
    df,
    id_vars,
    value_vars,
    var_name="ATTRIBUTE",
    value_name="VALUE"
):
    return pd.melt(
        df,
        id_vars=id_vars,
        value_vars=value_vars,
        var_name=var_name,
        value_name=value_name
    )


# 14. Categorize numeric values
def categorize_values(df, column, bins, labels, new_column):
    df = df.copy()

    df[new_column] = pd.cut(
        df[column],
        bins=bins,
        labels=labels,
        include_lowest=True
    )

    return df


# 15. Normalize numeric columns (Min-Max)
def normalize_columns(df, columns):
    df = df.copy()

    for col in columns:
        minimum = df[col].min()
        maximum = df[col].max()

        if pd.isna(minimum) or pd.isna(maximum):
            continue

        if maximum == minimum:
            df[col] = df[col].where(df[col].isna(), 0)
        else:
            df[col] = (
                (df[col] - minimum) /
                (maximum - minimum)
            )

    return df


# 16. Standardize numeric columns (Z-score)
def standardize_columns(df, columns):
    df = df.copy()

    for col in columns:
        mean = df[col].mean()
        std = df[col].std(ddof=0)

        if pd.isna(std):
            continue

        if std == 0:
            df[col] = df[col].where(df[col].isna(), 0)
        else:
            df[col] = (df[col] - mean) / std

    return df


# 17. Calculate percentage contribution
def calculate_percentage(df, column, new_column):
    df = df.copy()

    total = df[column].sum()

    if total == 0:
        df[new_column] = np.nan
    else:
        df[new_column] = (df[column] / total) * 100

    return df


# 18. Replace values
def replace_values(df, column, mapping):
    df = df.copy()
    df[column] = df[column].replace(mapping)

    return df