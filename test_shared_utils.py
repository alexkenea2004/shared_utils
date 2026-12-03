import pandas as pd

from shared_utils import my_data_cleaner as dc
from shared_utils import my_data_validator as dv
from shared_utils import my_data_transformer as dt


# 1. Create sample data
data = {
    " Product Name ": ["Laptop ", "Monitor", "Laptop ", "Mouse", None],
    "Quantity": [2, 3, 2, 5, None],
    "Unit Price": [1200, 300, 1200, 25, None]
}

df = pd.DataFrame(data)

print("\n--- ORIGINAL DATA ---")
print(df)


# 2. Validate original data
print("\n--- DATA OVERVIEW ---")
print(dv.data_overview(df))

print("\n--- MISSING VALUES ---")
print(dv.check_missing_values(df))


# 3. Clean data
df = dc.basic_cleaning(df)

print("\n--- CLEANED DATA ---")
print(df)


# 4. Transform data
df = dt.create_calculated_column(
    df,
    "TOTAL_SALES",
    lambda x: x["QUANTITY"] * x["UNIT_PRICE"]
)

print("\n--- TRANSFORMED DATA ---")
print(df)


# 5. Aggregate data
summary = dt.group_and_aggregate(
    df,
    ["PRODUCT_NAME"],
    {"TOTAL_SALES": "sum"}
)

print("\n--- SALES SUMMARY ---")
print(summary)


# 6. Final validation
print("\n--- FINAL DATA OVERVIEW ---")
print(dv.data_overview(df))


# 7. Automated checks
assert len(df) == 3
assert df.duplicated().sum() == 0
assert df.isna().sum().sum() == 0
assert df["TOTAL_SALES"].sum() == 3425

print("\nAll tests passed successfully!")