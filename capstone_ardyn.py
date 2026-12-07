
"""
ISM2411 Capstone - Employee Retention Analysis
Author: Ardyn Fernandez
Date: December 6, 2026

Business Questions:
1. Which departments experience disproportionately high employee turnover?
2. How does employee training relate to turnover?
3. How does the size of an employee's most recent raise relate to turnover?

AI Disclosure: ChatGPT assisted with data cleaning and understanding the components that are necessary for the analysis.
"""

import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path


# ── 1. LOAD ──

BASE = Path(__file__).resolve().parent
DATA_FILE = BASE / "data/capstone_hr.csv"
CHARTS = BASE / "charts"

# Create the charts folder if it does not already exist.
CHARTS.mkdir(exist_ok=True)

df = pd.read_csv(DATA_FILE)

print("Raw shape:", df.shape)

print("\nFirst five rows:")
print(df.head())

print("\nDataset information:")
df.info()

print("\nMissing values:")
print(df.isnull().sum())

print("\nDescriptive statistics:")
print(df.describe())

print("\nDuplicate rows:")
print(df.duplicated().sum())

# ── 2. CLEAN ──

# Standardize column names to make them easier to reference.
df.columns = df.columns.str.strip().str.lower().str.replace(" ", "_")

# Remove exact duplicates so employees are not counted twice.
df = df.drop_duplicates().copy()

# Convert mixed date formats and mark invalid dates as missing.
# Retain employees with missing dates because tenure is not being analyzed.
df["hire_date"] = df["hire_date"].apply(
    lambda value: pd.to_datetime(value, errors="coerce")
)

# Remove currency symbols and commas so monetary values can be calculated.
# Negative raises are retained because they represent salary reductions.
for column in ["annual_salary", "last_raise"]:
    df[column] = pd.to_numeric(
        df[column].str.replace("$", "", regex=False)
        .str.replace(",", "", regex=False),
        errors="coerce"
    )

# Standardize department capitalization and remove extra spaces.
df["department"] = df["department"].str.strip().str.title()

# Correct department misspellings so employees are grouped accurately.
df["department"] = df["department"].replace({
    "Customer Suport": "Customer Support",
    "Engneering": "Engineering"
})

# Replace missing locations with Unknown instead of guessing.
df["location"] = df["location"].fillna("Unknown")

# Missing performance ratings are retained as missing.
# Filling them would introduce estimated ratings that are not needed
# for any of the three business questions.

# Replace impossible training hours with missing values.
# These employees remain available for the other business questions.
df.loc[df["training_hours"] == 9999, "training_hours"] = float("nan")

print("\nClean shape:", df.shape)

print("\nRemaining missing values:")
print(df.isna().sum())

# Verify that each employee is unique and employment status is valid.
assert df["employee_id"].is_unique
assert df["left_company"].isin(["Yes", "No"]).all()

# ── 3. DERIVED COLUMNS ─────────────────────────────────────────

# Convert employment status into numbers to calculate turnover rates.
# 1 represents an employee who left and 0 represents one who stayed.
df["left"] = df["left_company"].eq("Yes").astype(int)

# Group employees by training hours for meaningful comparisons.
df["training_group"] = pd.cut(
    df["training_hours"],
    bins=[-1, 0, 10, 30, float("inf")],
    labels=["0", "1-10", "11-30", "31+"]
)

# Group salary adjustments by size, including negative adjustments.
df["raise_group"] = pd.cut(
    df["last_raise"],
    bins=[-float("inf"), -0.01, 0, 2000, 5000, float("inf")],
    labels=[
        "Pay cut",
        "No raise",
        "$0.01-2k",
        "Over $2k-5k",
        "Over $5k"
    ]
)


# ── 4. DESCRIPTIVE SUMMARY ─────────────────────────────────────

print("\nDescriptive statistics for cleaned data:")
print(df.describe())

total_employees = len(df)
employees_left = df["left"].sum()
employees_retained = total_employees - employees_left
overall_turnover = df["left"].mean() * 100

print("\nEMPLOYEE RETENTION SUMMARY")
print("Total employees:", total_employees)
print("Employees who left:", employees_left)
print("Employees retained:", employees_retained)
print(f"Overall turnover rate: {overall_turnover:.2f}%")

print("\nEmployees by department:")
print(df["department"].value_counts())


# ── 5. BUSINESS QUESTION 1 ────────────────────────────────────

# Which departments experience disproportionately high turnover?

department_summary = df.groupby("department")["left"].agg(
    ["size", "sum", "mean"]
)

department_summary.columns = [
    "total_employees",
    "employees_left",
    "turnover_rate"
]

department_summary["turnover_rate"] *= 100

department_summary = department_summary.sort_values(
    "turnover_rate", ascending=False
)

print("\nQUESTION 1: Turnover by department")
print(department_summary.round(2))

# Calculate Customer Support's share of employees and departures.
support_employees = department_summary.loc[
    "Customer Support", "total_employees"
]

support_departures = department_summary.loc[
    "Customer Support", "employees_left"
]

support_employee_share = support_employees / total_employees * 100
support_departure_share = support_departures / employees_left * 100

print(f"\nCustomer Support employee share: {support_employee_share:.2f}%")
print(f"Customer Support departure share: {support_departure_share:.2f}%")

# Highlight departments above the company-wide turnover rate.
colors = [
    "#B65B43" if rate > overall_turnover else "#287D83"
    for rate in department_summary["turnover_rate"]
]

plt.figure(figsize=(10, 6))

bars = plt.bar(
    department_summary.index,
    department_summary["turnover_rate"],
    color=colors
)

plt.axhline(
    overall_turnover,
    color="gray",
    linestyle="--",
    label=f"Company average: {overall_turnover:.1f}%"
)

plt.bar_label(bars, fmt="%.1f%%", padding=3)

plt.title("Customer Support Has the Highest Employee Turnover")
plt.xlabel("Department")
plt.ylabel("Employees Who Left (%)")
plt.xticks(rotation=25, ha="right")
plt.ylim(0, department_summary["turnover_rate"].max() * 1.25)
plt.legend()
plt.tight_layout()

plt.savefig(
    CHARTS / "department.png",
    dpi=150,
    bbox_inches="tight"
)

plt.show()
plt.close()

# Finding: Customer Support has a turnover rate of approximately
# 41.33%, more than twice that of every other department.
# Management should prioritize retention efforts in Customer Support.

# ── 6. BUSINESS QUESTION 2 ────────────────────────────────────

# How does employee training relate to turnover?

training_summary = df.groupby(
    "training_group", observed=True
)["left"].agg(["size", "sum", "mean"])

training_summary.columns = [
    "total_employees",
    "employees_left",
    "turnover_rate"
]

training_summary["turnover_rate"] *= 100

print("\nQUESTION 2: Turnover by training hours")
print(training_summary.round(2))

training_difference = (
    training_summary.loc["1-10", "turnover_rate"]
    - training_summary.loc["31+", "turnover_rate"]
)

print(
    f"\nTurnover difference between 1-10 and 31+ hours: "
    f"{training_difference:.2f} percentage points"
)

colors = [
    "#B65B43" if rate > overall_turnover else "#287D83"
    for rate in training_summary["turnover_rate"]
]

plt.figure(figsize=(9, 5))

bars = plt.bar(
    training_summary.index.astype(str),
    training_summary["turnover_rate"],
    color=colors
)

plt.axhline(
    overall_turnover,
    color="gray",
    linestyle="--",
    label=f"Company average: {overall_turnover:.1f}%"
)

plt.bar_label(bars, fmt="%.1f%%", padding=3)

plt.title("Employee Turnover by Training Hours")
plt.xlabel("Employee Training Hours")
plt.ylabel("Employees Who Left (%)")
plt.ylim(0, training_summary["turnover_rate"].max() * 1.25)
plt.legend()
plt.tight_layout()

plt.savefig(
    CHARTS / "training.png",
    dpi=150,
    bbox_inches="tight"
)

plt.show()
plt.close()

# Finding: Employees with 1-10 hours of training have a turnover
# rate of approximately 31.89%, compared with 14.33% for employees
# receiving more than 30 hours.
# Management should consider testing expanded training programs.


# ── 7. BUSINESS QUESTION 3 ────────────────────────────────────

# How does the size of an employee's most recent raise relate to turnover?

raise_summary = df.groupby(
    "raise_group", observed=True
)["left"].agg(["size", "sum", "mean"])

raise_summary.columns = [
    "total_employees",
    "employees_left",
    "turnover_rate"
]

raise_summary["turnover_rate"] *= 100

print("\nQUESTION 3: Turnover by salary adjustment")
print(raise_summary.round(2))

raise_difference = (
    float(raise_summary.loc["$0.01-2k", "turnover_rate"])
    - float(raise_summary.loc["Over $5k", "turnover_rate"])
)

print(
    f"\nTurnover difference between small and large raises: "
    f"{raise_difference:.2f} percentage points"
)

colors = [
    "#B65B43" if rate > overall_turnover else "#287D83"
    for rate in raise_summary["turnover_rate"]
]

plt.figure(figsize=(10, 5))

bars = plt.bar(
    raise_summary.index.astype(str),
    raise_summary["turnover_rate"],
    color=colors
)

plt.axhline(
    overall_turnover,
    color="gray",
    linestyle="--",
    label=f"Company average: {overall_turnover:.1f}%"
)

plt.bar_label(bars, fmt="%.1f%%", padding=3)

plt.title("Employee Turnover by Most Recent Salary Adjustment")
plt.xlabel("Most Recent Salary Adjustment (USD)")
plt.ylabel("Employees Who Left (%)")
plt.ylim(0, raise_summary["turnover_rate"].max() * 1.25)
plt.legend()
plt.tight_layout()

plt.savefig(
    CHARTS / "raises.png",
    dpi=150,
    bbox_inches="tight"
)

plt.show()
plt.close()

# Finding: Employees receiving positive raises of $2,000 or less
# have a turnover rate of approximately 30.77%, compared with
# 12.66% for employees receiving raises above $5,000.
# Management should review compensation competitiveness.

# ── 8. SAVE CLEAN DATA ─────────────────────────────────────────

df.to_csv(BASE / "data/clean_data.csv", index=False)

print("\n========================================")
print("CAPSTONE COMPLETE")
print("========================================")
print("Cleaned dataset saved to data/clean_data.csv")
print("Department chart saved to charts/department.png")
print("Training chart saved to charts/training.png")
print("Salary adjustment chart saved to charts/raises.png")