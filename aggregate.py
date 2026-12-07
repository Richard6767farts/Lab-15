"""
ISM2411 - Module 15 Lab: Aggregate & Chart (Capstone Warm-up)

Run from this folder:  python aggregate.py
Reads data/clean_sales.csv (from Lab 14) and saves all charts to charts/.
"""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # save files without needing a display window
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

# Paths are based on this file's folder, so it works no matter where you run it from
BASE = Path(__file__).resolve().parent
DATA = BASE / "data" / "clean_sales.csv"
CHARTS = BASE / "charts"
CHARTS.mkdir(exist_ok=True)

df = pd.read_csv(DATA)
# Parse dates before pulling out the month (required for Q2)
df["order_date"] = pd.to_datetime(df["order_date"], errors="coerce")

print(f"Loaded {len(df):,} rows, {df.shape[1]} columns\n")


# =============================================================================
# Q1 - Total revenue per region
# Business question: Which region brings in the most revenue?
# =============================================================================
region_rev = (
    df.groupby("region")["revenue"].sum().reset_index()
    .sort_values("revenue", ascending=False)
)

fig, ax = plt.subplots(figsize=(8, 5))
ax.bar(region_rev["region"], region_rev["revenue"], color="steelblue")
ax.set_title("Total Revenue by Region")
ax.set_xlabel("Region")
ax.set_ylabel("Total Revenue ($)")
ax.yaxis.set_major_formatter(matplotlib.ticker.StrMethodFormatter("${x:,.0f}"))
fig.tight_layout()
fig.savefig(CHARTS / "q1_revenue_by_region.png", dpi=150)
plt.close(fig)

top = region_rev.iloc[0]
q1_finding = f"{top['region']} is the top region with ${top['revenue']:,.2f} in total revenue."
print("Q1:", q1_finding, "\n")


# =============================================================================
# Q2 - Monthly revenue trend
# Business question: Which month of the year brings in the most revenue?
# =============================================================================
df["month"] = df["order_date"].dt.month
monthly = (
    df.groupby("month")["revenue"].sum()
    .reindex(range(1, 13), fill_value=0)  # make sure all 12 months show
    .reset_index()
)
month_names = ["Jan", "Feb", "Mar", "Apr", "May", "Jun",
               "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]

fig, ax = plt.subplots(figsize=(9, 5))
ax.plot(monthly["month"], monthly["revenue"], marker="o", color="darkorange")
ax.set_xticks(range(1, 13))
ax.set_xticklabels(month_names)
ax.set_title("Monthly Revenue Trend")
ax.set_xlabel("Month")
ax.set_ylabel("Total Revenue ($)")
ax.yaxis.set_major_formatter(matplotlib.ticker.StrMethodFormatter("${x:,.0f}"))
ax.grid(alpha=0.3)
fig.tight_layout()
fig.savefig(CHARTS / "q2_monthly_trend.png", dpi=150)
plt.close(fig)

peak = monthly.loc[monthly["revenue"].idxmax()]
avg_month = monthly["revenue"].mean()
pct_above = (peak["revenue"] - avg_month) / avg_month * 100
q2_finding = (f"{month_names[int(peak['month']) - 1]} is the peak month at "
              f"${peak['revenue']:,.2f}, {pct_above:.1f}% above the monthly average "
              f"of ${avg_month:,.2f}.")
print("Q2:", q2_finding, "\n")


# =============================================================================
# Q3 - Distribution of order revenue
# Business question: What does a typical order look like?
# =============================================================================
mean_rev = df["revenue"].mean()
median_rev = df["revenue"].median()
print(f"Q3: Mean revenue per order:   ${mean_rev:,.2f}")
print(f"Q3: Median revenue per order: ${median_rev:,.2f}")

fig, ax = plt.subplots(figsize=(8, 5))
ax.hist(df["revenue"], bins=20, color="seagreen", edgecolor="white")
ax.axvline(mean_rev, color="red", linestyle="--", label=f"Mean ${mean_rev:,.0f}")
ax.axvline(median_rev, color="black", linestyle=":", label=f"Median ${median_rev:,.0f}")
ax.set_title("Distribution of Revenue per Order")
ax.set_xlabel("Revenue per Order ($)")
ax.set_ylabel("Number of Orders")
ax.legend()
fig.tight_layout()
fig.savefig(CHARTS / "q3_order_distribution.png", dpi=150)
plt.close(fig)

# Skew check: mean well above median = right-skewed (a few big orders pull it up)
if mean_rev > median_rev * 1.05:
    q3_finding = ("The distribution is right-skewed (mean > median), so a few large "
                  "orders pull the mean up; the median better describes a typical order.")
elif mean_rev < median_rev * 0.95:
    q3_finding = ("The distribution is left-skewed (mean < median), so low values and "
                  "returns pull the mean down; the median better describes a typical order.")
else:
    q3_finding = ("The distribution is roughly symmetric (mean close to median), so "
                  "either the mean or the median describes a typical order well.")
print("Q3:", q3_finding, "\n")


# =============================================================================
# Q4 - Custom chart
# Business question: Which product categories drive the most revenue, and how
# much of each category's sales is lost to returns?
# =============================================================================
# Chart type: horizontal bar chart. Categories are names (not a time series), so
# bars are the right way to compare amounts. Horizontal bars keep the category
# labels readable, and sorting from largest to smallest makes the ranking obvious
# in seconds. Returns are shown as a second, lighter bar so net vs. lost revenue
# can be compared side by side for each category.
cat = df.groupby("product_category").agg(
    net_revenue=("revenue", "sum"),
    returns=("revenue", lambda s: -s[s < 0].sum()),
).sort_values("net_revenue")

fig, ax = plt.subplots(figsize=(9, 5))
y = range(len(cat))
ax.barh([i + 0.2 for i in y], cat["net_revenue"], height=0.4,
        color="steelblue", label="Net revenue")
ax.barh([i - 0.2 for i in y], cat["returns"], height=0.4,
        color="lightcoral", label="Revenue lost to returns")
ax.set_yticks(list(y))
ax.set_yticklabels(cat.index)
ax.set_title("Net Revenue vs. Returns by Product Category")
ax.set_xlabel("Revenue ($)")
ax.set_ylabel("Product Category")
ax.xaxis.set_major_formatter(matplotlib.ticker.StrMethodFormatter("${x:,.0f}"))
ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=2, frameon=False)
fig.tight_layout()
fig.savefig(CHARTS / "q4_custom.png", dpi=150)
plt.close(fig)

best_cat = cat["net_revenue"].idxmax()
worst_ret = (cat["returns"] / (cat["net_revenue"] + cat["returns"])).idxmax()
print(f"Q4: {best_cat} brings in the most net revenue "
      f"(${cat.loc[best_cat, 'net_revenue']:,.2f}); {worst_ret} loses the "
      f"largest share of its sales to returns.\n")


# =============================================================================
# Seaborn - Recreate Q1 with Seaborn
# Business question: Which region brings in the most revenue? (Seaborn version)
# =============================================================================
fig, ax = plt.subplots(figsize=(8, 5))
sns.barplot(data=df, x="region", y="revenue", estimator="sum",
            order=region_rev["region"], errorbar=None, ax=ax)
ax.set_title("Total Revenue by Region (Seaborn)")
ax.set_xlabel("Region")
ax.set_ylabel("Total Revenue ($)")
fig.tight_layout()
fig.savefig(CHARTS / "seaborn_q1_revenue_by_region.png", dpi=150)
plt.close(fig)
# Difference: Seaborn did the groupby/sum itself (estimator="sum"), so the code is
# shorter than Matplotlib, where I had to aggregate the data first. It also gives
# each bar its own color automatically.


# =============================================================================
# Multiple aggregations with .agg()
# Business question: How do regions compare on order count and order size?
# =============================================================================
region_stats = df.groupby("region").agg(
    total_revenue=("revenue", "sum"),
    order_count=("order_id", "count"),
)
region_stats["avg_order_value"] = region_stats["total_revenue"] / region_stats["order_count"]
print("Multiple aggregations by region:")
print(region_stats.round(2).sort_values("total_revenue", ascending=False))
print(f"\nMost orders: {region_stats['order_count'].idxmax()}")
print(f"Highest average order value: {region_stats['avg_order_value'].idxmax()}\n")
# Answer (fill in from the printed output above):
#   Region with the most orders: ______
#   Region with the highest average order value: ______


# =============================================================================
# Self-assessment
# =============================================================================
# 1. Could someone glancing at each chart for 10 seconds state its key finding?
#    Mostly yes. Q1 and Q4 are sorted, so the leader is obvious. Q3 has mean and
#    median lines drawn on it, so the skew is easy to see. Q2 could be improved
#    by labeling the peak month directly on the line.
#
# 2. Findings (number + context), printed when the script runs:
#    Q1: ______
#    Q2: ______
#    Q3: ______
#
# 3. What felt difficult or unclear?
#    ______

print("Findings for the self-assessment:")
print(" Q1:", q1_finding)
print(" Q2:", q2_finding)
print(" Q3:", q3_finding)
print(f"\nAll charts saved to {CHARTS.resolve()}")
