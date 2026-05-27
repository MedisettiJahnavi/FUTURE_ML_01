# RESTAURANT SALES & DEMAND FORECASTING
import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(SCRIPT_DIR, "restaurant_sales_dataset.csv")

if not os.path.exists(DATA_PATH):
    print("Dataset not found. Generating a sample restaurant sales dataset...")
    np.random.seed(42)
    dates = pd.date_range(start="2024-01-01", periods=120, freq="D")
    items = [
        ("Cheeseburger", "Fast Food"),
        ("Chicken Caesar Salad", "Salads"),
        ("Margherita Pizza", "Pizza"),
        ("Pad Thai", "Asian"),
        ("Sushi Roll", "Asian"),
        ("Steak Sandwich", "Sandwiches"),
        ("Veggie Wrap", "Sandwiches"),
        ("Chocolate Cake", "Desserts"),
        ("Mango Smoothie", "Beverages"),
        ("French Fries", "Sides")
    ]
    rows = []
    for date in dates:
        for item_name, category in items:
            quantity = np.random.poisson(7)
            price = round(np.random.uniform(4.5, 18.5), 2)
            total_sales = quantity * price
            rows.append(
                {
                    "Date": date.strftime("%Y-%m-%d"),
                    "Item_Name": item_name,
                    "Category": category,
                    "Quantity": quantity,
                    "Price": price,
                    "Total_Sales": round(total_sales, 2)
                }
            )
    sample_df = pd.DataFrame(rows)
    sample_df.to_csv(DATA_PATH, index=False)
    print(f"Sample dataset created at: {DATA_PATH}")

print("\nLoading dataset from:", DATA_PATH)
data = pd.read_csv(DATA_PATH)
print("\nDATASET HEAD\n")
print(data.head())
print("\nDATASET SHAPE\n")
print(data.shape)
print("\nMISSING VALUES\n")
print(data.isnull().sum())

# Ensure date parsing and feature extraction
if "Date" in data.columns:
    data["Date"] = pd.to_datetime(data["Date"], errors="coerce")
    data["Day"] = data["Date"].dt.day
    data["Month"] = data["Date"].dt.month
    data["Year"] = data["Date"].dt.year

# Fill or compute Total_Sales if necessary
if "Total_Sales" not in data.columns and "Quantity" in data.columns and "Price" in data.columns:
    data["Total_Sales"] = data["Quantity"] * data["Price"]

required_columns = ["Quantity", "Price", "Total_Sales", "Month"]
missing_cols = [col for col in required_columns if col not in data.columns]
if missing_cols:
    raise ValueError(f"Missing required columns: {missing_cols}")

# Drop rows with missing values in the required features
data = data.dropna(subset=required_columns)

print("\nTOTAL SALES\n")
print(data["Total_Sales"].sum())
print("\nAVERAGE SALES\n")
print(data["Total_Sales"].mean())

# Top-selling food items
if "Item_Name" in data.columns:
    top_items = data.groupby("Item_Name")["Quantity"].sum().sort_values(ascending=False)
    print("\nTOP SELLING ITEMS\n")
    print(top_items)
    plt.figure(figsize=(10, 5))
    top_items.plot(kind="bar", color="#2c7fb8")
    plt.title("Top Selling Food Items")
    plt.xlabel("Food Items")
    plt.ylabel("Quantity Sold")
    plt.tight_layout()
    plt.savefig(os.path.join(SCRIPT_DIR, "top_selling_items.png"))
    plt.close()
else:
    print("Item_Name column is missing; skipping top-selling items chart.")

# Monthly sales trend
monthly_sales = data.groupby("Month")["Total_Sales"].sum()
plt.figure(figsize=(10, 5))
monthly_sales.plot(marker="o", color="#ff7f0e")
plt.title("Monthly Sales Trend")
plt.xlabel("Month")
plt.ylabel("Total Sales")
plt.grid(True)
plt.tight_layout()
plt.savefig(os.path.join(SCRIPT_DIR, "monthly_sales_trend.png"))
plt.close()

# Category-wise sales distribution
if "Category" in data.columns:
    category_sales = data.groupby("Category")["Total_Sales"].sum()
    plt.figure(figsize=(8, 6))
    category_sales.plot(kind="pie", autopct="%1.1f%%", startangle=90)
    plt.title("Category Wise Sales")
    plt.ylabel("")
    plt.tight_layout()
    plt.savefig(os.path.join(SCRIPT_DIR, "category_sales_distribution.png"))
    plt.close()
else:
    print("Category column is missing; skipping category sales chart.")

# Correlation heatmap
numeric_data = data[["Quantity", "Price", "Total_Sales"]]
sns.set_style("whitegrid")
plt.figure(figsize=(8, 6))
sns.heatmap(numeric_data.corr(), annot=True, cmap="coolwarm", fmt=".2f")
plt.title("Correlation Heatmap")
plt.tight_layout()
plt.savefig(os.path.join(SCRIPT_DIR, "correlation_heatmap.png"))
plt.close()

# Train a regression model
X = data[["Quantity", "Price", "Month"]]
y = data["Total_Sales"]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
model = LinearRegression()
model.fit(X_train, y_train)
predictions = model.predict(X_test)

print("\nPREDICTIONS SAMPLE\n")
print(predictions[:10])
mae = mean_absolute_error(y_test, predictions)
r2 = r2_score(y_test, predictions)
print("\nMODEL PERFORMANCE\n")
print("Mean Absolute Error:", round(mae, 2))
print("R2 Score:", round(r2, 4))

# Future sales prediction example
future_data = pd.DataFrame([[5, 14.99, 6]], columns=["Quantity", "Price", "Month"])
future_prediction = model.predict(future_data)
print("\nFUTURE SALES PREDICTION\n")
print("Predicted Sales:", round(float(future_prediction[0]), 2))

# Actual vs predicted chart
plt.figure(figsize=(10, 6))
plt.scatter(y_test, predictions, alpha=0.6, color="#1f77b4")
plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], "r--")
plt.xlabel("Actual Sales")
plt.ylabel("Predicted Sales")
plt.title("Actual vs Predicted Sales")
plt.tight_layout()
plt.savefig(os.path.join(SCRIPT_DIR, "actual_vs_predicted.png"))
plt.close()

print("\nVisualizations saved to:")
print(" - top_selling_items.png")
print(" - monthly_sales_trend.png")
print(" - category_sales_distribution.png")
print(" - correlation_heatmap.png")
print(" - actual_vs_predicted.png")
print("\nPROJECT EXECUTED SUCCESSFULLY")