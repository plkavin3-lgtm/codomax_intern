import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# ---------------------------------------------------------
# 1. Generate a Sample Sales Dataset (with missing values)
# ---------------------------------------------------------
np.random.seed(42)
num_rows = 200

products = ['Laptop', 'Smartphone', 'Headphones', 'Keyboard', 'Monitor', 'Mouse']
cities = ['Chennai', 'Bengaluru', 'Mumbai', 'Hyderabad', 'Coimbatore']
prices = {'Laptop': 55000, 'Smartphone': 25000, 'Headphones': 2500, 'Keyboard': 1500, 'Monitor': 12000, 'Mouse': 800}

data = {
    'Order_ID': range(1001, 1001 + num_rows),
    'Order_Date': pd.to_datetime(np.random.choice(pd.date_range('2026-01-01', '2026-12-31'), num_rows)),
    'Product': np.random.choice(products, num_rows),
    'City': np.random.choice(cities, num_rows),
    'Quantity': np.random.randint(1, 5, num_rows)
}

df = pd.DataFrame(data)
df['Unit_Price'] = df['Product'].map(prices)

# Introduce a few missing values intentionally to demonstrate data cleaning
df.loc[5, 'Quantity'] = np.nan
df.loc[20, 'City'] = np.nan
df.loc[45, 'Quantity'] = np.nan

# Save raw dataset to CSV (simulating a real-world CSV file)
df.to_csv('sales_data.csv', index=False)
print("Raw 'sales_data.csv' created successfully!\n")

# ---------------------------------------------------------
# 2. Import & Clean Data with Pandas
# ---------------------------------------------------------
sales_df = pd.read_csv('sales_data.csv')

print("--- Missing Values Before Cleaning ---")
print(sales_df.isnull().sum())

# Handle missing values
sales_df['Quantity'] = sales_df['Quantity'].fillna(sales_df['Quantity'].median())
sales_df['City'] = sales_df['City'].fillna(sales_df['City'].mode()[0])

# Drop duplicate rows if any
sales_df.drop_duplicates(inplace=True)

# Convert Order_Date to datetime and create derived columns
sales_df['Order_Date'] = pd.to_datetime(sales_df['Order_Date'])
sales_df['Total_Sales'] = sales_df['Quantity'] * sales_df['Unit_Price']
sales_df['Month'] = sales_df['Order_Date'].dt.to_period('M')

print("\n--- Missing Values After Cleaning ---")
print(sales_df.isnull().sum())
print(f"\nTotal Revenue: ₹{sales_df['Total_Sales'].sum():,.2f}")

# ---------------------------------------------------------
# 3. Exploratory Data Analysis (EDA)
# ---------------------------------------------------------
# A. Monthly Sales
monthly_sales = sales_df.groupby('Month')['Total_Sales'].sum()

# B. Top-Selling Products (by Revenue)
product_sales = sales_df.groupby('Product')['Total_Sales'].sum().sort_values(ascending=False)

# C. Sales by City
city_sales = sales_df.groupby('City')['Total_Sales'].sum().sort_values(ascending=False)

print("\n--- Top-Selling Products ---")
print(product_sales)
print("\n--- Sales by City ---")
print(city_sales)

# ---------------------------------------------------------
# 4. Data Visualization with Matplotlib
# ---------------------------------------------------------
fig, axes = plt.subplots(1, 3, figsize=(18, 5))
fig.suptitle('Sales Data Analysis Dashboard (2026)', fontsize=16, fontweight='bold')

# Chart 1: Monthly Sales Trend (Line Chart)
monthly_sales.index = monthly_sales.index.astype(str)
axes[0].plot(monthly_sales.index, monthly_sales.values / 1e5, marker='o', color='#2563EB', linewidth=2)
axes[0].set_title('Monthly Sales Trend')
axes[0].set_xlabel('Month')
axes[0].set_ylabel('Sales (in Lakhs ₹)')
axes[0].tick_params(axis='x', rotation=45)
axes[0].grid(True, linestyle='--', alpha=0.5)

# Chart 2: Top-Selling Products (Bar Chart)
axes[1].bar(product_sales.index, product_sales.values / 1e5, color='#10B981')
axes[1].set_title('Revenue by Product')
axes[1].set_xlabel('Product')
axes[1].set_ylabel('Sales (in Lakhs ₹)')
axes[1].tick_params(axis='x', rotation=30)

# Chart 3: Sales by City (Horizontal Bar Chart)
axes[2].barh(city_sales.index[::-1], city_sales.values[::-1] / 1e5, color='#F59E0B')
axes[2].set_title('Sales by City')
axes[2].set_xlabel('Sales (in Lakhs ₹)')

plt.tight_layout()
plt.savefig('sales_analysis_dashboard.png', dpi=300)
plt.show()
print("\nDashboard chart saved as 'sales_analysis_dashboard.png'!")