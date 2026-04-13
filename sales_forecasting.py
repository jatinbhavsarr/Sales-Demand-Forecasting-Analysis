import pandas as pd
from sklearn.linear_model import LinearRegression
import matplotlib.pyplot as plt

# Sample time-series sales data
data = {
    "Month": [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12],
    "Sales": [200, 220, 250, 270, 300, 320, 340, 360, 390, 410, 430, 460]
}

df = pd.DataFrame(data)

X = df[["Month"]]
y = df["Sales"]

model = LinearRegression()
model.fit(X, y)

future_months = pd.DataFrame({"Month": [13, 14, 15, 16, 17, 18]})
future_predictions = model.predict(future_months)

forecast_df = pd.DataFrame({
    "Month": future_months["Month"],
    "Predicted_Sales": future_predictions
})

print("Forecasted Sales:\n")
print(forecast_df)

plt.figure(figsize=(8, 5))
plt.plot(df["Month"], df["Sales"], marker="o", label="Actual Sales")
plt.plot(future_months["Month"], future_predictions, marker="o", linestyle="--", label="Forecasted Sales")
plt.xlabel("Month")
plt.ylabel("Sales")
plt.title("Sales Forecasting")
plt.legend()
plt.grid(True)
plt.show()
