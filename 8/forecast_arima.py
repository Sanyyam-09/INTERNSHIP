import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from statsmodels.tsa.arima.model import ARIMA
from sklearn.metrics import mean_squared_error
from datetime import timedelta

# 1. Simulate 100 days of energy data
np.random.seed(42)
dates = pd.date_range(start="2023-01-01", periods=100, freq='D')
trend = np.linspace(50, 70, 100)                     # gradual increase in usage
seasonality = 5 * np.sin(np.linspace(0, 3*np.pi, 100))  # seasonal effect
noise = np.random.normal(0, 2, 100)                  # random noise
consumption = trend + seasonality + noise

df = pd.DataFrame({'date': dates, 'consumption': consumption})
df.set_index("date", inplace=True)

# 2. Train/test split
train = df[:-7]
test = df[-7:]

# 3. Fit ARIMA model
model = ARIMA(train["consumption"], order=(5,1,0))  # you can tune (p,d,q)
model_fit = model.fit()

# 4. Forecast next 7 days
forecast = model_fit.forecast(steps=7)

# 5. Plot
plt.figure(figsize=(10,5))
plt.plot(df.index, df["consumption"], label="Actual")
plt.plot(test.index, forecast, label="Forecast (test)", color="orange", linestyle="--")
plt.title("Simulated Daily Energy Consumption Forecast")
plt.xlabel("Date")
plt.ylabel("Energy (kWh)")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()

# 6. Evaluation
rmse = mean_squared_error(test["consumption"], forecast, squared=False)
print(f"RMSE on test set: {rmse:.2f}")