import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error
from sklearn.preprocessing import OneHotEncoder

data = pd.DataFrame({
    'area': [1500, 1800, 2400, 3000, 3500],
    'rooms': [3, 4, 3, 5, 4],
    'location': ['city', 'suburb', 'city', 'suburb', 'rural'],
    'price': [400000, 450000, 500000, 600000, 550000]
})

encoder = OneHotEncoder(sparse_output=False)
location_encoded = encoder.fit_transform(data[['location']])
location_df = pd.DataFrame(location_encoded, columns=encoder.get_feature_names_out(['location']))

df = pd.concat([data[['area', 'rooms']], location_df], axis=1)
target = data['price']

X_train, X_test, y_train, y_test = train_test_split(df, target, test_size=0.2, random_state=42)

model = LinearRegression()
model.fit(X_train, y_train)

y_pred = model.predict(X_test)
rmse = np.sqrt(mean_squared_error(y_test, y_pred))
print(f"Root Mean Square Error (RMSE): {rmse:.2f}")

plt.scatter(y_test, y_pred)
plt.xlabel("Actual Prices")
plt.ylabel("Predicted Prices")
plt.title("Actual vs Predicted House Prices")
plt.grid(True)
plt.show()
