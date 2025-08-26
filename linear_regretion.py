import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error

# Load dataset
df = pd.read_csv("tv_advertising.csv")

# Data preparation
X = df[['TV']]
y = df['Sales']
print(y)
print(X)


# Splitting data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Create and fit the linear regression model
model = LinearRegression()
model.fit(X_train, y_train)
print(f"Model Coefficient: {model.coef_[0]: .2f}")

#make predictions on the test set
y_pred = model.predict(X_test)

#evaluate the model
mse = mean_squared_error(y_test, y_pred)
print(f"Mean Squared Error: {mse: .2f}")

#use the model to predict new data
new_tv_advertising = [[150]]
new_sales_prediction = model.predict(new_tv_advertising)
print(f"Predicted Sales for TV Advertising spend of 150: {new_sales_prediction[0]: .2f}")

# Visualize the results
import matplotlib.pyplot as plt
plt.scatter(X, y, color='blue', label='Actual Sales')
plt.plot(X_test, y_pred, color='red', linewidth=2, label='Predicted Sales')
plt.xlabel('TV Advertising Spend')
plt.ylabel('Sales')
plt.title('TV Advertising vs Sales')
plt.legend()
plt.show()
print("Visualization complete.")