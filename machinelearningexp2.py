# Basic libraries
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# For machine learning
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.metrics import mean_squared_error, r2_score


from sklearn.datasets import fetch_california_housing

# Load dataset
data = fetch_california_housing()
X = pd.DataFrame(data.data, columns=data.feature_names)
y = pd.Series(data.target, name='Target')

# Show the first few rows
X.head()


X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

print("Training set size:", X_train.shape)
print("Test set size:", X_test.shape)


# Create the model
lr = LinearRegression()

# Fit on training data
lr.fit(X_train, y_train)

# Predict on test data
y_pred_lr = lr.predict(X_test)

# Evaluate
mse_lr = mean_squared_error(y_test, y_pred_lr)
r2_lr = r2_score(y_test, y_pred_lr)

print("Linear Regression:")
print("MSE:", mse_lr)
print("R2 Score:", r2_lr)


# Create Ridge regression model with alpha=1.0 (default)
ridge = Ridge(alpha=1.0)

# Fit the model
ridge.fit(X_train, y_train)

# Predict and evaluate
y_pred_ridge = ridge.predict(X_test)
mse_ridge = mean_squared_error(y_test, y_pred_ridge)
r2_ridge = r2_score(y_test, y_pred_ridge)

print("Ridge Regression:")
print("MSE:", mse_ridge)
print("R2 Score:", r2_ridge)


# Create Lasso regression model with alpha=0.1
lasso = Lasso(alpha=0.1)

# Fit the model
lasso.fit(X_train, y_train)

# Predict and evaluate
y_pred_lasso = lasso.predict(X_test)
mse_lasso = mean_squared_error(y_test, y_pred_lasso)
r2_lasso = r2_score(y_test, y_pred_lasso)

print("Lasso Regression:")
print("MSE:", mse_lasso)
print("R2 Score:", r2_lasso)


plt.figure(figsize=(12,6))

plt.plot(lr.coef_, label='Linear', marker='o')
plt.plot(ridge.coef_, label='Ridge', marker='x')
plt.plot(lasso.coef_, label='Lasso', marker='s')

plt.title('Comparison of Model Coefficients')
plt.xlabel('Feature Index')
plt.ylabel('Coefficient Value')
plt.legend()
plt.grid(True)
plt.show()
