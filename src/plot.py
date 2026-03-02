import numpy as np 
import matplotlib.pyplot as plt 
from sklearn.linear_model import LinearRegression 
import statsmodels.api as sm 
from scipy import stats

midterm = np.array([82,73,95,66,84,89,51,82,75,90,60,81,34,49,87], dtype=float) 
final = np.array([76,83,89,76,79,73,62,89,77,85,48,69,51,25,74], dtype=float) 
X = midterm.reshape(-1, 1)
y = final

model = LinearRegression() 
model.fit(X, y) 
intercept = model.intercept_ 
slope = model.coef_[0]
print("\n=== Least-Squares Regression ===") 
print(f"Regression equation: Final = {intercept:.3f} + {slope:.3f} * Midterm")

X_sm = sm.add_constant(X)
ols_model = sm.OLS(y, X_sm).fit()

print("\n=== Significance Test (OLS Summary) ===") 
print(ols_model.summary())

x0 = 82 
y_hat = model.predict([[x0]])[0]

n = len(X)
y_pred_all = model.predict(X)
residuals = y - y_pred_all
s_err = np.sqrt(np.sum(residuals**2) / (n - 2))

x_mean = np.mean(midterm)
Sxx = np.sum((midterm - x_mean)**2)

t_val = stats.t.ppf(0.975, df=n-2)

PI_low = y_hat - t_val * s_err * np.sqrt(1 + 1/n + (x0 - x_mean)**2 / Sxx)
PI_high = y_hat + t_val * s_err * np.sqrt(1 + 1/n + (x0 - x_mean)**2 / Sxx) 

print("\n=== 95% Prediction Interval ===")
print(f"Predicted final score for midterm = {x0}: {y_hat:.2f}")
print(f"95% Prediction Interval: [{PI_low:.2f}, {PI_high:.2f}]")

plt.scatter(midterm, final, color='blue', label='Actual Data')
plt.plot(midterm, model.predict(X), color='red', label='Regression Line')
plt.xlabel("Midterm Score")
plt.ylabel("Final Score")
plt.title("Midterm vs Final Exam Regression")
plt.legend()
plt.grid(True)
plt.show()