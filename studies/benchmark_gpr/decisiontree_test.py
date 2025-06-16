# Import the necessary modules and libraries
import matplotlib.pyplot as plt
import numpy as np

from sklearn.linear_model import GammaRegressor
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor, ExtraTreesRegressor

N = 100
max_depth = 10

# Create a random dataset
rng = np.random.RandomState(1)
X = np.sort(5 * rng.rand(5 * N, 1), axis=0)
y = np.sin(3 * X).ravel() + rng.randn(5 * N) / 20 + 10

# Fit regression model
regr_1 = GammaRegressor()
regr_1.fit(X, y)

# Predict
X_test = np.arange(0.0, 5.0, 0.01)[:, np.newaxis]
y_1 = regr_1.predict(X_test)

# Plot the results
fig, ax = plt.subplots(nrows=1, ncols=1)
ax.scatter(X, y, s=20, ec="black", c="darkorange", label="data")
ax.plot(X_test, y_1, color="cornflowerblue", label=str(max_depth), linewidth=2)
fig.tight_layout()
plt.show()
