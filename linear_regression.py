import numpy as np
from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split

import matplotlib.pyplot as plt
import pandas as pd


data = fetch_california_housing()
x, y = data.data, data.target

print(x.shape)
print(data.feature_names)
print(y[:5])

#showing the data as a histogram

df = pd.DataFrame(x, columns = data.feature_names)
df["Price"] = y

df.hist(bins = 50, figsize=(12,8))
plt.tight_layout()
plt.show()

#showing the data as a scatter plot

plt.scatter(df["MedInc"], df["Price"], alpha=0.1, s=5)
plt.xlabel("Median Income")
plt.ylabel("House Price ($100k)")
plt.title("Income vs House Price")
plt.show()

#showing the data as GEOGRAPHICAL DATA on a MAP

plt.scatter(df["Longitude"], df["Latitude"], c=df["Price"], cmap="viridis", s=5, alpha=0.5)
plt.colorbar(label="Price ($100k)")
plt.xlabel("Longitude")
plt.ylabel("Latitude")
plt.title("California housing prices by location")
plt.show()