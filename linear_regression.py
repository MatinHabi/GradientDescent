import numpy as np
from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split

data = fetch_california_housing()
x, y = data.data, data.target

"""
print(x.shape)
print(data.feature_names)
print(y[:5])

"""
print(x)