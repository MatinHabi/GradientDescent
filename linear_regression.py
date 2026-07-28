import numpy as np
from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split

import matplotlib.pyplot as plt
import pandas as pd
import copy
import math

data = fetch_california_housing()

x_train, y_train = data.data, data.target

print("Type of x_train:", type(x_train))
print("first 5 elements of x_train area:\n", x_train[:5])

print("type of y_train:", type(y_train))
print("first 5 elements of y_train area:\n", y_train[:5])

print ('The shape of x_train is:', x_train.shape)
print ('The shape of y_train is: ', y_train.shape)
print ('Number of training examples (m):', len(x_train))

plt.scatter(x_train[:100,0], y_train[:100], marker = 'x', c= 'r') #x_train[:26,0] means "all rows column 0"

plt.title("Graph")
plt.ylabel("y-axis")
plt.xlabel("x-axis")
plt.show()

def compute_cost(x,y,w,b):
    #number of training examples
    m = x.shape[0]

    total_cost = 0

    cost_sum = 0
    for i in range(m):
        f_wb = w*x[i]+b
        cost = (f_wb - y[i])**2
        cost_sum = cost_sum + cost
    
    total_cost = (1/(2*m))*cost_sum

    return total_cost
