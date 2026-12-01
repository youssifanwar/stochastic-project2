import numpy as np
import pandas as pd

# read the 3 files and sort them by time
train = pd.read_csv("datatraining.csv")
train = train.sort_values("date")
test1 = pd.read_csv("datatest.csv")
test1 = test1.sort_values("date")
test2 = pd.read_csv("datatest2.csv")
test2 = test2.sort_values("date")

print("sizes:", len(train), len(test1), len(test2))
print("missing values in train:", train.isnull().sum().sum())

# the real occupancy is saved separately, we only use it at the end
labels_train = train["Occupancy"].values
labels_test1 = test1["Occupancy"].values
labels_test2 = test2["Occupancy"].values

# limits for CO2 are calculated from the training file only
low_cut = train["CO2"].quantile(0.33)
high_cut = train["CO2"].quantile(0.67)
print("limits:", low_cut, high_cut)

# 0 = low, 1 = medium, 2 = high
def make_symbols(values):
    symbols = np.zeros(len(values), dtype=int)
    for i, v in enumerate(values):
        if v <= low_cut:
            symbols[i] = 0
        elif v <= high_cut:
            symbols[i] = 1
        else:
            symbols[i] = 2
    return symbols

obs_train = make_symbols(train["CO2"].values)
obs_test1 = make_symbols(test1["CO2"].values)
obs_test2 = make_symbols(test2["CO2"].values)

print("train:", np.bincount(obs_train))
print("test1:", np.bincount(obs_test1))
print("test2:", np.bincount(obs_test2))

np.save("obs_train.npy", obs_train)
np.save("obs_test1.npy", obs_test1)
np.save("obs_test2.npy", obs_test2)
np.save("labels_train.npy", labels_train)
np.save("labels_test1.npy", labels_test1)
np.save("labels_test2.npy", labels_test2)