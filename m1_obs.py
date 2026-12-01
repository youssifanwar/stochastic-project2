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

# fixed limits for Light (in Lux), same for all 3 files
# 0 = dark, 1 = dim (1 to 300), 2 = bright (above 300)
def make_symbols(values):
    symbols = np.zeros(len(values), dtype=int)
    for i, v in enumerate(values):
        if v == 0:
            symbols[i] = 0
        elif v <= 300:
            symbols[i] = 1
        else:
            symbols[i] = 2
    return symbols

obs_train = make_symbols(train["Light"].values)
obs_test1 = make_symbols(test1["Light"].values)
obs_test2 = make_symbols(test2["Light"].values)

print("train:", np.bincount(obs_train))
print("test1:", np.bincount(obs_test1))
print("test2:", np.bincount(obs_test2))

np.save("obs_train.npy", obs_train)
np.save("obs_test1.npy", obs_test1)
np.save("obs_test2.npy", obs_test2)
np.save("labels_train.npy", labels_train)
np.save("labels_test1.npy", labels_test1)
np.save("labels_test2.npy", labels_test2)