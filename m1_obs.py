"""P2-M1 (R1): Load occupancy CSVs and discretize Light into 3 symbols."""

from pathlib import Path
import numpy as np
import pandas as pd


def make_symbols(values) -> np.ndarray:
    """Map Light (Lux) to 0 = Dark (0), 1 = Dim (0 < v <= 300), 2 = Bright (> 300)."""
    vals = np.asarray(values, dtype=float)
    return np.select([vals == 0, vals <= 300], [0, 1], default=2).astype(int)


def load_split(csv_path: str | Path):
    """Load an occupancy CSV sorted by date and return (df, obs, labels)."""
    df = pd.DataFrame(pd.read_csv(csv_path)).sort_values("date").reset_index(drop=True)
    obs = make_symbols(df["Light"].to_numpy())
    labels = df["Occupancy"].to_numpy(dtype=int)
    return df, obs, labels


if __name__ == "__main__":
    train, obs_train, labels_train = load_split("datatraining.csv")
    test1, obs_test1, labels_test1 = load_split("datatest.csv")
    test2, obs_test2, labels_test2 = load_split("datatest2.csv")

    print("sizes:", len(train), len(test1), len(test2))
    print("missing values in train:", int(train.isnull().sum().sum()))
    print("train:", np.bincount(obs_train, minlength=3))
    print("test1:", np.bincount(obs_test1, minlength=3))
    print("test2:", np.bincount(obs_test2, minlength=3))

    np.save("obs_train.npy", obs_train)
    np.save("obs_test1.npy", obs_test1)
    np.save("obs_test2.npy", obs_test2)
    np.save("labels_train.npy", labels_train)
    np.save("labels_test1.npy", labels_test1)
    np.save("labels_test2.npy", labels_test2)
