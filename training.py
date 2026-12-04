import pandas as pd
from preprocessing import load_split

def train():
    x_train, x_test, y_train, y_test = load_split()
    frequencies = y_train.value_counts(normalize=True)
    print(frequencies["BENIGN"])

if __name__ == "__main__":
    train()