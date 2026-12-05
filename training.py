import numpy as np
import json
from preprocessing import load_split

# Input: Dataframe containing classes and frequencies
# Output: Dictionary containing normalized probabilities of classes
# Purpose: Generate a dictionary of normalized probabilities
def calculate_priors(class_df):
    frequencies = class_df.value_counts(normalize=True)
    return frequencies.to_dict()

# Input: List of numbers
# Output: Mean and standard deviation of list
# Purpose: Get mean and standard deviation of list
def calculate_mean_stddev(numbers_list):
    numbers_list.to_numpy()
    mean = np.mean(numbers_list)
    stddev = max(np.std(numbers_list), 10e-6)   # Minimum stddev to avoid divide by zero
    return mean, stddev

# Input: Dataframe
# Output: Dictionary
# Purpose: Calculate mean and stddev of all classes
def calculate_means_stddevs(x_train, y_train):
    class_info = {}
    grouped = x_train.groupby(y_train)
    for class_value, instances in grouped:
        class_info[class_value] = {}
        for col in instances.columns:
            mean, stddev = calculate_mean_stddev(instances[col])
            class_info[class_value][col] = (mean, stddev)
    return class_info

# Input: Dictionary of priors
# Output: N/A
# Purpose: Save model training
def export_model(info, priors):
    model = {}
    model["info"] = info
    model["priors"] = priors
    with open("model.json", "w", encoding="utf-8") as f:
        json.dump(model, f, indent=4)

def train(x_train, y_train):
    print("\tSplit loaded...")

    priors = calculate_priors(y_train)
    print("\tPriors calculated...")

    info = calculate_means_stddevs(x_train, y_train)
    print("\tMeans and Standard Deviations Calculated...")

    export_model(info, priors)
    print("\tModel saved...")

if __name__ == "__main__":
    train()