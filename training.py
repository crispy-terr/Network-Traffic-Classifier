import numpy as np
from model_utils import export_model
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
 
# Input: x_train dataframe, y_train columns
# Output: N/A
# Purpose: Driver for training, save model to json
def train(x_train, y_train):
    print("\tSplit loaded...")

    priors = calculate_priors(y_train)
    print("\tPriors calculated...")

    info = calculate_means_stddevs(x_train, y_train)
    print("\tMeans and Standard Deviations Calculated...")

    export_model(info, priors)
    print("\tModel saved...")
    print("\tTraining complete...\n")

if __name__ == "__main__":
    train()