import numpy as np
from model_utils import export_categorical_model
import pandas as pd
import math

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

# Input: x_train, number of bins
# Output: dictionary
# Purpose: Get a dictionary of all the bin ranges
def calc_bin_edges(x_train, bin_num=20):
    edges = {}
    for col in x_train.columns:
        sorted_vals = sorted(x_train[col])
        total = len(sorted_vals)

        cut_points = []
        for i in range(1, bin_num):
            pos = int(total*i / bin_num)        # Divide by number of bins to get approx equal num of bins
            value = float(sorted_vals[pos])
            if value not in cut_points:         # Avoid duplicates, we only need to categorize one of each value
                cut_points.append(value)

        edges[col] = cut_points
    return edges

# Input: number, list of cut points
# Output: Bin number the value belongs to 
# Purpose: Sort values into the correct bin
def find_bucket(value, cuts):
    bin_num = 0
    for cut in cuts:
        if value <= cut:
            return bin_num
        bin_num += 1
    return bin_num

# Input: x_train, y_train, edges list, smoothing amount
# Output: Dictionary mapping column name to cut points
# Purpose: Find cut points so bin hols approx. equal number of data rows
def calc_bucket_probabilities(x_train, y_train, edges, smoothing=1):
    info = {}
    grouped = x_train.groupby(y_train)

    for class_value, instances in grouped:
        info[class_value] = {}
        total = len(instances)
        for col in x_train.columns:
            cut = edges[col]
            buckets = len(cut) + 1          # Number of buckets

            counts = []
            for i in range(buckets):        # Populate counts with 0
                counts.append(0)

            for value in instances[col]:    # Find each value's bucket and increase bin number count
                bin_number = find_bucket(value, cut)
                counts[bin_number] += 1

            log_chances = []
            for count in counts:
                log_chances.append(math.log((count + smoothing) / (total + smoothing * buckets)))
            info[class_value][col] = log_chances

            
    return info
 
# Input: x_train dataframe, y_train columns
# Output: N/A
# Purpose: Driver for training, save model to json
def train(x_train, y_train):
    #x_train, y_train = balance_training_data(x_train, y_train)
    print("\tSplit loaded...")

    priors = calculate_priors(y_train)
    print("\tPriors calculated...")

    edges = calc_bin_edges(x_train, 30)
    print("\tEdges calculated...")

    info = calc_bucket_probabilities(x_train, y_train, edges)
    print("\tBucket probabilities calculated...")

    export_categorical_model(info, priors, edges)
    print("\tModel saved...")
    print("\tTraining complete...\n")