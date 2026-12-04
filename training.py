import pandas as pd
import numpy as np
import math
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
    stddev = np.std(numbers_list)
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

# Input: Value, Mean, Standard Deviation
# Output: Probability of value occurring
# Purpose: Calculate gaussian probablity of a value occurring
def gaussian_probability(x, mean, stddev):
    exponent = -((x - mean)**2)/(2*(stddev**2))
    body = 1/math.sqrt(2 * math.pi * (stddev**2))
    return body * math.exp(exponent)

# Input: Priors dictionary
# Output: Dictionary of gaussian probablities
# Purpose: calculate gaussian probabilities of a row of training data
#          a row can be accessed by calling x_train.iloc[row number]
def class_probabilities(priors, info, x_train_row):
    probabilities = {}
    for class_value, class_info in info.items():                # for each class, (mean, stddev)
        probabilities[class_value] = priors[class_value]        # initialize class with prior
        for key, (mean, stddev) in class_info.items():          # for each key, mean, stddev
            probabilities[class_value] *= gaussian_probability(x_train_row[key], mean, stddev)    # Running multiplicative total
    return probabilities
            
def train():
    x_train, x_test, y_train, y_test = load_split()
    priors = calculate_priors(y_train)
    info = calculate_means_stddevs(x_train, y_train)

if __name__ == "__main__":
    train()