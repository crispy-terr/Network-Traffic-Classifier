import numpy as np
import math
from sklearn.metrics import accuracy_score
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

# Input: Value, Mean, Standard Deviation
# Output: Probability of value occurring
# Purpose: Calculate gaussian probablity of a value occurring
def gaussian_probability(x, mean, stddev):
    exponent = -((x - mean)**2)/(2*(stddev**2))
    body = 1/math.sqrt(2 * math.pi * (stddev**2))
    return body * math.exp(exponent)

def gaussian_log_probability(x, mean, stddev):
    exponent = -((x - mean)**2)/(2*(stddev**2))
    body = -0.5 * math.log(2 * math.pi * (stddev**2))
    return body + exponent

# Input: Priors dictionary, Class info dict (mean, stddev), row from x_train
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

# Input: Priors dictionary, Class info dict (mean, stddev), row from x_train
# Output: Dictionary of gaussian probablities
# Purpose: calculate gaussian probabilities of a row of training data,
#          utilizing log probabilities for greater accuracy
def class_log_probabilities(priors, info, x_train_row):
    probabilities = {}
    for class_value, class_info in info.items():                
        probabilities[class_value] = math.log(priors[class_value])        # initialize class with log(prior)
        for key, (mean, stddev) in class_info.items():          
            probabilities[class_value] += gaussian_log_probability(x_train_row[key], mean, stddev)  # Running additive total for log
    return probabilities

# Input: Priors dictionary, Class info dict (mean, stddev), row from x_train
# Output: Class with highest probability
# Purpose: Calculate probability of each class, and return the most likely class
def predict(priors, info, x_train_row):
    probabilities = class_log_probabilities(priors, info, x_train_row)
    return max(probabilities, key=probabilities.get)

# Input: Priors dictionary, Class info dict (mean, stddev), row from x_train
# Output: List of predictions for all x_train
# Purpose: Get all predictions for x_train
def get_predictions(priors, info, x_train):
    probabilities = []
    for index, row in x_train.iterrows():
        probabilities.append(predict(priors, info, row))
    return probabilities

def train():
    x_train, x_test, y_train, y_test = load_split()
    print("Split loaded...")

    priors = calculate_priors(y_train)
    print("Priors calculated...")

    info = calculate_means_stddevs(x_train, y_train)
    print("Means and Standard Deviations Calculated...")

    predictions = get_predictions(priors, info, x_train)
    print("Predictions calculated... ")

    print(f"Accuracy: {accuracy_score(y_train, predictions)}")

if __name__ == "__main__":
    train()