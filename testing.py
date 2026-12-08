from model_utils import import_model
from training import find_bucket
from sklearn.metrics import accuracy_score
import math

# Input: Value, Mean, Standard Deviation
# Output: Probability of value occurring
# Purpose: Calculate gaussian probablity of a value occurring
def gaussian_probability(x, mean, stddev):
    exponent = -((x - mean)**2)/(2*(stddev**2))
    body = 1/math.sqrt(2 * math.pi * (stddev**2))
    return body * math.exp(exponent)

# Input: Value, Mean, Standard Deviation
# Output: Probability of value occurring
# Purpose: Calculate gaussian log probablity of a value occurring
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

# Input: Priors, class info, edges, row from x_test
# Output: Best class for row
# Purpose: get a prediction using categorical bayes model
def get_categorical_prediction(priors, info, edges, row):
    bins = {}
    for col in edges:
        bins[col] = find_bucket(row[col], edges[col])

    best_class = None
    best_score = None
    for class_value, columns in info.items():
        score = math.log(priors[class_value])
        for col, log_chances in columns.items():
            bin_number = bins[col]
            score += log_chances[bin_number]
        if best_score is None or score > best_score:
            best_score = score
            best_class = class_value
    return best_class

# Input: Priors, class info, edges, x_test
# Output: list
# Purpose: list of predictions using categorical bayes model
def get_categorical_predictions(priors, info, edges, x_train):
    probabilities = []
    for index, row in x_train.iterrows():
            probabilities.append(get_categorical_prediction(priors, info, edges, row))
    return probabilities

# Input: x_test dataframe, y_test columns
# Output: N/A
# Purpose: Driver for testing
def test(x_test, y_test):
        model = import_model("model.json")
        if model is None:
            return
        priors = model["priors"]
        info = model["info"]
        edges = model["edges"]

        predictions = get_categorical_predictions(priors, info, edges, x_test)
        print("\tPredictions calculated... ")
        print(f"\tAccuracy: {accuracy_score(y_test, predictions)}")
        print("\tTesting complete...\n")