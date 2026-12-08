import pandas as pd
from preprocessing import sanitize_data, FEATURES
from model_utils import import_model
from testing import get_categorical_predictions

# Input: Path to csv file
# Output: N/A
# Purpose: Classify network traffic from a CSV file, save to a CSV file
def classify_file(directory):
    model = import_model("model.json")
    if model is None:
        return

    try:
        df = pd.read_csv(directory)
    except FileNotFoundError:
        print("\tFile not found. Please try again...")
        return
    
    df = sanitize_data(df)
    df["predicted_label"] = get_categorical_predictions(model["priors"], model["info"], model["edges"], df[FEATURES])
    print("********************************************")
    print(f"{df["predicted_label"].value_counts()}")
    print("********************************************\n")
    df.to_csv("results.csv", index=False)