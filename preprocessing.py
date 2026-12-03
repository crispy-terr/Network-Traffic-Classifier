import pandas as pd
from pathlib import Path
from nids_datasets import Dataset
from sklearn.model_selection import train_test_split 

# Input: Dataset as string, Subsets as list of strings
# Output: N/A
# Purpose: Check if file is downloaded, then download if it isn't
def download_data(dataset, subset):
    data_path = Path("CIC-IDS2017/Network-Flows/CICIDS_flow.parquet")
    if not data_path.is_file():
        data = Dataset(dataset=dataset, subset=subset)
        data.download()

# Input: Pandas Dataframe
# Ouput: N/A
# Purpose: Print some basic info about dataframe
def dataframe_info(df):
    print(f"Index: {df.index}")
    print(f"Columns: {df.columns}")
    print(f"Shape: {df.shape}")

# Input: Pandas dataframe
# Output: Pandas dataframe
# Purpose: Missing / duplicate data handling
def sanitize_data(df):
    df = df.drop_duplicates()
    df = df.dropna()
    return df

# Input: Pandas dataframe, list of relevant columns
# Output: Pandas dataframe
# Purpose: Clear dataframe of irrelevant data
def get_relevant_data(df, relevant_data):
    df = df[relevant_data]
    return df

def split_data(df):
    x = df.drop(columns=["attack_label"])
    y = df["attack_label"]
    return train_test_split(x, y, test_size=0.2, random_state=42, stratify=y)

# Input: N/A
# Output: Tuple of 4 datasets used in training and testing
# Purpose: Process data before training and testing
def preprocessor():
    relevant_data = ["Flow Duration", 
                     "Total Fwd Packets", 
                     "Total Backward Packets", 
                     "attack_label", 
                     "Flow Bytes/s",
                     "Packet Length Mean",
                     "Packet Length Std",
                     "SYN Flag Count", 
                     "Flow Packets/s"]

    download_data("CIC-IDS2017", ["Network-Flows"])
    df = pd.read_parquet("CIC-IDS2017/Network-Flows/CICIDS_Flow.parquet")
    df = sanitize_data(df)
    df = get_relevant_data(df, relevant_data)
    return split_data(df)
    
if __name__ == "__main__":
    x_train, x_test, y_train, y_test = preprocessor()
    print("Training features:", x_train.shape)
    print("Testing features:", x_test.shape)