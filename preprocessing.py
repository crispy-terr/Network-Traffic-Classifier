import pandas as pd
import numpy as np
from pathlib import Path
from nids_datasets import Dataset
from sklearn.model_selection import train_test_split 

FEATURES = ["Flow Duration", "Total Fwd Packets", "Total Backward Packets", 
            "Flow Bytes/s", "Packet Length Mean", "Packet Length Std", 
            "SYN Flag Count", "Flow Packets/s", "source_port"]

SKEWED = ["Flow Duration", "Total Fwd Packets", "Total Backward Packets",
          "Flow Bytes/s", "Packet Length Mean", "Packet Length Std",
          "Flow Packets/s"]

ALIASES = {"flow_duration":"Flow Duration", "tot_fwd_pkts":"Total Fwd Packets", "tot_bwd_pkts":"Total Backward Packets",
           "flow_byts_s":"Flow Bytes/s", "pkt_len_mean":"Packet Length Mean", "pkt_len_std":"Packet Length Std",
           "syn_flag_cnt":"SYN Flag Count", "flow_pkts_s":"Flow Packets/s", "src_port":"source_port"}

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

# Input: Pandas dataframe, list of relevant columns
# Output: Pandas dataframe
# Purpose: Clear dataframe of irrelevant data
def get_relevant_data(df):
    df = df[FEATURES + ["attack_label"]]
    return df

# Input: dataframe
# Output: dataframes and columns of data
# Purpose: split data for training and testing
def split_data(df):
    x = df.drop(columns=["attack_label"])
    y = df["attack_label"]
    return train_test_split(x, y, test_size=0.2, random_state=42, stratify=y)

# Input: split data dataframes
# Output: N/A
# Purpose: Save training/testing split to not perfrom preprocessing every time
def save_split(x_train, x_test, y_train, y_test):
    Path("data/training").mkdir(parents=True, exist_ok=True)
    Path("data/testing").mkdir(parents=True, exist_ok=True)
    x_train.to_parquet(path="data/training/x_train.parquet")
    y_train.to_frame().to_parquet(path="data/training/y_train.parquet")
    x_test.to_parquet(path="data/testing/x_test.parquet")
    y_test.to_frame().to_parquet(path="data/testing/y_test.parquet")

# Input: N/A
# Output: Four-tuple of training and testing data
# Purpose: Load training/testing data split from files saved in preprocessing
def load_split():
    x_train = pd.read_parquet(path="data/training/x_train.parquet")
    y_train = pd.read_parquet(path="data/training/y_train.parquet").squeeze("columns")
    x_test = pd.read_parquet(path="data/testing/x_test.parquet")
    y_test = pd.read_parquet(path="data/testing/y_test.parquet").squeeze("columns")
    return x_train, x_test, y_train, y_test

# Input: Pandas dataframe, list of relevant data, list of skewed data
# Output: Pandas dataframe
# Purpose: Missing / duplicate data handling
def sanitize_data(df):
    df = df.copy()
    df.columns = df.columns.str.strip()
    df = df.replace([np.inf, -np.inf], np.nan)
    df = df.drop_duplicates()
    df = df.dropna(subset=FEATURES)
    df[SKEWED] = np.log1p(df[SKEWED].clip(lower=0))
    return df

# Input: N/A
# Output: Tuple of 4 datasets used in training and testing
# Purpose: Process data before training and testing
def preprocessor():
    download_data("CIC-IDS2017", ["Network-Flows"])
    df = pd.read_parquet("CIC-IDS2017/Network-Flows/CICIDS_Flow.parquet")
    df = sanitize_data(df)
    df = get_relevant_data(df)
    x_train, x_test, y_train, y_test = split_data(df)
    save_split(x_train, x_test, y_train, y_test)
    return x_train, x_test, y_train, y_test
    
if __name__ == "__main__":
    preprocessor()