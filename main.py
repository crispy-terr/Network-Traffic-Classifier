import pandas as pd
import numpy as np
from nids_datasets import Dataset 


import pandas as pd
import numpy as np


def main():
    dataset = "CIC-IDS2017"
    subset = ["Network-Flows"]

    # Download relevant files
    data = Dataset(dataset=dataset, subset=subset)
    data.download()

    df = pd.read_parquet()

if __name__ == "__main__":
    main()