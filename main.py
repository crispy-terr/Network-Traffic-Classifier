#!/usr/bin/env python3

from pathlib import Path
from preprocessing import load_split, preprocessor
from training import train
from testing import test
from file_classification import classify_file

# Input: N/A
# Output: Boolean
# Purpose: Check if data has been processed before running.
def find_data():
    data_path_1 = Path("data/training/x_train.parquet").is_file()
    data_path_2 = Path("data/training/y_train.parquet").is_file()
    data_path_3 = Path("data/testing/x_test.parquet").is_file()
    data_path_4 = Path("data/testing/y_test.parquet").is_file()

    if data_path_1 and data_path_2 and data_path_3 and data_path_4:
        return True
    return False

# Input: N/A
# Output: N/A
# Purpose: Main driver for program
def main():
    running = True
    print("Welcome to Naive Bayes Network Traffic Classifier")

    if not find_data():
        print("* Data not processed...")
        preprocessor()
        print("* Data processed...")
    x_train, x_test, y_train, y_test = load_split()

    try:
        while running:
            print("\t1. Training")
            print("\t2. Testing")
            print("\t3. Classify File")
            print("\t4. Exit\n")
            operation = input("Traffic Classifier> ")

            if operation == "1" or operation.lower() == "training":
                train(x_train, y_train)
            elif operation == "2" or operation.lower() == "testing":
                test(x_test, y_test)
            elif operation == "3" or operation.lower() == "classify":
                print("\tEnter path to CSV file:")
                directory = input("Traffic Classifier> ")
                classify_file(directory)
            elif operation == "4" or operation.lower() == "exit":
                print("\tClosing application...")
                running = False
            else:
                print("\tInvalid input. Please try again...")

    except(KeyboardInterrupt):
        print("\n\tClosing application...")
        running = False

if __name__ == "__main__":
    main()