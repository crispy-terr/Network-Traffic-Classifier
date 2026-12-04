from preprocessing import preprocessor
from training import train

def main():
    running = True

    print("Welcome to Naive Bayes Network Traffic Classifier")
    print("\t1. Training")
    print("\t2. Testing")
    print("\t3. Exit")

    try:
        while running:
            operation = input("Traffic Classifier> ")
            if operation == "1" or operation.lower() == "training":
                preprocessor()
                train()
            elif operation == "2" or operation.lower() == "testing":
                print("\ttesting")
            elif operation == "3" or operation.lower() == "exit":
                print("\tClosing application...")
                running = False
            else:
                print("\tInvalid input. Please try again...")
    except(KeyboardInterrupt):
        print("\n\tClosing application...")
        running = False

if __name__ == "__main__":
    main()