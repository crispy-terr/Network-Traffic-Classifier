import json

# Input: Dictionary of priors
# Output: N/A
# Purpose: Save model training
def export_model(info, priors):
    model = {}
    model["info"] = info
    model["priors"] = priors
    with open("model.json", "w", encoding="utf-8") as f:
        json.dump(model, f, indent=4)

# Input: Directory of model as string
# Output: Python dict of model
# Purpose: Load previously saved model
def import_model(directory):
    try:
        with open(directory, "r") as file:
            model = json.load(file)
        return model
    except FileNotFoundError:
        print("\tModel not found. Please train before testing...\n")
        return