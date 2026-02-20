import os
import requests

# ----------------------------
# SETTINGS
# ----------------------------
API_URL = "http://127.0.0.1:8000/analyze"
DATASET_PATH = "external_test"

# ----------------------------
# LABEL TRANSLATION
# (UI labels -> training labels)
# ----------------------------
label_map = {
    "Clean": "Clean",

    "Dust": "Dusty",
    "Dusty": "Dusty",

    "Bird": "Bird_drop_generateds",
    "Bird Drop": "Bird_drop_generateds",
    "Bird Droppings": "Bird_drop_generateds",

    "Electrical": "Electrical_damage_generated",
    "Electrical Damage": "Electrical_damage_generated",

    "Physical": "Physcial_damage_generated",
    "Physical Damage": "Physcial_damage_generated",

    "Snow": "Snow_covered_generated",
    "Snow Covered": "Snow_covered_generated"
}

correct = 0
total = 0

print("\nStarting External Dataset Evaluation...\n")

# ----------------------------
# LOOP THROUGH DATASET
# ----------------------------
for class_name in os.listdir(DATASET_PATH):

    class_folder = os.path.join(DATASET_PATH, class_name)

    if not os.path.isdir(class_folder):
        continue

    for image_name in os.listdir(class_folder):

        img_path = os.path.join(class_folder, image_name)

        try:
            # send image to API
            with open(img_path, "rb") as img_file:
                response = requests.post(API_URL, files={"file": img_file})

            # skip failed responses
            if response.status_code != 200:
                print("Server error with:", image_name)
                continue

            result = response.json()

            # ----------------------------
            # EXTRACT LABEL FROM RESPONSE
            # ----------------------------
            prediction = result["prediction"]["class_name"]

            # translate UI label -> dataset label
            mapped_prediction = label_map.get(prediction, prediction)

            # compare with ground truth
            if mapped_prediction == class_name:
                correct += 1

            total += 1

            print(f"{image_name} -> Predicted: {mapped_prediction} | Actual: {class_name}")

        except Exception as e:
            print("Error with", image_name, e)

# ----------------------------
# FINAL ACCURACY
# ----------------------------
accuracy = (correct / total) * 100 if total > 0 else 0

print("\n===================================")
print(f"External Dataset Accuracy: {accuracy:.2f}%")
print(f"Correct Predictions: {correct} / {total}")
print("===================================")
