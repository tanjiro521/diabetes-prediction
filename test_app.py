
import requests
import json

url = 'http://127.0.0.1:5000/'
data = {
    'pregnancies': 6,
    'glucose': 148,
    'blood_pressure': 72,
    'skin_thickness': 35,
    'insulin': 0,
    'bmi': 33.6,
    'diabetes_pedigree': 0.627,
    'age': 50
}

try:
    response = requests.post(url, data=data)
    print(f"Status Code: {response.status_code}")
    if "Result:" in response.text:
        print("Prediction successful found in response.")
        if "Confidence:" in response.text:
            print("Confidence score found.")
    else:
        print("Prediction text NOT found in response.")
        # print(response.text[:500]) # debug
except Exception as e:
    print(f"Error: {e}")
