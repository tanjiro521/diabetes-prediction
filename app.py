
from flask import Flask, render_template, request
import pickle
import numpy as np

app = Flask(__name__)

# Load the model and scaler
try:
    with open('diabetes_model.pkl', 'rb') as f:
        model = pickle.load(f)
    with open('scaler.pkl', 'rb') as f:
        scaler = pickle.load(f)
except Exception as e:
    print(f"Error loading model or scaler: {e}")
    model = None
    scaler = None


@app.route('/', methods=['GET', 'POST'])
def home():
    prediction_text = ""
    error_text = ""
    probability = None
    
    if request.method == 'POST':
        if not model or not scaler:
            return render_template('index.html', error="Model not loaded correctly.")
            
        try:
            # Get values from form
            pregnancies = float(request.form['pregnancies'])
            glucose = float(request.form['glucose'])
            blood_pressure = float(request.form['blood_pressure'])
            skin_thickness = float(request.form['skin_thickness'])
            insulin = float(request.form['insulin'])
            bmi = float(request.form['bmi'])
            diabetes_pedigree = float(request.form['diabetes_pedigree'])
            age = float(request.form['age'])
            
            # Create feature array
            input_features = np.array([[pregnancies, glucose, blood_pressure, skin_thickness, insulin, bmi, diabetes_pedigree, age]])
            
            # Scale the features
            scaled_features = scaler.transform(input_features)
            

            # Make prediction
            prediction = model.predict(scaled_features)
            
            # Get probability if available
            probability = None
            if hasattr(model, "predict_proba"):
                prob_array = model.predict_proba(scaled_features)
                # Assuming class 1 is the positive class (Diabetes)
                if prob_array.shape[1] > 1:
                    probability = round(prob_array[0][1] * 100, 2)
                else:
                    probability = round(prob_array[0][0] * 100, 2)
            
            # Interpret result (Assuming 1 is Diabetic, 0 is Non-Diabetic)

            if prediction[0] == 1:
                prediction_text = "Result: The model predicts that the patient HAS Diabetes."
                if probability is not None:
                     prediction_text += f" (Confidence: {probability}%)"
            else:
                prediction_text = "Result: The model predicts that the patient does NOT have Diabetes."
                if probability is not None:
                     prediction_text += f" (Confidence: {100 - probability}%)"
                
        except Exception as e:
            error_text = f"Error during prediction: {e}"

    return render_template('index.html', prediction=prediction_text, probability=probability, error=error_text)

if __name__ == '__main__':
    app.run(debug=True)
