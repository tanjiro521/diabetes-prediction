
import pickle
import numpy as np
import sklearn

print(f"Scikit-learn version: {sklearn.__version__}")

try:
    with open('diabetes_model.pkl', 'rb') as f:
        model = pickle.load(f)
        print("Model loaded successfully")
        print(f"Type: {type(model)}")
        if hasattr(model, 'n_features_in_'):
            print(f"Number of features expected by model: {model.n_features_in_}")
        if hasattr(model, 'feature_names_in_'):
            print(f"Feature names in model: {model.feature_names_in_}")
except Exception as e:
    print(f"Error loading model: {e}")

try:
    with open('scaler.pkl', 'rb') as f:
        scaler = pickle.load(f)
        print("Scaler loaded successfully")
        print(f"Type: {type(scaler)}")
        if hasattr(scaler, 'n_features_in_'):
            print(f"Number of features expected by scaler: {scaler.n_features_in_}")
        if hasattr(scaler, 'feature_names_in_'):
            print(f"Feature names in scaler: {scaler.feature_names_in_}")
        elif hasattr(scaler, 'mean_'):
            print(f"Scaler mean shape: {scaler.mean_.shape}")
except Exception as e:
    print(f"Error loading scaler: {e}")
