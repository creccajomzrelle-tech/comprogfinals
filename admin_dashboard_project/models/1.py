import joblib

joblib.dump(scaler, 'scaler.pkl')

scaler = joblib.load('scaler.pkl')