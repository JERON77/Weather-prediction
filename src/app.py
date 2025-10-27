from flask import Flask, request, jsonify, send_from_directory
import numpy as np
import tensorflow as tf
import joblib

app = Flask(__name__, static_url_path='', static_folder='../frontend')

model = tf.keras.models.load_model('models/lstm_weather_model.keras')
scaler = joblib.load('models/scaler.save')
WINDOW = 14
FEATURES = ['temp','humidity','windspeed','sealevelpressure']

@app.route('/')
def home():
    return send_from_directory('../frontend', 'index.html')

@app.route('/predict', methods=['POST'])
def predict():
    data = request.get_json()
    last_days = data['last_days']
    
    if len(last_days) != WINDOW:
        return jsonify({"error": f"Provide exactly {WINDOW} days of data"})

    X_input = np.array([[day[feature] for feature in FEATURES] for day in last_days])
    X_scaled = scaler.transform(X_input)
    X_scaled = X_scaled.reshape(1, WINDOW, len(FEATURES))

    pred_scaled = model.predict(X_scaled)
    temp_min = scaler.data_min_[0]
    temp_max = scaler.data_max_[0]
    pred_temp = pred_scaled[0][0] * (temp_max - temp_min) + temp_min

    return jsonify({"predicted_temperature": round(float(pred_temp),2)})

if __name__ == "__main__":
    app.run(host='0.0.0.0', port=5000)
