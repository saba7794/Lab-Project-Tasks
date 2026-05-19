from flask import Flask, request, jsonify
import joblib
import os

app = Flask(__name__)

MODEL_PATH = os.path.join(os.path.dirname(__file__), 'models', 'model.pkl')
ENCODERS_PATH = os.path.join(os.path.dirname(__file__), 'models', 'encoders.pkl')

if os.path.exists(MODEL_PATH) and os.path.exists(ENCODERS_PATH):
    model = joblib.load(MODEL_PATH)
    encoders = joblib.load(ENCODERS_PATH)
else:
    model = None
    encoders = None

@app.route('/')
def home():
    return jsonify({"message": "Welcome to the Smart Health Risk Prediction API. Use the /predict endpoint."})

@app.route('/predict', methods=['POST'])
def predict():
    if model is None or encoders is None:
        return jsonify({"error": "Model is not trained yet."}), 500

    try:
        data = request.get_json(force=True, silent=True)
        if not data:
            data = request.form.to_dict()
        if not data:
            data = request.args.to_dict()
            
        if not data:
            return jsonify({
                "error": "No input data provided. Please send data via JSON body, Form data, or URL Query parameters.",
                "status": "failed"
            }), 400

        age = float(data.get('Age', 0))
        bmi = float(data.get('BMI', 0.0))
        blood_pressure = float(data.get('Blood Pressure', 0))
        glucose_level = float(data.get('Glucose Level', 0.0))
        smoking_status = data.get('Smoking Status', 'Never')

        def safe_encode(encoder, val, default=0):
            if val in encoder.classes_:
                return encoder.transform([val])[0]
            return default

        smoking_encoded = safe_encode(encoders['Smoking_Status'], smoking_status)

        features = [[age, bmi, blood_pressure, glucose_level, smoking_encoded]]

        prediction_encoded = model.predict(features)[0]
        prediction = encoders['Health_Risk_Level'].inverse_transform([prediction_encoded])[0]

        return jsonify({
            "prediction": prediction,
            "status": "success"
        })

    except Exception as e:
        return jsonify({"error": str(e), "status": "failed"}), 400

if __name__ == '__main__':
    port = int(os.environ.get('PORT', 5000))
    app.run(host='0.0.0.0', port=port, debug=True)
