from flask import Flask, request, jsonify
import joblib
import os

app = Flask(__name__)

# Load model and encoders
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
    return jsonify({"message": "Welcome to the Employee Salary Prediction API. Use the /predict endpoint."})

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

        # Ensure correct mapping from the request format to our model
        exp = float(data.get('Years of Experience', 0))
        edu = data.get('Education Level', 'Bachelor')
        role = data.get('Job Role', 'Developer')
        hours = float(data.get('Working Hours per Week', 40))

        # Encode categorical features safely
        def safe_encode(encoder, val, default=0):
            if val in encoder.classes_:
                return encoder.transform([val])[0]
            return default

        edu_encoded = safe_encode(encoders['Education_Level'], edu)
        role_encoded = safe_encode(encoders['Job_Role'], role)

        features = [[exp, edu_encoded, role_encoded, hours]]

        # Predict
        prediction_encoded = model.predict(features)[0]
        prediction = encoders['Salary_Category'].inverse_transform([prediction_encoded])[0]

        return jsonify({
            "prediction": prediction,
            "status": "success"
        })

    except Exception as e:
        return jsonify({"error": str(e), "status": "failed"}), 400

if __name__ == '__main__':
    port = int(os.environ.get('PORT', 5000))
    app.run(host='0.0.0.0', port=port, debug=True)
