import os
import joblib
import pandas as pd
from flask import Flask, render_template, request, jsonify

app = Flask(__name__)

# Load model, scaler, and label encoder
model = joblib.load('iris_model.pkl')
scaler = joblib.load('scaller.pkl')
label_encoder = joblib.load('label_encoder.pkl')

def feature_creation(df):
    df["sepalRatio"] = df["SepalLengthCm"] / df["SepalWidthCm"]
    df["PetalRatio"] = df["PetalLengthCm"] / df["PetalWidthCm"]
    df["sepalArea"] = df["SepalLengthCm"] * df["SepalWidthCm"]
    df["PetalArea"] = df["PetalLengthCm"] * df["PetalWidthCm"]
    df["LegthDifference"] = df["SepalLengthCm"] - df["PetalLengthCm"]
    df["WidthDifference"] = df["SepalWidthCm"] - df["PetalWidthCm"]
    df["Volume"] = (df["sepalArea"] * df["PetalArea"])
    return df

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    try:
        data = request.get_json()
        if not data:
            return jsonify({'error': 'No input data provided'}), 400

        sepal_length = float(data.get('sepal_length', 5.1))
        sepal_width = float(data.get('sepal_width', 3.5))
        petal_length = float(data.get('petal_length', 1.4))
        petal_width = float(data.get('petal_width', 0.2))

        # Create DataFrame for model input
        df = pd.DataFrame({
            "SepalLengthCm": [sepal_length],
            "SepalWidthCm": [sepal_width],
            "PetalLengthCm": [petal_length],
            "PetalWidthCm": [petal_width]
        })
        
        # Engineer features
        df_features = feature_creation(df.copy())

        # Scale features
        scaled_features = scaler.transform(df_features)

        # Predict species class
        prediction = model.predict(scaled_features)
        flower_name = label_encoder.inverse_transform(prediction)[0]

        # Calculate prediction confidence (probability)
        prediction_proba = model.predict_proba(scaled_features)[0]
        confidence = float(prediction_proba[prediction[0]] * 100)

        # Map species names to their image files and display names
        species_info = {
            'Iris-setosa': {
                'display_name': 'Iris Setosa',
                'image': '/static/images/iris_setosa.png'
            },
            'Iris-versicolor': {
                'display_name': 'Iris Versicolor',
                'image': '/static/images/iris_versicolor.png'
            },
            'Iris-virginica': {
                'display_name': 'Iris Virginica',
                'image': '/static/images/iris_virginica.png'
            }
        }

        info = species_info.get(flower_name, {
            'display_name': flower_name,
            'image': '/static/images/iris_setosa.png'
        })

        # Compile engineered features for visual feedback
        engineered_vals = {
            'sepal_ratio': round(df_features['sepalRatio'].iloc[0], 2),
            'petal_ratio': round(df_features['PetalRatio'].iloc[0], 2),
            'sepal_area': round(df_features['sepalArea'].iloc[0], 2),
            'petal_area': round(df_features['PetalArea'].iloc[0], 2),
            'length_difference': round(df_features['LegthDifference'].iloc[0], 2),
            'width_difference': round(df_features['WidthDifference'].iloc[0], 2),
            'volume': round(df_features['Volume'].iloc[0], 2)
        }

        return jsonify({
            'success': True,
            'species': info['display_name'],
            'raw_species': flower_name,
            'confidence': round(confidence, 1),
            'image_path': info['image'],
            'features': engineered_vals
        })

    except Exception as e:
        return jsonify({'error': str(e)}), 500

if __name__ == '__main__':
    # Ensure templates and static directories exist
    os.makedirs('templates', exist_ok=True)
    os.makedirs('static/images', exist_ok=True)
    print("Starting Iris Flower Classification App...")
    app.run(debug=True, host='0.0.0.0', port=5005)
