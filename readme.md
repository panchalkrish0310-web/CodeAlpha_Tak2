# 🌸 Iris Flower Classification

A machine learning web application that classifies iris flowers into three species — *Setosa*, *Versicolor*, and *Virginica* — using a Logistic Regression model served via a Flask REST API.

---

## 📌 Overview

This project trains a classification model on the classic [Iris dataset](https://www.kaggle.com/datasets/uciml/iris) and exposes it through a web interface. Users can input flower measurements and receive an instant species prediction along with confidence scores and engineered feature breakdowns.

---

## 🚀 Features

- Predicts iris species from four input measurements
- Displays prediction confidence (probability)
- Engineers seven derived features from raw inputs for improved accuracy
- Clean, interactive web UI built with HTML/CSS/JS
- REST API endpoint (`/predict`) for programmatic access

---

## 🧠 Model Details

| Property         | Value                      |
|------------------|----------------------------|
| Algorithm        | Logistic Regression        |
| Library          | scikit-learn               |
| Preprocessing    | StandardScaler             |
| Label Encoding   | LabelEncoder               |
| Train/Test Split | 80% / 20%                  |
| Random State     | 42                         |

### Engineered Features

In addition to the four raw measurements, the following features are derived to improve model performance:

| Feature           | Formula                              |
|-------------------|--------------------------------------|
| Sepal Ratio       | SepalLength / SepalWidth             |
| Petal Ratio       | PetalLength / PetalWidth             |
| Sepal Area        | SepalLength × SepalWidth             |
| Petal Area        | PetalLength × PetalWidth             |
| Length Difference | SepalLength − PetalLength            |
| Width Difference  | SepalWidth − PetalWidth              |
| Volume            | SepalArea × PetalArea                |

---

## 📁 Project Structure

```
iris-classification/
│
├── Dataset/
│   └── Iris.csv                # Training dataset
│
├── static/
│   └── images/
│       ├── iris_setosa.png
│       ├── iris_versicolor.png
│       └── iris_virginica.png
│
├── templates/
│   └── index.html              # Web UI
│
├── model.py                    # Model training script
├── app.py                      # Flask web application
├── iris_model.pkl              # Trained model (generated)
├── scaller.pkl                 # Fitted scaler (generated)
├── label_encoder.pkl           # Fitted label encoder (generated)
└── README.md
```

---

## ⚙️ Setup & Installation

### Prerequisites

- Python 3.8+
- pip

### 1. Clone the repository

```bash
git clone https://github.com/your-username/iris-classification.git
cd iris-classification
```

### 2. Install dependencies

```bash
pip install flask pandas scikit-learn joblib
```

### 3. Train the model

Run this once to generate the `.pkl` files:

```bash
python model.py
```

### 4. Start the application

```bash
python app.py
```

The app will be available at `http://localhost:5000`.

---

## 🔌 API Reference

### `POST /predict`

Accepts a JSON body with flower measurements and returns the predicted species.

**Request:**

```json
{
  "sepal_length": 5.1,
  "sepal_width": 3.5,
  "petal_length": 1.4,
  "petal_width": 0.2
}
```

**Response:**

```json
{
  "success": true,
  "species": "Iris Setosa",
  "raw_species": "Iris-setosa",
  "confidence": 98.7,
  "image_path": "/static/images/iris_setosa.png",
  "features": {
    "sepal_ratio": 1.46,
    "petal_ratio": 7.0,
    "sepal_area": 17.85,
    "petal_area": 0.28,
    "length_difference": 3.7,
    "width_difference": 3.3,
    "volume": 4.998
  }
}
```

---

## 🌿 Target Classes

| Species          | Description                                      |
|------------------|--------------------------------------------------|
| *Iris Setosa*    | Small petals, easily distinguishable             |
| *Iris Versicolor*| Medium-sized, moderate petal-to-sepal ratio      |
| *Iris Virginica* | Largest petals, often confused with Versicolor   |

---

## 📊 Dataset

The model is trained on the [UCI Iris Dataset](https://archive.ics.uci.edu/ml/datasets/iris), which contains 150 samples across three species with four features each:

- Sepal Length (cm)
- Sepal Width (cm)
- Petal Length (cm)
- Petal Width (cm)

---

## 🛠️ Tech Stack

- **Backend:** Python, Flask
- **ML:** scikit-learn, pandas, joblib
- **Frontend:** HTML, CSS, JavaScript

---

## 📄 License

This project is licensed under the [MIT License](LICENSE).

---

## 🙋‍♂️ Author

**Your Name**
[GitHub](https://github.com/your-username) · [LinkedIn](https://linkedin.com/in/your-profile)