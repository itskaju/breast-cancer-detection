from flask import Flask, render_template, request
import numpy as np
import pickle

# Load model and scaler
model = pickle.load(open('model.pkl', 'rb'))
scaler = pickle.load(open('scaler.pkl', 'rb'))

# Flask app
app = Flask(__name__)


@app.route('/')
def home():
    return render_template('index.html')


@app.route('/predict', methods=['POST'])
def predict():
    features = request.form['feature']  # user input from textbox
    features = features.split(',')      # convert "1,2,3" → list
    np_features = np.asarray(features, dtype=np.float32)

    # Scale input
    np_features = scaler.transform([np_features])
    features_list = features.split(',')  # split input
    try:
        np_features = np.array([float(x.strip()) for x in features_list], dtype=np.float32)
    except ValueError:
        return render_template('index.html', message="Invalid input! Enter numbers separated by commas.")

    # Predict
    pred = model.predict(np_features)

    message = "Cancerous" if pred[0] == 1 else "Not Cancerous"

    return render_template('index.html', message=message)


if __name__ == "__main__":
    app.run(debug=True)
