from flask import Flask, render_template, request, send_file
import joblib
import numpy as np

app = Flask(__name__, template_folder='template')
model = joblib.load("model.pkl")


@app.route('/')
def index():
    return render_template("myform.html")


@app.route("/predict", methods=['POST'])
def predict():
    area = float(request.form["area"])
    bedroom = float(request.form["bedroom"])
    age = float(request.form["age"])

    feature = np.array([[area, bedroom, age]])
    prediction = model.predict(feature)
    return render_template("myform.html", Prediction_text=f"Price of House is Rs{prediction[0]}")


if __name__ == "__main__":
    app.run(debug=True)
