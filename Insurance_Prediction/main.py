from flask import Flask, render_template, request
import numpy as np
import joblib

app = Flask(__name__)

# Load trained model
model = joblib.load('linear_model.lb')

@app.route('/')
def home():
    return render_template('index.html')


@app.route('/about')
def about():
    return render_template('about.html')


@app.route('/history')
def history():
    return render_template('history.html')


@app.route('/predict')
def project():
    return render_template('project.html')


@app.route('/predict', methods=['POST', 'GET'])
def predict():

    if request.method == 'POST':

        age = int(request.form['age'])
        salary = int(request.form['salary'])
        experience = int(request.form['experience'])

        print("Input Data:", age, salary, experience)

        labels = [[age, salary, experience]]

        pred = model.predict(labels)

        print("Prediction:", pred)

        if pred[0] == 1:
            prediction = "Customer will Buy Insurance"
        else:
            prediction = "Customer will NOT Buy Insurance"

        return render_template('project.html', prediction=prediction)

    return render_template('project.html')


if __name__ == '__main__':
    app.run(debug=True)