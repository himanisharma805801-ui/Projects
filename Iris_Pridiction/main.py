from flask import Flask, render_template, request
import numpy as np
import joblib

app = Flask(__name__)

model = joblib.load('linear_model.lb')


@app.route('/')
def home():
    return render_template('index.html')


@app.route('/contact')
def contact():
    return render_template('contact.html')


@app.route('/about')
def about():
    return render_template('about.html')


@app.route('/predict')
def project():
    return render_template('project.html')


@app.route('/predict', methods=['POST', 'GET'])
def predict():

    if request.method == 'POST':

        sepal_length = float(request.form['sepal_length'])
        sepal_width = float(request.form['sepal_width'])
        petal_length = float(request.form['petal_length'])
        petal_width = float(request.form['petal_width'])
        species = float(request.form['species'])

        print("inputs:", sepal_length, sepal_width, petal_length, petal_width, species)

        labels = [[sepal_length, sepal_width, petal_length, petal_width, species]]

        pred = model.predict(labels)

        print("output:", pred)

        if pred[0] == 0:
            result = "Setosa"
        elif pred[0] == 1:
            result = "Versicolor"
        else:
            result = "Virginica"

        return render_template('project.html', prediction=result)


if __name__ == '__main__':
    app.run(debug=True)