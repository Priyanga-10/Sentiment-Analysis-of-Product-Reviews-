from flask import Flask, request, render_template
from joblib import load

app = Flask(__name__)
model = load("sentiment_model.joblib")

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    review = request.form["review"]
    prediction = model.predict([review])[0]
    return render_template("index.html", review=review, prediction=prediction)

if __name__ == "__main__":
    app.run()
