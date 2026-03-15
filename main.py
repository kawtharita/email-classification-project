from flask import Flask, render_template, request
import os
import pandas as pd
from test import predict_csv

app = Flask(__name__)
UPLOAD_FOLDER = "uploads"
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER

@app.route("/", methods=["GET", "POST"])
def index():
    results = None
    if request.method == "POST":
        file = request.files["file"]
        if file:
            filepath = os.path.join(app.config["UPLOAD_FOLDER"], file.filename)
            file.save(filepath)
            results = predict_csv(filepath)

    return render_template("index.html", results=results)

if __name__ == "__main__":
    app.run(debug=True)
