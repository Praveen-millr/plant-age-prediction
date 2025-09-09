from flask import Flask, request, render_template
import os, json
import numpy as np
from PIL import Image
from tensorflow.keras.models import load_model

app = Flask(__name__)
UPLOAD_FOLDER = "uploads"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

# Load model and mapping
MODEL_PATH = "final_model.h5"
model = load_model(MODEL_PATH)

with open("class_indices.json", "r") as f:
    class_indices = json.load(f)
index_to_label = {v: k for k, v in class_indices.items()}

IMG_SIZE = (128, 128)

def preprocess_image(img_path):
    img = Image.open(img_path).convert("RGB")
    img = img.resize(IMG_SIZE)
    arr = np.array(img).astype("float32") / 255.0
    arr = np.expand_dims(arr, axis=0)
    return arr

@app.route("/", methods=["GET", "POST"])
def index():
    prediction = None
    if request.method == "POST":
        if "file" not in request.files:
            return "No file selected"
        file = request.files["file"]
        if file.filename == "":
            return "No file name"
        filepath = os.path.join(UPLOAD_FOLDER, file.filename)
        file.save(filepath)

        x = preprocess_image(filepath)
        preds = model.predict(x)
        pred_idx = int(np.argmax(preds, axis=1)[0])
        prediction = index_to_label[pred_idx]

    return render_template("index.html", prediction=prediction)

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)
