from database import get_db_connection
from flask import Flask, render_template, request, jsonify, redirect, url_for, flash, session

import os
import numpy as np
from PIL import Image, ImageEnhance, ImageFilter
import io
import json
from datetime import datetime
import base64
from werkzeug.utils import secure_filename
import secrets
from pathlib import Path

# Try to import TensorFlow/Keras
try:
    from tensorflow.keras.preprocessing import image
    from tensorflow.keras.models import load_model
    KERAS_AVAILABLE = True
except Exception:
    KERAS_AVAILABLE = False
    print("Warning: TensorFlow/Keras not installed — prediction will run in demo mode.")

app = Flask(__name__)
app.secret_key = secrets.token_hex(16)

# Folders
app.config['UPLOAD_FOLDER'] = 'uploads'
app.config['PATIENT_FOLDER'] = 'patient_data'

Path(app.config['UPLOAD_FOLDER']).mkdir(exist_ok=True)
Path(app.config['PATIENT_FOLDER']).mkdir(exist_ok=True)
Path("static/signatures").mkdir(parents=True, exist_ok=True)

# Allowed file types
ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg'}

def allowed_file(filename):
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS

# Class labels
TUMOR_CLASSES = ['Glioma', 'Meningioma', 'No Tumor', 'Pituitary Tumor']

# Global Model
model = None


# ---------------------------------------------------
# Load Model
# ---------------------------------------------------
def load_trained_model():
    global model
    model_files = ["model/best_model.h5", "model/final_model.h5", "model/model.h5"]

    for path in model_files:
        if os.path.exists(path):
            try:
                model = load_model(path)
                print("Model loaded:", path)
                return True
            except Exception as e:
                print("Error loading:", path, e)

    print("⚠ No valid model found — running prediction in DEMO mode.")
    return False


# ---------------------------------------------------
# Preprocess Image
# ---------------------------------------------------
def preprocess_image(img, target_size=(150, 150)):
    img = img.resize(target_size)

    if KERAS_AVAILABLE:
        arr = image.img_to_array(img)
    else:
        arr = np.asarray(img).astype(np.float32)

    arr = np.expand_dims(arr, axis=0)
    arr /= 255.0
    return arr



# ---------------------------------------------------
# Patient Data I/O
# ---------------------------------------------------
def save_patient_data(data):
    patient_id = data.get("patient_id", datetime.now().strftime("%Y%m%d%H%M%S"))
    path = os.path.join(app.config["PATIENT_FOLDER"], f"patient_{patient_id}.json")

    with open(path, "w") as f:
        json.dump(data, f, indent=4)

    return patient_id


def load_patient_data(patient_id):
    path = os.path.join(app.config["PATIENT_FOLDER"], f"patient_{patient_id}.json")
    if os.path.exists(path):
        with open(path, "r") as f:
            return json.load(f)
    return None


def get_all_patients():
    patients = []
    for file in os.listdir(app.config["PATIENT_FOLDER"]):
        if file.endswith(".json"):
            with open(os.path.join(app.config["PATIENT_FOLDER"], file), "r") as f:
                patients.append(json.load(f))
    return patients

def save_patient_to_db(name, age, gender, tumor_type, confidence):
    conn = get_db_connection()
    conn.execute(
        "INSERT INTO patients (name, age, gender, tumor_type, confidence, date) VALUES (?, ?, ?, ?, ?, ?)",
        (name, age, gender, tumor_type, confidence,
         datetime.now().strftime("%Y-%m-%d %H:%M:%S"))
    )
    conn.commit()
    conn.close()

# ---------------------------------------------------
# Routes
# ---------------------------------------------------

# ---------- LOGIN ----------
@app.route("/login", methods=["GET", "POST"])
def login():
    if request.method == "POST":
        username = request.form.get("username")
        password = request.form.get("password")

        # Simple demo login (can upgrade to DB later)
        if username == "admin" and password == "admin123":
            session["user"] = username
            flash("Login successful!", "success")
            return redirect(url_for("index"))
        else:
            flash("Invalid username or password", "danger")

    return render_template("login.html")


# ---------- LOGOUT ----------
@app.route("/logout")
def logout():
    session.pop("user", None)
    flash("Logged out successfully", "info")
    return redirect(url_for("login"))

@app.route("/")
def index():
    if "user" not in session:
        return redirect(url_for("login"))
    return render_template("index.html")



# ---------- Prediction ----------
@app.route("/predict", methods=["POST"])
def predict():
    if "file" not in request.files:
        return jsonify({"error": "No file received"}), 400

    file = request.files["file"]
    if file.filename == "":
        return jsonify({"error": "Empty file name"}), 400

    try:
        img = Image.open(file.stream).convert("RGB")
        x = preprocess_image(img)

        if model:
            preds = model.predict(x)
            idx = int(np.argmax(preds))
            tumor_type = TUMOR_CLASSES[idx]
            confidence = float(np.max(preds))
        else:
            import random
            tumor_type = random.choice(TUMOR_CLASSES)
            confidence = round(random.uniform(0.75, 0.98), 4)
        save_patient_to_db(
        name="Demo Patient",
        age=25,
        gender="Female",
        tumor_type=tumor_type,
        confidence=confidence
)

        return jsonify({
            "prediction": tumor_type,
            "confidence": confidence
        })

    except Exception as e:
        return jsonify({"error": str(e)}), 500
    

    
@app.route("/patients-db")
def patients_db():
    conn = get_db_connection()
    patients = conn.execute("SELECT * FROM patients").fetchall()
    conn.close()
    return render_template("patients_db.html", patients=patients)

# ---------- Patient Entry ----------
@app.route("/patient-entry", methods=["GET", "POST"])
def patient_entry():
    if request.method == "POST":
        name = request.form.get("name")
        age = request.form.get("age")
        gender = request.form.get("gender")
        notes = request.form.get("notes")

        patient_id = datetime.now().strftime("%Y%m%d%H%M%S")

        data = {
            "patient_id": patient_id,
            "name": name,
            "age": age,
            "gender": gender,
            "notes": notes,
            "date": datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        }

        save_patient_data(data)
        flash("Patient added successfully!", "success")
        return redirect(url_for("patient_repository"))

    return render_template("patient_entry.html")


# ---------- Patient Repository ----------
@app.route("/patient-repository")
def patient_repository():
    patients = get_all_patients()
    return render_template("patient_repository.html", patients=patients)


# ---------- Patient Details ----------
@app.route("/patient-details/<patient_id>")
def patient_details(patient_id):
    patient = load_patient_data(patient_id)
    if not patient:
        return "Patient not found", 404
    return render_template("patient_details.html", patient=patient)


# ---------- Preprocessing Comparison ----------
@app.route("/preprocessing-comparison", methods=["GET", "POST"])
def preprocessing_comparison():
    if request.method == "GET":
        return render_template("preprocessing_comparison.html",
                               original=None, processed=None, filename=None)

    file = request.files.get("file")
    if not file:
        return render_template("preprocessing_comparison.html",
                               original=None, processed=None,
                               filename="No image uploaded")

    from PIL import Image, ImageEnhance, ImageFilter
    import io, base64

    img = Image.open(file.stream).convert("RGB")

    # ---- Preprocessing ----
    gray = img.convert("L")
    enhance = ImageEnhance.Contrast(gray).enhance(1.5)
    processed = enhance.filter(ImageFilter.SMOOTH_MORE)

    def to_base(op_img):
        buf = io.BytesIO()
        op_img.save(buf, format="PNG")
        return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()

    return render_template(
        "preprocessing_comparison.html",
        original=to_base(img),
        processed=to_base(processed),
        filename=file.filename
    )



# ---------- Tumor Growth ----------
@app.route("/tumor-growth")
def tumor_growth():
    return render_template("tumor-growth.html")


# ---------- Report ----------
@app.route("/report/<patient_id>")
def report(patient_id):
    patient = load_patient_data(patient_id)
    if not patient:
        return "Patient not found", 404
    return render_template("report.html", patient=patient)


# ---------------------------------------------------
# Run Server
# ---------------------------------------------------
if __name__ == "__main__":
    load_trained_model()
    app.run(debug=True, host="0.0.0.0", port=5000)
