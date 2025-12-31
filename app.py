import cv2
import os
from flask import Flask, render_template, request

app = Flask(__name__)

# ---------- Paths ----------
DATASET_DIR = "dataset"
os.makedirs(DATASET_DIR, exist_ok=True)

# ---------- Face Detector ----------
face_detector = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)

# ---------- Home ----------
@app.route("/")
def index():
    return render_template("index.html")

# ---------- Register Face ----------
@app.route("/register", methods=["GET", "POST"])
def register():
    if request.method == "POST":
        name = request.form["name"]

        user_path = os.path.join(DATASET_DIR, name)
        os.makedirs(user_path, exist_ok=True)

        cam = cv2.VideoCapture(0)
        count = 0

        while True:
            ret, frame = cam.read()
            if not ret:
                break

            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            faces = face_detector.detectMultiScale(gray, 1.3, 5)

            for (x, y, w, h) in faces:
                count += 1
                cv2.imwrite(
                    f"{user_path}/{count}.jpg",
                    gray[y:y+h, x:x+w]
                )
                cv2.rectangle(frame, (x, y), (x+w, y+h), (255, 0, 0), 2)

            cv2.imshow("Register Face", frame)

            if cv2.waitKey(1) == 27 or count >= 20:
                break

        cam.release()
        cv2.destroyAllWindows()

        # ✅ DIRECT RENDER (NO REDIRECT)
        return render_template("success.html", name=name)

    return render_template("register.html")

@app.route("/attendance")
def attendance():
    """
    This page is used to mark attendance.
    Later we can connect camera & face recognition here.
    """
    return render_template("attendance.html")


if __name__ == "__main__":
    app.run(debug=True)
