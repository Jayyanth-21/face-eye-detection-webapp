from flask import Flask, render_template, Response, redirect, url_for
import cv2, os, time, atexit

app = Flask(__name__)

face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
eye_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_eye.xml')

camera = None
streaming = False
detect_enabled = True
CAPTURE_FOLDER = "static/captures"
os.makedirs(CAPTURE_FOLDER, exist_ok=True)

def generate_frames():
    global camera, streaming, detect_enabled
    while streaming and camera and camera.isOpened():
        success, frame = camera.read()
        if not success:
            break
        else:
            if detect_enabled:
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                faces = face_cascade.detectMultiScale(gray, 1.3, 5)
                for (x, y, w, h) in faces:
                    cv2.rectangle(frame, (x, y), (x + w, y + h), (255, 0, 0), 2)
                    roi_gray = gray[y:y+h, x:x+w]
                    roi_color = frame[y:y+h, x:x+w]
                    eyes = eye_cascade.detectMultiScale(roi_gray)
                    for (ex, ey, ew, eh) in eyes:
                        cv2.rectangle(roi_color, (ex, ey), (ex + ew, ey + eh), (0, 255, 0), 2)

            ret, buffer = cv2.imencode('.jpg', frame)
            frame = buffer.tobytes()

            yield (b'--frame\r\n'
                   b'Content-Type: image/jpeg\r\n\r\n' + frame + b'\r\n')

@app.route('/')
def index():
    global streaming, detect_enabled
    return render_template('index.html', streaming=streaming, detect_enabled=detect_enabled)

@app.route('/start')
def start_camera():
    global camera, streaming
    if not streaming:
        camera = cv2.VideoCapture(0)
        streaming = True
    return redirect(url_for('index'))

@app.route('/stop')
def stop_camera():
    global camera, streaming
    streaming = False
    if camera and camera.isOpened():
        camera.release()
    return redirect(url_for('index'))

@app.route('/toggle_detection')
def toggle_detection():
    global detect_enabled
    detect_enabled = not detect_enabled
    return redirect(url_for('index'))

@app.route('/capture')
def capture():
    global camera
    if camera and camera.isOpened():
        ret, frame = camera.read()
        if ret:
            filename = os.path.join(CAPTURE_FOLDER, f"capture_{int(time.time())}.jpg")
            cv2.imwrite(filename, frame)
    return redirect(url_for('index'))

@app.route('/video')
def video():
    return Response(generate_frames(),
                    mimetype='multipart/x-mixed-replace; boundary=frame')

@atexit.register
def cleanup():
    global camera
    if camera and camera.isOpened():
        camera.release()
        print("Camera released.")

if __name__ == "__main__":
    app.run(debug=True)
