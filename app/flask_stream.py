# flask_stream.py
from flask import Flask, Response
import cv2
import time

app = Flask(__name__)

cap = cv2.VideoCapture(0)  # đổi thành đường dẫn RTSP nếu cần

def gen_frames():
    while True:
        success, frame = cap.read()
        if not success:
            continue
        ret, buffer = cv2.imencode('.jpg', frame)
        if not ret:
            continue

        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + buffer.tobytes() + b'\r\n')
        time.sleep(0.03)  # Giới hạn FPS (30)

@app.route('/stream')
def stream():
    return Response(gen_frames(), mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route('/')
def index():
    return "<h2>Jetson MJPEG Stream</h2><img src='/stream' width='640'/>"

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000)
