from flask import Flask, render_template, Response, request, jsonify, session, redirect, url_for
import cv2
import numpy as np
import uuid
import threading
import time
import os

from core.cv_pipeline import detect_faces, recognize_face, extract_embeddings, train_knn
from core.data_manager import save_user, save_embedding, mark_attendance, get_attendance, get_users, get_daily_summary

app = Flask(__name__)
# Generate random key for session encryption
app.secret_key = os.urandom(24)

# Global variables for the video stream
camera = None
latest_frame = None
latest_frame_lock = threading.Lock()
scanner_status = {"message": "Looking for faces...", "type": "info"}

def get_camera():
    global camera
    if camera is None:
        camera = cv2.VideoCapture(0)
    return camera

def gen_frames():
    global latest_frame, scanner_status
    cam = get_camera()
    
    last_marked_time = 0
    mark_cooldown = 4.0 # seconds
    
    while True:
        success, frame = cam.read()
        if not success:
            break
            
        with latest_frame_lock:
            latest_frame = frame.copy()
            
        # Recognition Pipeline
        faces = detect_faces(frame)
        current_time = time.time()
        
        if len(faces) == 0:
            scanner_status = {"message": "Looking for faces...", "type": "info"}
        
        for face_box in faces:
            x, y, w, h = face_box
            user_id, distance = recognize_face(frame, face_box)
            
            name = "Unknown"
            color = (0, 0, 255) # Red for unknown
            extra_text = ""
            
            if user_id and user_id != "Unknown":
                color = (0, 255, 0) # Green for known
                name = get_users().get(user_id, {}).get("name", "Unknown")
                
                # Check attendance interval
                if current_time - last_marked_time > mark_cooldown:
                    success, msg = mark_attendance(user_id, name)
                    if success:
                        extra_text = "- Added"
                        scanner_status = {"message": f"Attendance marked for {name}!", "type": "success"}
                        last_marked_time = current_time
                    else:
                        extra_text = "- Dupe"
                        scanner_status = {"message": f"{name}, your attendance is already marked today.", "type": "warning"}
            else:
                scanner_status = {"message": "No matching user found in database.", "type": "error"}
                
            # Draw box and label directly on the OpenCV frame
            cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
            cv2.putText(frame, f"{name} {extra_text}", (x, y - 10), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
                        
        ret, buffer = cv2.imencode('.jpg', frame)
        frame_bytes = buffer.tobytes()
        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/scanner')
def scanner():
    return render_template('scanner.html')

@app.route('/signup', methods=['GET'])
def signup():
    return render_template('signup.html')

@app.route('/admin_login', methods=['GET', 'POST'])
def admin_login():
    if request.method == 'POST':
        data = request.json
        if data.get('username') == 'admin' and data.get('password') == 'admin':
            session['admin_logged_in'] = True
            return jsonify({"success": True, "redirect": url_for('admin')})
        return jsonify({"success": False, "message": "Invalid Credentials"}), 401
    
    return render_template('admin_login.html')

@app.route('/admin')
def admin():
    if not session.get('admin_logged_in'):
        return redirect(url_for('admin_login'))
        
    present_list, absent_list = get_daily_summary()
    return render_template('admin.html', present=present_list, absent=absent_list)

@app.route('/video_feed')
def video_feed():
    return Response(gen_frames(), mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route('/api/status')
def api_status():
    global scanner_status
    return jsonify(scanner_status)

@app.route('/register', methods=['POST'])
def register_user():
    data = request.json
    name = data.get('name')
    
    if not name:
        return jsonify({"success": False, "message": "Name is required"}), 400
        
    global latest_frame
    with latest_frame_lock:
        if latest_frame is None:
            cam = get_camera()
            for _ in range(5):
                cam.grab()
            success, frame = cam.read()
            if not success:
                return jsonify({"success": False, "message": "Failed to access camera directly."}), 500
            latest_frame = frame.copy()
            
        img = latest_frame.copy()
        
    try:
        faces = detect_faces(img)
        if len(faces) == 0:
            return jsonify({"success": False, "message": "No face detected in the camera. Look directly at it."}), 400
        if len(faces) > 1:
            return jsonify({"success": False, "message": "Multiple faces detected. Please ensure only your face is visible."}), 400
            
        x, y, w, h = faces[0]
        margin = int(min(w, h) * 0.1)
        face_crop = img[max(0, y-margin):min(img.shape[0], y+h+margin), max(0, x-margin):min(img.shape[1], x+w+margin)]
        
        embedding = extract_embeddings(face_crop)
        if embedding is None:
            return jsonify({"success": False, "message": "Failed to extract features."}), 500
            
        user_id = str(uuid.uuid4())
        save_user(user_id, name)
        save_embedding(user_id, embedding)
        train_knn()
        
        return jsonify({"success": True, "message": f"Successfully registered {name}!"})
        
    except Exception as e:
        print(f"Error in registration: {e}")
        return jsonify({"success": False, "message": "Internal server error"}), 500

if __name__ == '__main__':
    app.run(debug=False, port=5005, host='0.0.0.0', threaded=True)
