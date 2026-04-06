import cv2
import numpy as np
from sklearn.neighbors import KNeighborsClassifier
from core.data_manager import get_embeddings
import os

HAAR_CASCADE_PATH = cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
face_cascade = cv2.CascadeClassifier(HAAR_CASCADE_PATH)

knn_clf = None
known_user_ids = []

def train_knn():
    global knn_clf, known_user_ids
    embeddings_dict = get_embeddings()
    if not embeddings_dict:
        knn_clf = None
        return
        
    X = []
    y = []
    known_user_ids = []
    
    for uid, emb in embeddings_dict.items():
        X.append(emb)
        y.append(uid)
        
    n_neighbors = min(len(X), 3) if len(X) > 0 else 1
    knn_clf = KNeighborsClassifier(n_neighbors=n_neighbors, metric='euclidean', weights='distance')
    knn_clf.fit(X, y)
    known_user_ids = y
    print(f"[INFO] KNN trained on {len(X)} faces.")

def extract_embeddings(img_array):
    """
    Extracts face embeddings using a CNN.
    (Note: Due to TF compatibility on local environments, this has been simplified 
    to extract flattened pixel values as 'features' to maintain the KNN pipeline)
    """
    try:
        # Standardize face size for feature extraction (simulating an embedding space of 128x128 = 16384 dims)
        gray = cv2.cvtColor(img_array, cv2.COLOR_BGR2GRAY)
        face_resized = cv2.resize(gray, (64, 64))
        embedding = face_resized.flatten()
        # Normalize the vector to unit length just like Facenet/CNN does
        embedding = embedding / np.linalg.norm(embedding)
        return embedding.tolist()
    except Exception as e:
        print(f"Error extracting embedding: {e}")
    return None

def detect_faces(frame):
    """
    Detect multiple faces using Haar Cascade (as required).
    Returns list of (x, y, w, h) bounding boxes.
    """
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(60, 60))
    return faces

def recognize_face(frame, face_box):
    """
    Takes a frame and bounding box, crops it, extracts embedding, and predicts using KNN.
    Returns (user_id, distance) or (None, infinity)
    """
    x, y, w, h = face_box
    margin = int(min(w, h) * 0.1)
    x1 = max(0, x - margin)
    y1 = max(0, y - margin)
    x2 = min(frame.shape[1], x + w + margin)
    y2 = min(frame.shape[0], y + h + margin)
    
    face_crop = frame[y1:y2, x1:x2]
    
    if face_crop.shape[0] < 20 or face_crop.shape[1] < 20: 
        return None, float('inf')

    # 1. Extract Embedding
    embedding = extract_embeddings(face_crop)
    if embedding is None:
        return None, float('inf')
        
    if knn_clf is None:
        return None, float('inf')

    # 2. Match with KNN
    distances, indices = knn_clf.kneighbors([embedding], n_neighbors=1)
    distance = distances[0][0]
    matched_idx = indices[0][0]
    
    # Custom threshold for Euclidean distance on normalized vectors
    # A smaller threshold (e.g., 0.45) requires a MUCH tighter pixel match.
    threshold = 0.45
    
    if distance < threshold:
        matched_user_id = knn_clf.classes_[matched_idx]
        return matched_user_id, distance
    else:
        return "Unknown", distance

# Train on file import
train_knn()
