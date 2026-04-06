import json
import os
from datetime import datetime

EMBEDDINGS_FILE = "data/embeddings.json"
ATTENDANCE_FILE = "data/attendance.json"
USERS_FILE = "data/users.json"

def init_db():
    for file in [EMBEDDINGS_FILE, ATTENDANCE_FILE, USERS_FILE]:
        if not os.path.exists(file):
            with open(file, 'w') as f:
                if "attendance" in file:
                    json.dump([], f)
                else:
                    json.dump({}, f)

def get_embeddings():
    if not os.path.exists(EMBEDDINGS_FILE): return {}
    with open(EMBEDDINGS_FILE, 'r') as f:
        return json.load(f)

def save_embedding(user_id, embedding_vector):
    data = get_embeddings()
    # Save embedding. DeepFace vectors are python lists.
    data[user_id] = embedding_vector
    with open(EMBEDDINGS_FILE, 'w') as f:
        json.dump(data, f)
        
def get_users():
    if not os.path.exists(USERS_FILE): return {}
    with open(USERS_FILE, 'r') as f:
        return json.load(f)
        
def save_user(user_id, name):
    data = get_users()
    data[user_id] = {"name": name}
    with open(USERS_FILE, 'w') as f:
        json.dump(data, f)

def get_attendance():
    if not os.path.exists(ATTENDANCE_FILE): return []
    with open(ATTENDANCE_FILE, 'r') as f:
        return json.load(f)

def mark_attendance(user_id, name):
    data = get_attendance()
    now = datetime.now()
    date_str = now.strftime("%Y-%m-%d")
    time_str = now.strftime("%H:%M:%S")
    
    # Check if already marked today
    for entry in data:
        if entry['user_id'] == user_id and entry['date'] == date_str:
            return False, "Already marked today"
            
    # Mark it
    new_entry = {
        "user_id": user_id,
        "name": name,
        "date": date_str,
        "time": time_str
    }
    data.append(new_entry)
    with open(ATTENDANCE_FILE, 'w') as f:
        json.dump(data, f)
    return True, "Attendance marked successfully"

def get_daily_summary():
    """ Returns a list of present, and a list of absent employees for today. """
    users = get_users()
    attendance = get_attendance()
    now = datetime.now()
    date_str = now.strftime("%Y-%m-%d")
    
    # Extract users who logged in today
    present_user_ids = set()
    present_list = []
    
    for entry in attendance:
        if entry['date'] == date_str:
            uid = entry['user_id']
            if uid not in present_user_ids:
                present_user_ids.add(uid)
                # Attach specific time info
                entry_copy = entry.copy()
                present_list.append(entry_copy)
                
    # Filter absent users
    absent_list = []
    for uid, udata in users.items():
        if uid not in present_user_ids:
            absent_list.append({
                "user_id": uid,
                "name": udata.get('name', 'Unknown')
            })
            
    return present_list, absent_list

# Initialize databases on import
init_db()
