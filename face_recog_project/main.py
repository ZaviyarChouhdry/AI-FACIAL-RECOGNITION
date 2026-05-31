import face_recognition
import cv2
import numpy as np
import pickle
import os
import datetime
import time # Required for small delays during enrollment

# --- File path for the persistent details database ---
DETAILS_DB_PATH = "person_details.pkl"

# --- Configuration ---
MODEL_PATH = "trained_model.pkl"
FRAME_THICKNESS = 2
FONT_THICKNESS = 2
TOLERANCE = 0.5  # Stricter tolerance to prevent Unknown faces from being misidentified
FRAME_SKIP = 8  # Set to 8 for maximum lag reduction and smooth tracking

# PERSON_DETAILS_DB holds the required static information linked to the detected name.
# This default structure is used on first run if no persistent data exists.
PERSON_DETAILS_DB = {
    "ALI": {
        "CNIC": "16202-4617721-1",
        "AGE": "20-22",
        "GENDER": "M"          
    },
    "HUDA": {
        "CNIC": "61101-6677461-0",
        "AGE": "20-21",
        "GENDER": "F"       
    },
    "MOHIB": {
        "CNIC": "56601-9977214-6",
        "AGE": "19-21",
        "GENDER": "M"         
    },
    "UMAL": {
        "CNIC": "82101-9650376-8",
        "AGE": "19-21",
        "GENDER": "F"       
    },
    "ZAVIYAR": {
        "CNIC": "42501-5213645-3",
        "AGE": "19-21",
        "GENDER": "M"         
    },
    # Default for unknown faces
    "UNKNOWN": {
        "CNIC": "N/A",
        "AGE": "N/A",
        "GENDER": "N/A"
    }
}

# --- Persistence Functions ---
def save_person_details_db(db):
    """Saves the current PERSON_DETAILS_DB dictionary to a pickle file."""
    try:
        # Use 'wb' (write binary) mode for saving with pickle 
        with open(DETAILS_DB_PATH, "wb") as f:
            pickle.dump(db, f)
    except Exception as e:
        print(f"ERROR: Failed to save details database: {e}")

def load_person_details_db(default_db):
    """Loads the persistent PERSON_DETAILS_DB or returns the default."""
    if os.path.exists(DETAILS_DB_PATH):
        try:
            # Use 'rb' (read binary) mode for loading with pickle 
            with open(DETAILS_DB_PATH, "rb") as f:
                return pickle.load(f)
        except Exception as e:
            print(f"WARNING: Failed to load persistent details database. Using default. Error: {e}")
            return default_db
    return default_db

# --- Function to load the model ---
def load_model(path):
    """Loads known face encodings and names from a pickle file."""
    if not os.path.exists(path):
        print(f"ERROR: Model file not found at {path}. Please run train.py first.")
        return None, None
    
    with open(path, "rb") as f:
        data = pickle.load(f)
        known_encodings = data["encodings"]
        known_names = data["names"]
    
    print(f"✅ Model loaded successfully! {len(known_encodings)} encodings for {len(set(known_names))} unique people.")
    return known_encodings, known_names

# --- Function to log access events ---
def log_access(name, status):
    """Writes a timestamped record of the recognition event to a file."""
    timestamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    log_entry = f"[{timestamp}] - NAME: {name} - STATUS: {status}\n"
    
    try:
        with open("access_log.txt", "a") as f:
            f.write(log_entry)
    except Exception as e:
        print(f"ERROR: Could not write to log file: {e}")

# --- Function to enroll a new person (FINAL, ROBUST VERSION with all fixes) ---
def enroll_new_person(frame, known_encodings, known_names):
    """Saves the image, collects details, updates the model, and updates the database."""
    print("\n\n--- ENROLLMENT MODE ACTIVATED ---")
    
    # 1. Capture and Save the Face Image
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    temp_img_path = f"new_person_{timestamp}.jpg"
    
    cv2.imwrite(temp_img_path, frame)
    print(f"Image saved for enrollment at: {temp_img_path}")
    
    # 2. Get User Input (PowerShell window)
    new_name_raw = input("Enter new person's NAME (e.g., AHMED): ")
    new_name = new_name_raw.strip().upper() # CRITICAL FIX: Strip whitespace
    
    new_cnic = input("Enter CNIC (e.g., 12345-6789012-3): ")
    new_age = input("Enter AGE RANGE (e.g., 25-27): ")
    new_gender = input("Enter GENDER (M/F): ").upper()
    
    # Basic input validation
    if not new_name or not new_cnic:
        print("Enrollment aborted: Name and CNIC are required.")
        os.remove(temp_img_path)
        return known_encodings, known_names

    # 3. Setup Folders and Move Image
    person_dir = os.path.join("images_source", new_name)
    os.makedirs(person_dir, exist_ok=True)
    
    # CRITICAL FIX: Generate a unique filename by counting existing files
    existing_files = [f for f in os.listdir(person_dir) if f.endswith('.jpg')]
    file_count = len(existing_files) + 1
    final_img_path = os.path.join(person_dir, f"{new_name}_{file_count}.jpg")
    
    try:
        os.rename(temp_img_path, final_img_path)
    except Exception as e:
        print(f"❌ FATAL ERROR during file move: {e}")
        return known_encodings, known_names

    # 4. Update the Database (Adds to static dictionary)
    global PERSON_DETAILS_DB
    PERSON_DETAILS_DB[new_name] = {
        "CNIC": new_cnic,
        "AGE": new_age,
        "GENDER": new_gender
    }
    
    # 5. Run the Training Process 
    print("\n--- UPDATING MODEL: Encoding new face... ---")
    try:
        new_face_image = face_recognition.load_image_file(final_img_path)
        
        # CRITICAL FIX FOR "LIST INDEX OUT OF RANGE" ERROR: 
        new_face_encodings = face_recognition.face_encodings(new_face_image) 

        if new_face_encodings:
            # If at least one encoding was found, proceed
            new_face_encoding = new_face_encodings[0]
            
            # Append new data to existing lists
            known_encodings.append(new_face_encoding)
            known_names.append(new_name)
            
            # Save the updated model file (CRITICAL STEP)
            with open(MODEL_PATH, "wb") as f:
                pickle.dump({"encodings": known_encodings, "names": known_names}, f)
            
            # Save the updated persistent details database (CRITICAL FIX for details persistence)
            save_person_details_db(PERSON_DETAILS_DB)
            
            print(f"✅ ENROLLMENT COMPLETE! {new_name} added to model and database.")
            log_access(new_name, "ENROLLMENT_SUCCESS")

        else:
            # Handle the case where the face recognition library found NO face
            print("❌ ERROR: No face was detected in the captured image. Enrollment aborted.")
            log_access(new_name, "ENROLLMENT_FAILED_NO_FACE")
            os.remove(final_img_path) # Clean up the image that failed to encode
            
    except Exception as e:
        # Catch other errors like file loading failure
        print(f"❌ FATAL ERROR during encoding/saving: {e}")
        log_access(new_name, "ENROLLMENT_FAILED_FATAL")

    time.sleep(1.5)
    print("--- LIVE FEED RESUMED ---")
    return known_encodings, known_names

# --- Function to detect and recognize faces (MODIFIED TO RETURN DISTANCE) ---
def detect_and_recognize_faces(rgb_small_frame, known_encodings, known_names):
    """Performs the expensive detection and recognition and returns locations, names, and distances."""
    
    # CRITICAL FIX FOR TYPE ERROR: Forces array to be contiguous in memory (dlib requirement)
    rgb_small_frame = np.ascontiguousarray(rgb_small_frame) 

    face_locations = face_recognition.face_locations(rgb_small_frame, model="hog")
    face_encodings = face_recognition.face_encodings(rgb_small_frame, face_locations)

    current_detection_data = [] # Store all data: location, name, distance
    
    for face_encoding, face_location in zip(face_encodings, face_locations):
        name = "Unknown"
        distance = 1.0 # Default max distance for unknown
        
        matches = face_recognition.compare_faces(known_encodings, face_encoding, tolerance=TOLERANCE)
        face_distances = face_recognition.face_distance(known_encodings, face_encoding)
        best_match_index = np.argmin(face_distances)

        if matches[best_match_index]:
            name = known_names[best_match_index].upper()
            distance = face_distances[best_match_index]
        
        current_detection_data.append({
            'location': face_location,
            'name': name,
            'distance': distance
        })
        
    return current_detection_data

# --- Function to draw boxes (Runs EVERY frame using the cache) ---
def draw_boxes(frame, face_detection_cache):
    """Draws boxes and labels based on cached locations, scaled up, and displays all details."""
    
    scale_factor = 8 
    
    for detection in face_detection_cache:
        name = detection['name']
        face_location = detection['location']
        
        # Use the persistent details to display CNIC, AGE, GENDER
        details = PERSON_DETAILS_DB.get(name, PERSON_DETAILS_DB["UNKNOWN"])
        
        # Scale up coordinates
        top, right, bottom, left = [coord * scale_factor for coord in face_location]

        color = (0, 255, 0) if name != "Unknown" else (0, 0, 255)
        
        # --- TEXT LINES ---
        name_text = f"NAME: {name}"
        cnic_text = f"CNIC: {details['CNIC']}"
        age_gender_text = f"AGE: {details['AGE']} | GENDER: {details['GENDER']}"

        # --- DRAW BOXES & BARS ---
        cv2.rectangle(frame, (left, top), (right, bottom), color, FRAME_THICKNESS)
        cv2.rectangle(frame, (left, top - 65), (right, top), color, cv2.FILLED)
        cv2.rectangle(frame, (left, bottom), (right, bottom + 35), color, cv2.FILLED)

        # --- DISPLAY TEXT ---
        font = cv2.FONT_HERSHEY_DUPLEX
        cv2.putText(frame, name_text, (left + 6, top - 40), font, 0.6, (0, 0, 0), FONT_THICKNESS)
        cv2.putText(frame, cnic_text, (left + 6, top - 10), font, 0.6, (0, 0, 0), FONT_THICKNESS)
        cv2.putText(frame, age_gender_text, (left + 6, bottom + 25), font, 0.6, (0, 0, 0), FONT_THICKNESS)
        
    return frame

# --- Main Execution ---
if __name__ == '__main__':
    # CRITICAL FIX: Load the persistent details database first
    # This correctly assigns the persistent dictionary to the global variable.
    PERSON_DETAILS_DB = load_person_details_db(PERSON_DETAILS_DB)
    
    # Load the Model (Uses the potentially new names from the loaded database)
    known_encodings, known_names = load_model(MODEL_PATH)

    if known_encodings is None:
        exit()
        
    video_capture = cv2.VideoCapture(0)

    if not video_capture.isOpened():
        print("ERROR: Could not open webcam (index 0). Check device connections.")
        exit()

    print("\n🎥 Starting live detection with full optimization.")
    print("   Press 'A' to ENROLL an unknown face.")
    print("   Press 'Q' to quit.")
    
    frame_count = 0 
    face_detection_cache = [] # Cache now holds structured data
    last_logged_name = ""     # Tracking variable for debounce logging

    # Main video processing loop
    while True:
        ret, frame = video_capture.read()
        
        if not ret:
            print("ERROR: Failed to capture image from camera.")
            break

        frame = cv2.flip(frame, 1) # Flip for mirror effect

        # -----------------------------------------------------------------
        # 1. DETECTION AND CLASSIFICATION LOGIC (Runs only 1 out of 8 frames)
        # -----------------------------------------------------------------
        if frame_count % FRAME_SKIP == 0:
            # Prepare small frame for expensive detection
            small_frame = cv2.resize(frame, (0, 0), fx=0.125, fy=0.125)
            rgb_small_frame = small_frame[:, :, ::-1]
            
            # Run the expensive recognition
            current_detection_data = detect_and_recognize_faces(
                rgb_small_frame, known_encodings, known_names)
            
            # Update the cache with the new results
            face_detection_cache = current_detection_data
            
            # --- CONSOLIDATED DEBOUNCE LOGGING & CONSOLE OUTPUT ---
            
            # Combine all detected names into a single list 
            detected_names = [d['name'] for d in current_detection_data]
            current_main_name = detected_names[0] if detected_names else "NO_ONE_SEEN"
            
            # Log and print ONLY if the main detected name HAS CHANGED
            if current_main_name != last_logged_name:
                
                # Check if we transitioned from a known person to Unknown, or vice versa
                if current_main_name != "NO_ONE_SEEN":
                    
                    # Get details for the primary detected person
                    details = PERSON_DETAILS_DB.get(current_main_name, PERSON_DETAILS_DB["UNKNOWN"])
                    status = "RECOGNIZED" if current_main_name != "Unknown" else "UNKNOWN_DETECTED"
                    
                    # Find the distance of the main person (if available)
                    distance = next((d['distance'] for d in current_detection_data if d['name'] == current_main_name), 1.0)
                    
                    # 1. Log to File (access_log.txt)
                    log_access(current_main_name, status)
                    
                    # 2. Console Output (Full Details - Print only once per person change)
                    print("\n" + "="*60)
                    print(f"[{datetime.datetime.now().strftime('%H:%M:%S')}] --- NEW STATUS DETECTED ---")
                    print(f"  > ID: {current_main_name} (Status: {status})")
                    print(f"    CNIC: {details['CNIC']} | AGE: {details['AGE']} | GENDER: {details['GENDER']}")
                    if current_main_name != "Unknown":
                        print(f"    Confidence (Distance): {distance:.4f} (Tolerance: {TOLERANCE})")
                    else:
                        print("    Action Required: Press 'A' to Enroll.")
                    print("="*60)

                # Update the tracking variable to the current state
                last_logged_name = current_main_name
            # -----------------------------------------------

        # -----------------------------------------------------------------
        # 2. DRAWING LOGIC (Runs on EVERY frame using the cache)
        # -----------------------------------------------------------------
        frame = draw_boxes(frame, face_detection_cache)
        
        frame_count += 1

        # Display the resulting frame
        cv2.imshow('Face Recognition System', frame)

        # -----------------------------------------------------------------
        # 3. KEY PRESS LOGIC (Handle Enrollment and Quit)
        # -----------------------------------------------------------------
        key = cv2.waitKey(1) & 0xFF
        
        # Trigger: Press 'A' to Add (Enroll) a new person
        if key == ord('a') or key == ord('A'):
            # The loop pauses while the enrollment function runs
            known_encodings, known_names = enroll_new_person(frame, known_encodings, known_names)
            
        # Trigger: Press 'Q' to Quit
        if key == ord('q') or key == ord('Q'):
            break

    # When everything is done, release the capture
    video_capture.release()
    cv2.destroyAllWindows()