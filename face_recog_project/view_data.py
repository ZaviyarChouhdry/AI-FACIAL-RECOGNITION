import pickle
import os

# --- Configuration (Must match main.py) ---
MODEL_PATH = "trained_model.pkl"
DETAILS_DB_PATH = "person_details.pkl"
# ---

def view_project_data():
    """Loads and prints the contents of both persistent data files."""
    
    print("\n" + "="*70)
    print("           FACE GUARD PRO | DATA CONTENTS (READ-ONLY)           ")
    print("="*70)

    # 1. Accessing the TRAINED MODEL (Encodings)
    print("\n--- 🧠 TRAINED MODEL DATA (trained_model.pkl) ---")
    if os.path.exists(MODEL_PATH):
        try:
            with open(MODEL_PATH, "rb") as f:
                model_data = pickle.load(f)
            
            names = model_data["names"]
            encodings = model_data["encodings"]
            
            # Use a set to count unique names
            unique_names = sorted([n for n in list(set(names)) if n != 'UNKNOWN'])
            
            print(f"✅ Success: Model file loaded.")
            print(f"Total Unique People Enrolled: {len(unique_names)}")
            print(f"Names Found: {', '.join(unique_names)}")
            print(f"Total Encodings Stored: {len(encodings)} (Each person may have multiple samples)")
            
        except Exception as e:
            print(f"❌ Error: Could not load trained_model.pkl. Error: {e}")
    else:
        print(f"❌ Error: trained_model.pkl not found. Please run your training script first.")
        
    
    # 2. Accessing the PERSON DETAILS DATABASE
    print("\n--- 📋 USER DETAILS DATABASE (person_details.pkl) ---")
    if os.path.exists(DETAILS_DB_PATH):
        try:
            with open(DETAILS_DB_PATH, "rb") as f:
                details_db = pickle.load(f)
            
            # Filter out 'UNKNOWN' entry for the count
            display_records = {k: v for k, v in details_db.items() if k != 'UNKNOWN'}
            
            print(f"✅ Success: Details database loaded.")
            print(f"Total Records (Names) Found: {len(display_records)}")
            
            # --- FIX: Adjusted Column Widths for Alignment ---
            print("\n" + "="*70)
            header = f"| {'NAME':<15} | {'CNIC':<20} | {'AGE':<8} | {'GENDER':<8} |"
            print(header)
            print("="*70)
            
            # Print the details for each person, handling the UNKNOWN key
            sorted_names = sorted(display_records.keys())
            
            for name in sorted_names:
                details = details_db[name]
                # Use adjusted widths for alignment
                print(f"| {name:<15} | {details['CNIC']:<20} | {details['AGE']:<8} | {details['GENDER']:<8} |")
            
            print("="*70)

        except Exception as e:
            print(f"❌ Error: Could not load person_details.pkl. Error: {e}")
    else:
        print(f"❌ Error: person_details.pkl not found. Enroll a new person to create it.")

# --- Execute the function ---
if __name__ == '__main__':
    view_project_data()
    
    # --- FIX: Keep the console window open ---
    input("\nPress ENTER to close this window...")