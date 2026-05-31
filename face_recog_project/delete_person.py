import pickle
import os

# --- Configuration (Must match main.py) ---
MODEL_PATH = "trained_model.pkl"
DETAILS_DB_PATH = "person_details.pkl" 
# ---

# --- Hardcoded Defaults (Copied from main.py for Synchronization) ---
# This dictionary is needed to ensure the original 5 people's details are saved persistently.
DEFAULT_PERSON_DETAILS_DB = {
    "ALI": {"CNIC": "16202-4617721-1", "AGE": "20-22", "GENDER": "M"},
    "HUDA": {"CNIC": "61101-6677461-0", "AGE": "20-21", "GENDER": "F"},
    "MOHIB": {"CNIC": "56601-9977214-6", "AGE": "19-21", "GENDER": "M"},
    "UMAL": {"CNIC": "82101-9650376-8", "AGE": "19-21", "GENDER": "F"},
    "ZAVIYAR": {"CNIC": "42501-5213645-3", "AGE": "19-21", "GENDER": "M"},
    "UNKNOWN": {"CNIC": "N/A", "AGE": "N/A", "GENDER": "N/A"}
}

def save_db(db):
    """Saves the details dictionary to the persistent file."""
    try:
        with open(DETAILS_DB_PATH, "wb") as f:
            pickle.dump(db, f)
        return True
    except Exception as e:
        print(f"ERROR: Failed to save details database: {e}")
        return False

def synchronize_and_load_db():
    """
    Loads existing persistent data and merges it with the hardcoded defaults.
    This ensures ALL records (originals + new enrollees) are complete.
    Saves the complete dictionary back before returning it.
    """
    
    # 1. Load existing persistent data (new enrollees like IMRAN KHAN)
    details_db = {}
    if os.path.exists(DETAILS_DB_PATH):
        try:
            with open(DETAILS_DB_PATH, "rb") as f:
                details_db = pickle.load(f)
        except:
            print("Warning: Existing person_details.pkl file corrupt. Starting fresh merge.")
            
    # 2. Merge Defaults with Existing Data
    # Start with defaults, then update with any details from the persistent file (new enrollees)
    merged_db = DEFAULT_PERSON_DETAILS_DB.copy()
    merged_db.update(details_db)
    
    # 3. Save the merged data back to ensure persistence for the originals
    if save_db(merged_db):
        print("✅ DATABASE SYNC: Hardcoded details merged successfully into persistent file.")
    
    return merged_db

def save_and_reload(known_encodings, known_names, details_db, person_to_delete):
    """Saves the modified model and details database back to files."""
    
    # 1. Save the modified model (encodings and names)
    with open(MODEL_PATH, "wb") as f:
        pickle.dump({"encodings": known_encodings, "names": known_names}, f)
    print(f"\n✅ SUCCESS: Deleted encoding(s) for '{person_to_delete}' from {MODEL_PATH}.")
    
    # 2. Save the modified details database
    if save_db(details_db):
        print(f"✅ SUCCESS: Deleted user details for '{person_to_delete}' from {DETAILS_DB_PATH}.")
    

def delete_person_interactive():
    """Provides a numbered menu to select and delete an enrolled person."""
    
    # --- SYNCHRONIZE AND LOAD DATA ---
    details_db = synchronize_and_load_db()

    # --- Load Trained Model ---
    if not os.path.exists(MODEL_PATH):
        print(f"Error: Model file not found at {MODEL_PATH}. Aborting.")
        return

    try:
        with open(MODEL_PATH, "rb") as f:
            model_data = pickle.load(f)
        known_encodings = model_data["encodings"]
        known_names = model_data["names"]
    except Exception as e:
        print(f"Error loading model data: {e}")
        return

    # --- Filter Names for Menu ---
    # List of names the user can actually delete (excluding 'UNKNOWN')
    unique_names_in_model = sorted(list(set(known_names)))
    deletable_names = [name for name in unique_names_in_model if name != 'UNKNOWN']
    
    if not deletable_names:
        print("\n❌ No unique enrolled people found (or only 'UNKNOWN' exists). Deletion menu aborted.")
        return

    # --- Display Menu ---
    print("\n" + "="*60)
    print("      FACEGUARD PRO - INTERACTIVE DELETION MENU     ")
    print("="*60)
    print("Current Enrolled People (Select a number to delete):")
    
    name_map = {} # Map number input to the name string
    
    # Display the full, correct details by pulling from the merged details_db
    for i, name in enumerate(deletable_names, 1):
        # *** CRITICAL FIX: Use UPPERCASE name for lookup to match database keys ***
        lookup_name = name.upper() 
        
        details = details_db.get(lookup_name, {'CNIC': 'N/A', 'AGE': 'N/A', 'GENDER': 'N/A'})
        
        # Display the menu item
        # The 'name' variable (e.g., 'ali') is used for display spacing
        print(f"  {i}. {name:<15} | CNIC: {details['CNIC']:<18} | Age/Gender: {details['AGE']}/{details['GENDER']}")
        name_map[str(i)] = name
        
    print("-" * 60)
    
    # --- Get User Input ---
    selection = input(f"Enter the number (1-{len(deletable_names)}) of the person to DELETE, or 'Q' to quit: ").strip().upper()
    
    if selection == 'Q' or selection not in name_map:
        print("\nDeletion cancelled.")
        return
        
    person_to_delete = name_map[selection]
    
    # --- Confirmation ---
    confirm = input(f"Are you sure you want to permanently delete ALL data for {person_to_delete}? (Y/N): ").strip().upper()
    
    if confirm != 'Y':
        print("\nDeletion cancelled by user.")
        return

    # --- Deletion Execution ---
    
    # 1. Delete from Model Data (Encodings/Names)
    # NOTE: The name here must also be standardized to UPPERCASE for accurate deletion
    indices_to_delete = [i for i, name_in_list in enumerate(known_names) if name_in_list.upper() == person_to_delete.upper()]
    
    # Delete backwards to prevent index shifts while deleting
    for index in sorted(indices_to_delete, reverse=True):
        known_encodings.pop(index)
        known_names.pop(index)
    
    # 2. Delete from Details Database
    # Use the uppercase name for deletion from the dictionary
    if person_to_delete.upper() in details_db:
        del details_db[person_to_delete.upper()]
    
    # 3. Save Changes (Saves the model and the details database)
    save_and_reload(known_encodings, known_names, details_db, person_to_delete)
    
    print("\n\n*** DELETION COMPLETE ***")
    print(f"When {person_to_delete} is shown to the camera, the system will now report 'UNKNOWN'.")
    print(f"\nTotal people remaining in model: {len(set(known_names)) - 1}.")


# --- Execute the function ---
if __name__ == '__main__':
    delete_person_interactive()