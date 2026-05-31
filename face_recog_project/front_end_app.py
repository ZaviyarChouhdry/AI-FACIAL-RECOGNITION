import tkinter as tk
from tkinter import messagebox
import subprocess
import sys
import os
from PIL import Image, ImageTk

# --- Configuration (Project file names) ---
MAIN_SCRIPT = "main.py"
DELETE_SCRIPT = "delete_person.py" 
VIEW_SCRIPT = "view_data.py" 

# --- IMAGE PATH (Confirmed to be in project root) ---
# The file is in the project root folder, so we use the filename directly.
BACKGROUND_IMAGE_PATH = "pic.png" 
# ---------------------------------------------

class FaceGuardProApp:
    def __init__(self, master):
        self.master = master
        master.title("FaceGuard Pro Management Console")
        master.geometry("700x550") 
        master.resizable(True, True) 
        
        # --- FIX 1: Initialize background_label immediately to prevent 'no attribute' error ---
        self.background_label = None
        self._set_background(master)
        
        # --- Title ---
        # FIX: Removed explicit BG settings to resolve the _tkinter.TclError and restored black color
        self.title_label = tk.Label(master, 
                                    text="FACEGUARD PRO SYSTEM ACCESS", 
                                    font=("Helvetica", 20, "bold"), 
                                    fg="#000000") 
        self.title_label.place(relx=0.5, rely=0.1, anchor=tk.CENTER) 
        
        self.subtitle_label = tk.Label(master, 
                                    text="--- Real-Time Security Management ---", 
                                    font=("Helvetica", 12), 
                                    fg="#000000") 
        self.subtitle_label.place(relx=0.5, rely=0.18, anchor=tk.CENTER)

        # --- Frame for Buttons ---
        # Set background to empty string for transparency over the background image
        self.button_frame = tk.Frame(master, bg='') 
        self.button_frame.place(relx=0.5, rely=0.55, anchor=tk.CENTER)
        
        # 2. Buttons (Using your preferred Dark Blue/Red colors)
        BUTTON_COLOR = "#000A38" # Dark Blue
        
        self.start_button = tk.Button(self.button_frame, 
                                    text="1. START LIVE RECOGNITION (Add/Update)", 
                                    command=self.run_main_script,
                                    bg=BUTTON_COLOR, fg='white', 
                                    font=("Arial", 12, "bold"), 
                                    relief=tk.RAISED, borderwidth=4,
                                    activebackground='#000A38', 
                                    width=45, height=2)
        # --- FIX: Fill horizontal space to remove side margins ---
        self.start_button.pack(pady=12, fill=tk.X)

        self.view_button = tk.Button(self.button_frame, 
                                    text="2. VIEW DATABASE CONTENTS", 
                                    command=self.run_view_script,
                                    bg=BUTTON_COLOR, fg='white', 
                                    font=("Arial", 12, "bold"),
                                    relief=tk.RAISED, borderwidth=4,
                                    activebackground='#000A38',
                                    width=45, height=2)
        # --- FIX: Fill horizontal space to remove side margins ---
        self.view_button.pack(pady=12, fill=tk.X)
        
        self.delete_button = tk.Button(self.button_frame, 
                                       text="3. MANAGE / DELETE PEOPLE (Interactive Menu)", 
                                       command=self.run_delete_script,
                                       bg='#dc3545', fg='white', 
                                       font=("Arial", 12, "bold"),
                                       relief=tk.RAISED, borderwidth=4,
                                       activebackground='#ff4d4d',
                                       width=45, height=2)
        # --- FIX: Fill horizontal space to remove side margins ---
        self.delete_button.pack(pady=12, fill=tk.X)

        # 4. Quit Button
        self.quit_button = tk.Button(master, 
                                     text="QUIT APPLICATION", 
                                     command=master.quit,
                                     bg='#444444', fg='white',
                                     width=30, height=2)
        self.quit_button.place(relx=0.5, rely=0.9, anchor=tk.CENTER)
        
        # --- Bind Event for Dynamic Resizing of Background ---
        master.bind('<Configure>', self._resize_background)
        
    def _resize_background(self, event):
        """Called when the window size changes to scale the background image."""
        if self.background_label:
            self._load_image(event.width, event.height)

    def _load_image(self, width, height):
        """Helper to load and resize the image, used for initial load and resizing."""
        try:
            img = Image.open(BACKGROUND_IMAGE_PATH)
            
            # Resize image to current window dimensions
            img = img.resize((width, height), Image.Resampling.LANCZOS)
            self.tk_image = ImageTk.PhotoImage(img)
            
            # Update the label with the new image
            self.background_label.config(image=self.tk_image)
            self.background_label.image = self.tk_image 

        except Exception as e:
            # We skip the error printing here since the initial load failed.
            pass

    def _set_background(self, master):
        """Initial load of the background image."""
        if not os.path.exists(BACKGROUND_IMAGE_PATH):
            print(f"ERROR: Background image file not found at {BACKGROUND_IMAGE_PATH}. Using solid color.")
            master.configure(bg='#1c1c1c')
            return
        
        # Initial image load with current size
        try:
            self._load_image(master.winfo_width() or 700, master.winfo_height() or 550) 
            
            # Create and place the label
            label = tk.Label(master, image=self.tk_image)
            label.place(x=0, y=0, relwidth=1, relheight=1)
            
            # Store the label reference on self now that it has been successfully created
            self.background_label = label 

        except Exception as e:
            print(f"ERROR loading/resizing image: {e}. Using solid color.")
            master.configure(bg='#1c1c1c')
            return
            
    def _run_script(self, script_name):
        """Helper function to execute external Python scripts in a separate process."""
        if not os.path.exists(script_name):
            messagebox.showerror("File Error", f"Error: '{script_name}' not found. Check your project folder.")
            return

        try:
            subprocess.Popen([sys.executable, script_name], 
                             creationflags=subprocess.CREATE_NEW_CONSOLE)
            
        except Exception as e:
            messagebox.showerror("Runtime Error", f"Failed to run {script_name}: {e}")

    def run_main_script(self):
        """Runs the main facial recognition script."""
        messagebox.showinfo("Starting Recognition", "Launching main.py. The camera and console for enrollment inputs will open in new windows.")
        self._run_script(MAIN_SCRIPT)

    def run_view_script(self):
        """Runs the script to display database contents."""
        messagebox.showinfo("View Data", "Launching view_data.py. Check the new console window for the database contents.")
        self._run_script(VIEW_SCRIPT)

    def run_delete_script(self):
        """Runs the interactive deletion script."""
        messagebox.showinfo("Manage People", "Launching deletion menu. Use the new console window for interaction.")
        self._run_script(DELETE_SCRIPT)

# --- Start the App ---
if __name__ == '__main__':
    if os.name == 'nt':
        subprocess.CREATE_NEW_CONSOLE = 0x00000010 

    root = tk.Tk()
    root.update_idletasks()
    root.minsize(700, 550) 
    
    app = FaceGuardProApp(root)
    root.mainloop()