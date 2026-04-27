import cv2
from ultralytics import YOLO
import os          # For creating folders
import csv         # For our database
import datetime    # For timestamps
import threading   # To prevent video lag
import requests    # To talk to Telegram
import easyocr     # NEW: For License Plate Recognition

# 1. Load Model, Video, and OCR
model = YOLO('yolov8n.pt') 
video_path = 0
cap = cv2.VideoCapture(video_path)

print("Loading OCR Engine...")
reader = easyocr.Reader(['en'], gpu=False) # GPU=False ensures it runs smoothly on your CPU
print("OCR Engine Loaded!")

fps = cap.get(cv2.CAP_PROP_FPS)
if fps == 0: fps = 30 

# Speed Trap Configuration
LINE_1_Y = 300
LINE_2_Y = 500  
KNOWN_DISTANCE_METERS = 15.0  
SPEED_LIMIT = 60 

# --- TELEGRAM CONFIGURATION ---
TELEGRAM_TOKEN = "PASTE_YOUR_TOKEN_HERE"
TELEGRAM_CHAT_ID = "PASTE_YOUR_CHAT_ID_HERE"

# UPDATED: Now accepts the 'plate' parameter
def send_telegram_alert(photo_path, speed, track_id, plate):
    try:
        url = f"https://api.telegram.org/bot{TELEGRAM_TOKEN}/sendPhoto"
        caption = f"🚨 SPEEDING VIOLATION 🚨\nVehicle ID: {track_id}\nSpeed: {speed} km/h\nPlate: {plate}"
        with open(photo_path, 'rb') as photo:
            files = {'photo': photo}
            data = {'chat_id': TELEGRAM_CHAT_ID, 'caption': caption}
            requests.post(url, files=files, data=data)
    except Exception as e:
        print(f"Telegram alert failed: {e}")
# ------------------------------

# Memory Dictionaries
entry_frames = {}     
calculated_speeds = {} 
logged_violations = set() # Ensures we only log a car once

frame_count = 0

# --- DATABASE SETUP ---
# Create a folder for evidence photos if it doesn't exist
os.makedirs("violations_evidence", exist_ok=True)

# Create the CSV file and write the header row if it doesn't exist
if not os.path.exists("violation_log.csv"):
    with open("violation_log.csv", mode="w", newline="") as file:
        writer = csv.writer(file)
        # UPDATED: Added License_Plate column
        writer.writerow(["Timestamp", "Vehicle_ID", "Speed_kmh", "License_Plate", "Photo_File"])
# ----------------------

while cap.isOpened():
    success, frame = cap.read()
    if not success:
        break
        
    frame_count += 1

    # Pass the frame to YOLO for tracking
    results = model.track(frame, persist=True, stream=True)
    
    for r in results:
        annotated_frame = r.plot()
        
        if r.boxes is not None and r.boxes.id is not None:
            
            boxes = r.boxes.xyxy.cpu().tolist()
            track_ids = r.boxes.id.int().cpu().tolist()
            
            for box, track_id in zip(boxes, track_ids):
                
                # Bounding box coordinates and center point
                x1, y1, x2, y2 = map(int, box)
                cx = int((x1 + x2) / 2)
                cy = int((y1 + y2) / 2)
                
                cv2.circle(annotated_frame, (cx, cy), 5, (255, 0, 0), -1)
               
                # Check if car crosses Line 1
                if cy > LINE_1_Y and track_id not in entry_frames:
                    entry_frames[track_id] = frame_count
                
                # Check if car crosses Line 2
                if cy > LINE_2_Y and track_id in entry_frames and track_id not in calculated_speeds:
                    
                    frames_elapsed = frame_count - entry_frames[track_id]
                    time_seconds = frames_elapsed / fps
                    
                    if time_seconds > 0: 
                        speed_mps = KNOWN_DISTANCE_METERS / time_seconds
                        speed_kmh = speed_mps * 3.6
                        calculated_speeds[track_id] = int(speed_kmh)
                
                # --- VISUALS & LOGGING ---
                if track_id in calculated_speeds:
                    speed = calculated_speeds[track_id]
                    
                    if speed > SPEED_LIMIT:
                        color = (0, 0, 255) # Red for speeding
                        
                        # LOGGING LOGIC WITH OCR
                        if track_id not in logged_violations:
                            logged_violations.add(track_id)
                            
                            now = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                            car_crop = frame[max(0, y1):max(0, y2), max(0, x1):max(0, x2)]
                            photo_path = f"violations_evidence/speeder_id{track_id}.jpg"
                            
                            plate_text = "UNREADABLE" # Default if OCR fails
                            
                            if car_crop.size > 0: 
                                cv2.imwrite(photo_path, car_crop)
                                
                                # --- RUN OCR ON THE CROPPED CAR ---
                                ocr_results = reader.readtext(car_crop, detail=0) 
                                
                                # Filter: find the longest alphanumeric string (ignores logos/dirt)
                                for text in ocr_results:
                                    clean_text = ''.join(e for e in text if e.isalnum()).upper()
                                    if len(clean_text) >= 4:
                                        plate_text = clean_text
                                        break
                            
                            # Save to CSV Database with Plate Data
                            with open("violation_log.csv", mode="a", newline="") as file:
                                writer = csv.writer(file)
                                writer.writerow([now, track_id, speed, plate_text, photo_path])
                                print(f"🚨 VIOLATION: ID {track_id} | Speed: {speed} km/h | Plate: {plate_text}")
                            
                            # Fire off the Telegram Alert with the new plate info!
                            threading.Thread(target=send_telegram_alert, args=(photo_path, speed, track_id, plate_text)).start()
                    else:
                        color = (0, 255, 0) # Green for safe
                    
                    # Draw speed on screen
                    cv2.putText(annotated_frame, f"{speed} km/h", (cx, cy - 20), 
                                cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)

    # Draw the Speed Trap Lines
    cv2.line(annotated_frame, (0, LINE_1_Y), (2000, LINE_1_Y), (0, 255, 255), 2) 
    cv2.line(annotated_frame, (0, LINE_2_Y), (2000, LINE_2_Y), (0, 0, 255), 2)   

    cv2.imshow("Smart Traffic Monitor - Speed Trap", annotated_frame)
    
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()