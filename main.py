import cv2
import numpy as np
from ultralytics import YOLO
import os          
import csv         
import datetime    
import threading   
import requests    
import easyocr    

model = YOLO('yolov8n.pt')                 
helmet_model = YOLO('helmet_model.pt')     
seatbelt_model = YOLO('seatbelt_model.pt') 

video_path = "seatbelt_video_1.mp4"
cap = cv2.VideoCapture(video_path)

print("Loading OCR Engine...")
reader = easyocr.Reader(['en'], gpu=False) 
print("OCR Engine Loaded!")

fps = cap.get(cv2.CAP_PROP_FPS)
if fps == 0: fps = 30 

# Speed Trap Calibrations
LINE_1_Y = 300
LINE_2_Y = 500  
KNOWN_DISTANCE_METERS = 15.0  
SPEED_LIMIT = 60 

# Telegram API Config
TELEGRAM_TOKEN = ""
TELEGRAM_CHAT_ID = ""

def send_telegram_alert(photo_path, caption):
    try:
        url = f"https://api.telegram.org/bot{TELEGRAM_TOKEN}/sendPhoto"
        with open(photo_path, 'rb') as photo:
            files = {'photo': photo}
            data = {'chat_id': TELEGRAM_CHAT_ID, 'caption': caption}
            requests.post(url, files=files, data=data)
    except Exception as e:
        print(f"Telegram alert failed: {e}")

# ==========================================
# 2. STATE MEMORY & DATABASE
# ==========================================
entry_frames = {}     
calculated_speeds = {} 
logged_violations = set()
logged_helmet_violations = set() 
logged_seatbelt_violations = set() 
logged_overload_violations = set() # NEW: Memory for overloading

start_y_coords = {}
wrong_way_violators = set()
frame_count = 0

os.makedirs("violations_evidence", exist_ok=True)

if not os.path.exists("violation_log.csv"):
    with open("violation_log.csv", mode="w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["Timestamp", "Vehicle_ID", "Violation_Type", "Value", "License_Plate", "Photo_File"])

LANE_DIVIDER_X = 640 

# ==========================================
# 3. MAIN INFERENCE LOOP
# ==========================================
while cap.isOpened():
    success, frame = cap.read()
    if not success:
        break
        
    frame_count += 1
    frame_height, frame_width = frame.shape[:2]
    LANE_DIVIDER_X = int(frame_width / 2) 

    # Base YOLO Tracking
    results = model.track(frame, persist=True, stream=True)
    
    for r in results:
        annotated_frame = r.plot()
        
        if r.boxes is not None and r.boxes.id is not None:
            boxes = r.boxes.xyxy.cpu().tolist()
            track_ids = r.boxes.id.int().cpu().tolist()
            class_ids = r.boxes.cls.int().cpu().tolist() 
            
            for box, track_id, class_id in zip(boxes, track_ids, class_ids):
                x1, y1, x2, y2 = map(int, box)
                cx = int((x1 + x2) / 2)
                cy = int((y1 + y2) / 2)
                
                cv2.circle(annotated_frame, (cx, cy), 5, (255, 0, 0), -1)

                # --------------------------------------------------------
                # A. HELMET DETECTION (Motorcycles Only - Class ID 3)
                # --------------------------------------------------------
                if class_id in [0, 3] and track_id not in logged_helmet_violations:
                    if y2 > y1 and x2 > x1:
                        bike_crop = frame[max(0, y1):max(0, y2), max(0, x1):max(0, x2)]
                        
                        if bike_crop.size > 0:
                            h_results = helmet_model.predict(bike_crop, verbose=False, conf=0.50)
                            
                            no_helmet_detected = False
                            for hr in h_results:
                                if hr.boxes:
                                    for h_cls in hr.boxes.cls:
                                        class_name = hr.names[int(h_cls)].lower()
                                        if "without" in class_name and "helmet" in class_name:
                                            no_helmet_detected = True
                                            break
                            
                            if no_helmet_detected:
                                logged_helmet_violations.add(track_id)
                                
                                now = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                                photo_path = f"violations_evidence/nohelmet_id{track_id}.jpg"
                                cv2.imwrite(photo_path, bike_crop) 
                                
                                plate_text = "UNREADABLE"
                                ocr_results = reader.readtext(bike_crop, detail=0)
                                for text in ocr_results:
                                    clean_text = ''.join(e for e in text if e.isalnum()).upper()
                                    if len(clean_text) >= 4:
                                        plate_text = clean_text
                                        break
                                
                                with open("violation_log.csv", mode="a", newline="") as file:
                                    writer = csv.writer(file)
                                    writer.writerow([now, track_id, "No Helmet", "N/A", plate_text, photo_path])
                                    print(f"⚠️ NO HELMET: ID {track_id} | Plate: {plate_text}")
                                
                                caption = f"⚠️ NO HELMET VIOLATION ⚠️\nVehicle ID: {track_id}\nPlate: {plate_text}"
                                threading.Thread(target=send_telegram_alert, args=(photo_path, caption)).start()
                                
                                cv2.putText(annotated_frame, "NO HELMET", (cx - 40, cy - 60), 
                                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 165, 255), 2)

                # --------------------------------------------------------
                # A.2 OVERLOADING DETECTION (Spatial Logic via Centroid Clustering)
                # --------------------------------------------------------
                # Only check if it's explicitly a motorcycle (Class 3)
                if class_id == 3 and track_id not in logged_overload_violations:
                    riders_on_bike = 0
                    
                    # Scan every box in the frame to find 'Person' classes (0)
                    for other_box, other_class_id in zip(boxes, class_ids):
                        if other_class_id == 0: 
                            ox1, oy1, ox2, oy2 = map(int, other_box)
                            
                            # Find the center of the person
                            person_cx = int((ox1 + ox2) / 2)
                            person_cy = int((oy1 + oy2) / 2)
                            
                            # Add a 10px buffer to the motorcycle box for flexibility
                            buffer = 10
                            if (x1 - buffer) <= person_cx <= (x2 + buffer) and (y1 - buffer) <= person_cy <= (y2 + buffer):
                                riders_on_bike += 1
                    
                    # If 3 or more people share the same motorcycle bounding box
                    if riders_on_bike >= 3:
                        logged_overload_violations.add(track_id)
                        
                        now = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                        photo_path = f"violations_evidence/overload_id{track_id}.jpg"
                        
                        bike_crop = frame[max(0, y1):max(0, y2), max(0, x1):max(0, x2)]
                        if bike_crop.size > 0:
                            cv2.imwrite(photo_path, bike_crop) 
                        
                        plate_text = "UNREADABLE"
                        ocr_results = reader.readtext(bike_crop, detail=0)
                        for text in ocr_results:
                            clean_text = ''.join(e for e in text if e.isalnum()).upper()
                            if len(clean_text) >= 4:
                                plate_text = clean_text
                                break
                        
                        with open("violation_log.csv", mode="a", newline="") as file:
                            writer = csv.writer(file)
                            # Using the 'Value' column to store the rider count
                            writer.writerow([now, track_id, "Overloading", f"{riders_on_bike} Riders", plate_text, photo_path])
                            print(f"⚠️ OVERLOADING: ID {track_id} | Riders: {riders_on_bike} | Plate: {plate_text}")
                        
                        caption = f"⚠️ OVERLOADING VIOLATION ⚠️\nVehicle ID: {track_id}\nRiders Detected: {riders_on_bike}\nPlate: {plate_text}"
                        threading.Thread(target=send_telegram_alert, args=(photo_path, caption)).start()
                        
                        cv2.putText(annotated_frame, f"OVERLOADED ({riders_on_bike})", (cx - 60, cy - 80), 
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)

                # --------------------------------------------------------
                # B. SEATBELT DETECTION (Cars/Trucks Only - Class IDs 2, 7)
                # --------------------------------------------------------
                if class_id in [2, 7] and track_id not in logged_seatbelt_violations:
                    if y2 > y1 and x2 > x1:
                        car_crop = frame[max(0, y1):max(0, y2), max(0, x1):max(0, x2)]
                        
                        if car_crop.size > 0:
                            crop_h, crop_w = car_crop.shape[:2]
                            windshield_crop = car_crop[0:int(crop_h * 0.55), 0:crop_w]
                            
                            if windshield_crop.size > 0:
                                s_results = seatbelt_model.predict(windshield_crop, verbose=False, conf=0.50)
                                
                                no_belt_detected = False
                                for sr in s_results:
                                    if sr.boxes:
                                        for s_cls in sr.boxes.cls:
                                            class_name = sr.names[int(s_cls)].lower()
                                            if "no" in class_name or "without" in class_name or "unbelt" in class_name:
                                                no_belt_detected = True
                                                break
                                
                                if no_belt_detected:
                                    logged_seatbelt_violations.add(track_id)
                                    
                                    now = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                                    photo_path = f"violations_evidence/noseatbelt_id{track_id}.jpg"
                                    
                                    cv2.imwrite(photo_path, car_crop) 
                                    
                                    plate_text = "UNREADABLE"
                                    ocr_results = reader.readtext(car_crop, detail=0)
                                    for text in ocr_results:
                                        clean_text = ''.join(e for e in text if e.isalnum()).upper()
                                        if len(clean_text) >= 4:
                                            plate_text = clean_text
                                            break
                                    
                                    with open("violation_log.csv", mode="a", newline="") as file:
                                        writer = csv.writer(file)
                                        writer.writerow([now, track_id, "No Seatbelt", "N/A", plate_text, photo_path])
                                        print(f"⚠️ NO SEATBELT: ID {track_id} | Plate: {plate_text}")
                                    
                                    caption = f"⚠️ NO SEATBELT VIOLATION ⚠️\nVehicle ID: {track_id}\nPlate: {plate_text}"
                                    threading.Thread(target=send_telegram_alert, args=(photo_path, caption)).start()
                                    
                                    cv2.putText(annotated_frame, "NO SEATBELT", (cx - 50, cy - 60), 
                                                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 2)

                # --------------------------------------------------------
                # C. WRONG-WAY DETECTION (Flipped Logic)
                # --------------------------------------------------------
                if track_id not in start_y_coords:
                    start_y_coords[track_id] = cy
                    
                if abs(cy - start_y_coords[track_id]) > 40:
                    delta_y = cy - start_y_coords[track_id]
                    is_wrong_way = False
                    
                    if cx < LANE_DIVIDER_X:
                        if delta_y > 0: 
                            is_wrong_way = True
                    else:
                        if delta_y < 0: 
                            is_wrong_way = True

                    if is_wrong_way and track_id not in wrong_way_violators:
                        wrong_way_violators.add(track_id)
                        logged_violations.add(track_id) 
                        
                        now = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                        car_crop = frame[max(0, y1):max(0, y2), max(0, x1):max(0, x2)]
                        photo_path = f"violations_evidence/wrongway_id{track_id}.jpg"
                        plate_text = "UNREADABLE"
                        
                        if car_crop.size > 0:
                            cv2.imwrite(photo_path, car_crop)
                            ocr_results = reader.readtext(car_crop, detail=0)
                            for text in ocr_results:
                                clean_text = ''.join(e for e in text if e.isalnum()).upper()
                                if len(clean_text) >= 4:
                                    plate_text = clean_text
                                    break
                        
                        with open("violation_log.csv", mode="a", newline="") as file:
                            writer = csv.writer(file)
                            writer.writerow([now, track_id, "Wrong Way", "N/A", plate_text, photo_path])
                            print(f"⚠️ WRONG WAY: ID {track_id} | Plate: {plate_text}")
                        
                        caption = f"⚠️ WRONG-WAY VIOLATION ⚠️\nVehicle ID: {track_id}\nPlate: {plate_text}"
                        threading.Thread(target=send_telegram_alert, args=(photo_path, caption)).start()
                
                if track_id in wrong_way_violators:
                     cv2.putText(annotated_frame, "WRONG WAY", (cx - 40, cy - 40), 
                                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)

                # --------------------------------------------------------
                # D. BIDIRECTIONAL SPEED TRAP
                # --------------------------------------------------------
                if cx < LANE_DIVIDER_X:
                    if cy < LINE_2_Y and track_id not in entry_frames:
                        if start_y_coords.get(track_id, cy) > LINE_2_Y:
                            entry_frames[track_id] = frame_count
                    if cy < LINE_1_Y and track_id in entry_frames and track_id not in calculated_speeds:
                        frames_elapsed = frame_count - entry_frames[track_id]
                        time_seconds = frames_elapsed / fps
                        if time_seconds > 0: 
                            speed_mps = KNOWN_DISTANCE_METERS / time_seconds
                            speed_kmh = speed_mps * 3.6
                            calculated_speeds[track_id] = int(speed_kmh)
                else:
                    if cy > LINE_1_Y and track_id not in entry_frames:
                        if start_y_coords.get(track_id, cy) < LINE_1_Y:
                            entry_frames[track_id] = frame_count
                    if cy > LINE_2_Y and track_id in entry_frames and track_id not in calculated_speeds:
                        frames_elapsed = frame_count - entry_frames[track_id]
                        time_seconds = frames_elapsed / fps
                        if time_seconds > 0: 
                            speed_mps = KNOWN_DISTANCE_METERS / time_seconds
                            speed_kmh = speed_mps * 3.6
                            calculated_speeds[track_id] = int(speed_kmh)
                
                if track_id in calculated_speeds and track_id not in wrong_way_violators:
                    speed = calculated_speeds[track_id]
                    if speed > SPEED_LIMIT:
                        color = (0, 0, 255) 
                        if track_id not in logged_violations:
                            logged_violations.add(track_id)
                            
                            now = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                            car_crop = frame[max(0, y1):max(0, y2), max(0, x1):max(0, x2)]
                            photo_path = f"violations_evidence/speeder_id{track_id}.jpg"
                            plate_text = "UNREADABLE" 
                            
                            if car_crop.size > 0: 
                                cv2.imwrite(photo_path, car_crop)
                                ocr_results = reader.readtext(car_crop, detail=0) 
                                for text in ocr_results:
                                    clean_text = ''.join(e for e in text if e.isalnum()).upper()
                                    if len(clean_text) >= 4:
                                        plate_text = clean_text
                                        break
                            
                            with open("violation_log.csv", mode="a", newline="") as file:
                                writer = csv.writer(file)
                                writer.writerow([now, track_id, "Speeding", f"{speed} km/h", plate_text, photo_path])
                                print(f"🚨 SPEEDING: ID {track_id} | Speed: {speed} km/h | Plate: {plate_text}")
                            
                            caption = f"🚨 SPEEDING VIOLATION 🚨\nVehicle ID: {track_id}\nSpeed: {speed} km/h\nPlate: {plate_text}"
                            threading.Thread(target=send_telegram_alert, args=(photo_path, caption)).start()
                    else:
                        color = (0, 255, 0) 
                    
                    cv2.putText(annotated_frame, f"{speed} km/h", (cx, cy - 20), 
                                cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)

    # --------------------------------------------------------
    # E. RENDER UI ELEMENTS
    # --------------------------------------------------------
    cv2.line(annotated_frame, (0, LINE_1_Y), (frame_width, LINE_1_Y), (0, 255, 255), 2) 
    cv2.line(annotated_frame, (0, LINE_2_Y), (frame_width, LINE_2_Y), (0, 0, 255), 2)   
    
    for i in range(0, frame_height, 40):
        cv2.line(annotated_frame, (LANE_DIVIDER_X, i), (LANE_DIVIDER_X, i + 20), (255, 255, 255), 2)

    cv2.imshow("Smart Traffic Monitor - Multi-Violation", annotated_frame)
    
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()