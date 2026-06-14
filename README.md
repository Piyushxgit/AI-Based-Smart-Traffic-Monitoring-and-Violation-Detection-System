# AI-Based Smart Traffic Monitoring and Violation Detection System

An automated, real-time edge-AI traffic enforcement solution built with Python. This system leverages state-of-the-art computer vision models to track vehicles, calculate their speeds, detect speeding violations, recognize license plates, check for safety gear (helmets & seatbelts), identify wrong-way drivers, detect motorcycle overloading, and instantly alert authorities while logging incidents to a central database. A real-time web-based command center is provided to review violations and evidence.

---

## 🚦 Key Features & Violation Suite

This system features a multi-threaded pipeline capable of running concurrent detection heuristics and specialized deep learning models:

### 1. 🏎️ Bidirectional Speed Trap & Over-Speeding Detection
- Uses a virtual speed trap by tracking the exact frame time a vehicle enters and leaves two predefined horizontal lines (`LINE_1_Y` and `LINE_2_Y`).
- Handles vehicles in both directions separately using lane partition detection relative to a configurable lane divider.
- Automatically flags vehicles exceeding the defined `SPEED_LIMIT` (e.g., 60 km/h).

### 2. 🪖 No-Helmet Detection (Motorcycles)
- Identifies motorcycles in the feed (YOLO Class ID `3`).
- Automatically crops the motorcycle bounding box and runs a secondary specialized YOLO model (`helmet_model.pt`) to check if the rider is riding without a helmet.

### 3. 👥 Motorcycle Overloading Detection
- Leverages spatial centroid clustering logic.
- Scans person bounding boxes (`Class ID 0`) relative to motorcycle bounding boxes (`Class ID 3`).
- Flags a violation if three or more riders share the same motorcycle bounding box.

### 4. 🎽 No-Seatbelt Detection (Cars & Trucks)
- Detects four-wheelers (YOLO Class IDs `2` and `7`).
- Auto-crops the windshield area (upper 55% of the vehicle crop) to focus on the driver and front passenger.
- Runs a specialized YOLO model (`seatbelt_model.pt`) to detect seatbelt non-compliance.

### 5. 🛑 Wrong-Way Driving Detection
- Tracks vehicle trajectory vectors (start position vs. end position).
- Compares movement directions relative to the lane divider (`LANE_DIVIDER_X`).
- Flags vehicles traveling in the wrong direction on either side of the highway.

### 6. 📝 License Plate OCR
- Crops the violating vehicle's region of interest.
- Feeds the cropped image to the `EasyOCR` engine to read and extract alphanumeric characters.

### 7. 📲 Asynchronous Telegram Alerts
- Dispatches instantaneous notifications containing violation details, violation type, vehicle ID, speed/status, and license plate.
- Attaches the cropped violation photo as evidence.
- Executed inside dedicated threads to prevent frame drops in the main video processing loop.

### 8. 📊 Real-Time Web Dashboard
- A Streamlit command center presenting total violation counts, highest speed detected, and the latest offender ID.
- Displays a searchable violation database loaded from the central log file.
- Renders a live grid showing the latest cropped evidence snapshots.

---

## 📁 Project Structure

```
├── main.py                     # Core AI engine (detection, speed trap, OCR, tracking)
├── dashboard.py                # Streamlit web dashboard for command center monitoring
├── violation_log.csv           # Central database containing logs of all detected violations
├── violations_evidence/        # Directory containing cropped image evidence for each infraction
│   ├── speeder_id*.jpg
│   ├── wrongway_id*.jpg
│   ├── nohelmet_id*.jpg
│   ├── noseatbelt_id*.jpg
│   └── overload_id*.jpg
├── yolov8n.pt                  # Pre-trained YOLOv8 object detector (downloaded automatically)
├── helmet_model.pt             # Specialized YOLO model for helmet detection
├── seatbelt_model.pt           # Specialized YOLO model for seatbelt detection
└── [Test Videos]               # Pre-packaged videos for testing different infractions:
    ├── helmet_video.mp4 / helmet_video_2.mp4   # For helmet & overloading testing
    ├── seatbelt_video_1.mp4                    # For seatbelt testing
    └── traffic_01.mp4 / traffic_02.mp4 / traffic_fixed.mp4  # For speeding & wrong-way testing
```

---

## 🛠️ Installation & Prerequisites

It is highly recommended to run this project in a Python virtual environment.

### 1. Install Dependencies
Run the following command to install the required libraries:
```bash
pip install -r requirements.txt
```

Alternatively, you can install them individually:
```bash
pip install opencv-python ultralytics easyocr pandas streamlit requests numpy
```

---

## 🚀 Getting Started

### 1. Configuration (`main.py`)
Open `main.py` and adjust the configuration parameters:

```python
# Video Source Configuration
video_path = "seatbelt_video_1.mp4" # Path to target test video, or 0 for live webcam

# Speed Trap Calibrations (Adjust based on camera height/angle)
LINE_1_Y = 300
LINE_2_Y = 500  
KNOWN_DISTANCE_METERS = 15.0  
SPEED_LIMIT = 60 

# Telegram API Config (Provide your Bot details to get instant alerts)
TELEGRAM_TOKEN = "YOUR_TELEGRAM_BOT_TOKEN"
TELEGRAM_CHAT_ID = "YOUR_TELEGRAM_CHAT_ID"
```

### 2. Run the Traffic Monitor
Start the main processing script:
```bash
python main.py
```
*   The script downloads the standard `yolov8n.pt` weights on its first run if not present.
*   A window opens showing the live annotated feed.
*   Press **`q`** in the window to exit the video display.

### 3. Launch the Monitoring Dashboard
Run the Streamlit app in a separate terminal:
```bash
streamlit run dashboard.py
```
*   The command will spin up a local server and automatically open the dashboard in your web browser (usually at `http://localhost:8501`).
