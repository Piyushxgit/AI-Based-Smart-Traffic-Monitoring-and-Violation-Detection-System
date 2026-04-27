# AI-Based Smart Traffic Monitoring and Violation Detection System

An automated, real-time traffic enforcement solution built with Python. This system leverages state-of-the-art computer vision models to track vehicles, calculate their speeds, detect speeding violations, recognize license plates, and immediately alert authorities while logging incidents to a central database. A real-time web dashboard provides a live command center to review violations and evidence.

## 🚦 Key Features

*   **Real-time Vehicle Tracking:** Uses the YOLOv8 object detection model to accurately detect and track vehicles.
*   **Speed Calculation:** Implements a virtual speed trap by measuring the time a vehicle takes to cross two predefined lines of a known distance.
*   **Automated Violation Detection:** Captures vehicles exceeding the configured speed limit (e.g., 60 km/h).
*   **License Plate Recognition (OCR):** Uses EasyOCR to extract alphanumeric characters from the captured vehicle image.
*   **Evidence Collection:** Automatically saves cropped snapshots of the violating vehicles.
*   **Instant Notifications:** Sends real-time alerts containing violation details and photographic evidence to a configured Telegram chat.
*   **Live Web Dashboard:** A Streamlit-based command center to view live metrics, the violation database, and recent evidence snapshots.

## 🛠️ Prerequisites

Ensure you have Python installed on your system. It is recommended to use a virtual environment.

You will need the following Python libraries:
*   `opencv-python`
*   `ultralytics` (for YOLOv8)
*   `easyocr`
*   `pandas`
*   `streamlit`
*   `requests`

You can install them via pip:
```bash
pip install opencv-python ultralytics easyocr pandas streamlit requests
```

## 🚀 Getting Started

### 1. Clone the Repository
Clone this repository to your local machine and navigate into the project directory.

### 2. Configuration
Before running the system, open `main.py` and configure the following parameters according to your needs:

*   **Video Source (`video_path`):** Set to `0` for a webcam, or provide the path to a video file (e.g., `"traffic.webm"` or `"traffic_fixed.mp4"`).
*   **Telegram Bot Integration:** To receive instant alerts, you must provide your Telegram bot credentials:
    *   `TELEGRAM_TOKEN = "PASTE_YOUR_TOKEN_HERE"`
    *   `TELEGRAM_CHAT_ID = "PASTE_YOUR_CHAT_ID_HERE"`
*   **Speed Trap Settings:** Adjust the virtual lines and distance based on your camera angle and real-world measurements:
    *   `LINE_1_Y` and `LINE_2_Y` (Y-coordinates of the virtual lines)
    *   `KNOWN_DISTANCE_METERS` (Real-world distance between the two lines in meters)
    *   `SPEED_LIMIT` (Maximum allowed speed in km/h)

### 3. Run the Core Engine
Start the main traffic monitoring script. This will open a window showing the live feed, tracking vehicles, and detecting violations.

```bash
python main.py
```
*(Press `q` to quit the video window)*

### 4. Run the Dashboard
In a separate terminal, launch the Streamlit command center to view the live database and evidence.

```bash
streamlit run dashboard.py
```

This will open a live dashboard in your web browser where you can monitor violations as they happen.

## 📁 Project Structure

*   `main.py`: The core engine for video processing, tracking, speed calculation, and OCR.
*   `dashboard.py`: The Streamlit web dashboard for viewing violation logs and evidence.
*   `violation_log.csv`: The database file where violations are logged automatically.
*   `violations_evidence/`: Directory where cropped snapshots of violating vehicles are saved.
*   `yolov8n.pt`: The pre-trained YOLOv8 model weights (automatically downloaded if not present).
