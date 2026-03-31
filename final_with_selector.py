import cv2
import time
import os
import csv
import winsound
from ultralytics import YOLO
from tkinter import Tk, filedialog

# --- 1. SETUP ---
if not os.path.exists('evidence_captures'):
    os.makedirs('evidence_captures')

log_filename = "security_audit_log.csv"

root = Tk()
root.withdraw()
video_path = filedialog.askopenfilename(title="Select Video")

if not video_path:
    print("No file selected. Exiting...")
    exit()

# --- 2. LOAD MODEL ---
model = YOLO('best.pt')
cap = cv2.VideoCapture(video_path)
last_alert_time = 0

# This is the most important part - look at this in your terminal!
print("-" * 30)
print("CLASS NAMES IN YOUR MODEL:", model.names)
print("-" * 30)

while cap.isOpened():
    ret, frame = cap.read()
    if not ret: break

    # Lower confidence to 0.15 to make sure we see EVERYTHING
    results = model(frame, conf=0.15, verbose=False)
    annotated_frame = frame.copy()

    for r in results:
        for box in r.boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            conf = box.conf[0]
            label_id = int(box.cls[0])
            label_name = model.names[label_id].upper()

            # DEBUG: This prints the ID of what the AI is seeing right now
            # If your suspicious video is running and this says "0", then 0 is suspicious.
            # If it says "1", then 1 is suspicious.
            print(f"AI sees Class ID: {label_id} ({label_name})")

            # --- 3. THE SMART LOGIC FIX ---
            # This checks for the word "SUSPICIOUS" or "FIGHT" regardless of the ID number.
            if "SUSPICIOUS" in label_name or "FIGHT" in label_name or label_id == 1:
                color, text = (0, 0, 255), f"ALERT: SUSPICIOUS ACTIVITY"
                
                if time.time() - last_alert_time > 3:
                    winsound.Beep(1000, 500)
                    timestamp = time.strftime("%Y%m%d-%H%M%S")
                    cv2.imwrite(f"evidence_captures/alert_{timestamp}.jpg", annotated_frame)
                    
                    with open(log_filename, mode='a', newline='') as f:
                        writer = csv.writer(f)
                        writer.writerow([timestamp, label_name, f"{conf:.2f}"])
                    last_alert_time = time.time()
            else:
                color, text = (0, 255, 0), "STATUS: NORMAL"

            cv2.rectangle(annotated_frame, (x1, y1), (x2, y2), color, 3)
            cv2.putText(annotated_frame, text, (x1, y1 - 10), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)

    cv2.imshow("SuspectSense AI - Audit Mode", annotated_frame)
    if cv2.waitKey(1) & 0xFF == ord('q'): break

cap.release()
cv2.destroyAllWindows()