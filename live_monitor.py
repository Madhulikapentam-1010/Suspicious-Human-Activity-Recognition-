import cv2
import time
import os
import winsound
from ultralytics import YOLO
from deepface import DeepFace

# --- 1. SETUP ---
model = YOLO('best.pt')
cap = cv2.VideoCapture(0) # 0 for Live Webcam
last_alert_time = 0
alert_lock_until = 0  
frame_count = 0  
behavior_text = "BEHAVIOR: SCANNING..."
behavior_color = (255, 255, 255)

# Create folder for saving evidence
today = time.strftime("%Y-%m-%d")
save_path = f'evidence_captures/{today}'
if not os.path.exists(save_path):
    os.makedirs(save_path)

print("System Initialized. Active Monitoring for Suspicious Behavior & Actions...")

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    frame_count += 1
    frame = cv2.resize(frame, (1280, 720))
    display_frame = frame.copy()
    
    # --- 2. BEHAVIORAL ANALYSIS (Emotion/Stress Mapping) ---
    if frame_count % 12 == 0: 
        try:
            results_face = DeepFace.analyze(frame, actions=['emotion'], enforce_detection=False)
            emotion = results_face[0]['dominant_emotion']
            
            # Map specific emotions to 'Suspicious' state
            if emotion in ['fear', 'angry', 'sad', 'surprise']:
                behavior_text = f"BEHAVIOR: SUSPICIOUS ({emotion.upper()})"
                behavior_color = (0, 0, 255) # Red text
                # Behavior stress can also trigger the alert border
                alert_lock_until = time.time() + 2 
            else:
                behavior_text = "BEHAVIOR: NORMAL"
                behavior_color = (0, 255, 0) # Green text
        except:
            pass 

    # --- 3. YOLO DETECTION (Action Recognition) ---
    results = model(frame, conf=0.15, verbose=False)
    
    for r in results:
        for box in r.boxes:
            # Change to 0 if your suspicious class ID is 0
            if int(box.cls[0]) == 1: 
                alert_lock_until = time.time() + 5 # Lock alert UI for 5 seconds
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                # Draw Red Box on the person
                cv2.rectangle(display_frame, (x1, y1), (x2, y2), (0, 0, 255), 4)

    # --- 4. UI STATE LOGIC (The Borders) ---
    if time.time() < alert_lock_until:
        # RED ALERT STATE
        header_color = (0, 0, 255)
        border_color = (0, 0, 255)
        border_thickness = 25 # Extra thick for impact
        status_text = "!!! SECURITY THREAT DETECTED !!!"
        
        # Trigger Beep & Save Snapshot
        if time.time() - last_alert_time > 2:
            winsound.Beep(2000, 500)
            timestamp = time.strftime("%H%M%S")
            cv2.imwrite(f"{save_path}/alert_{timestamp}.jpg", display_frame)
            last_alert_time = time.time()
    else:
        # GREEN SECURE STATE
        header_color = (45, 45, 45) # Dark professional grey
        border_color = (0, 255, 0)
        border_thickness = 8
        status_text = "LIVE FEED: SECURE (MONITORING)"

    # --- 5. DRAW DASHBOARD (As per your Screenshot) ---
    # Draw Main Outer Border
    cv2.rectangle(display_frame, (0, 0), (1280, 720), border_color, border_thickness)
    
    # Draw Top Header Banner
    cv2.rectangle(display_frame, (0, 0), (1280, 90), header_color, -1)
    
    # Main Status (Top Left)
    cv2.putText(display_frame, status_text, (30, 60), 
                cv2.FONT_HERSHEY_TRIPLEX, 1.2, (255, 255, 255), 2)
    
    # Behavioral Info (Sub-Header)
    cv2.putText(display_frame, behavior_text, (35, 130), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, behavior_color, 2)

    # Clock (Top Right)
    cv2.putText(display_frame, time.strftime("%H:%M:%S"), (1080, 60), 
                cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2)
    
    # Blinking REC dot
    if int(time.time()) % 2 == 0:
        cv2.circle(display_frame, (1240, 125), 10, (0, 0, 255), -1)
        cv2.putText(display_frame, "REC", (1180, 132), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 1)

    # --- 6. DISPLAY ---
    cv2.imshow("Madhu's AI Surveillance System", display_frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()