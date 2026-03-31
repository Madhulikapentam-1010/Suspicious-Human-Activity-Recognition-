import cv2
import time
import os
import winsound
from ultralytics import YOLO

# --- 1. SETUP ---
model = YOLO('best.pt')
cap = cv2.VideoCapture(0) 
last_alert_time = 0
alert_lock_until = 0  # This is the "Lock-In" timer

# Create folder for saving evidence
today = time.strftime("%Y-%m-%d")
save_path = f'evidence_captures/{today}'
if not os.path.exists(save_path):
    os.makedirs(save_path)

print("System Initialized. High-Sensitivity Demo Mode Active.")

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.resize(frame, (1280, 720))
    display_frame = frame.copy()
    
    # 2. MAX SENSITIVITY (conf=0.05)
    # Extremely low threshold so it ignores glare and catches phone videos easily
    results = model(frame, conf=0.05, verbose=False)
    
    # 3. SCAN FOR SUSPICIOUS LABEL '1'
    for r in results:
        for box in r.boxes:
            # Check if detection is the suspicious class
            if int(box.cls[0]) == 1: 
                # TRIGGER LOCK: Stay Red for at least 6 seconds
                alert_lock_until = time.time() + 6 
                
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                cv2.rectangle(display_frame, (x1, y1), (x2, y2), (0, 0, 255), 4)

    # 4. DECIDE UI STATE
    # If we just saw a threat OR we are in the 6-second lock period
    if time.time() < alert_lock_until:
        header_color, border_color = (0, 0, 255), (0, 0, 255) # Red Alert
        status_text = "!!! SECURITY THREAT DETECTED !!!"
        
        # Audio Alert and Image Save
        if time.time() - last_alert_time > 2:
            winsound.Beep(2500, 500)
            timestamp = time.strftime("%H%M%S")
            # Save the frame as forensic evidence
            cv2.imwrite(f"{save_path}/threat_detected_{timestamp}.jpg", display_frame)
            last_alert_time = time.time()
    else:
        # Professional Dark Look
        header_color, border_color = (45, 45, 45), (0, 255, 0) # Green Secure
        status_text = "LIVE FEED: SECURE"

    # 5. DRAW THE DASHBOARD
    # Bold Screen Border
    cv2.rectangle(display_frame, (10, 10), (1270, 710), border_color, 15)
    # Top Header Banner
    cv2.rectangle(display_frame, (0, 0), (1280, 95), header_color, -1)
    
    cv2.putText(display_frame, status_text, (30, 65), 
                cv2.FONT_HERSHEY_TRIPLEX, 1.3, (255, 255, 255), 2)
    cv2.putText(display_frame, time.strftime("%H:%M:%S"), (1050, 65), 
                cv2.FONT_HERSHEY_SIMPLEX, 1.1, (255, 255, 255), 2)

    # Blinking Recording Dot
    if int(time.time()) % 2 == 0:
        cv2.circle(display_frame, (1240, 130), 10, (0, 0, 255), -1)
        cv2.putText(display_frame, "REC", (1170, 140), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)

    cv2.imshow("Smart Surveillance - Live Control Room", display_frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()