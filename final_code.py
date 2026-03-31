import cv2
from ultralytics import YOLO
import winsound
import time
import sys

# 1. Load AI Model
model = YOLO('best.pt')

# 2. Open Video
cap = cv2.VideoCapture('myvideo.mp4')
last_alert_time = 0

# Fixed Window Size
WINDOW_WIDTH = 800
WINDOW_HEIGHT = 600

window_name = "Suspicious Activity Recognition"
cv2.namedWindow(window_name)

while cap.isOpened():
    success, frame = cap.read()
    
    if not success: 
        break

    results = model(frame, conf=0.5, verbose=False)
    display_frame = cv2.resize(frame, (WINDOW_WIDTH, WINDOW_HEIGHT))

    for r in results:
        for box in r.boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            label_name = model.names[int(box.cls[0])]

            # Zoom Calculation
            h, w, _ = frame.shape
            cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
            crop_size = max(x2 - x1, y2 - y1) + 150
            
            x_start, y_start = max(0, cx - crop_size // 2), max(0, cy - crop_size // 2)
            x_end, y_end = min(w, x_start + crop_size), min(h, y_start + crop_size)

            crop = frame[y_start:y_end, x_start:x_end]
            display_frame = cv2.resize(crop, (WINDOW_WIDTH, WINDOW_HEIGHT))

            # Alert Logic (Fighting, Robbery, Loitering)
            suspicious_list = ['fighting', 'robbery', 'loitering', 'abnormal']
            if label_name.lower() in suspicious_list:
                color, text = (0, 0, 255), f"ALERT: {label_name.upper()}"
                if time.time() - last_alert_time > 5:
                    winsound.Beep(1000, 5000) # 5-second beep
                    last_alert_time = time.time()
            else:
                color, text = (0, 255, 0), "STATUS: NORMAL"

            cv2.rectangle(display_frame, (10, 10), (WINDOW_WIDTH-10, WINDOW_HEIGHT-10), color, 4)
            cv2.putText(display_frame, text, (30, 50), cv2.FONT_HERSHEY_DUPLEX, 1.0, color, 2)

    # 3. Check if the window was closed or 'q' was pressed
    cv2.imshow(window_name, display_frame)
    
    # getWindowProperty returns -1 if the "X" button is clicked
    if cv2.waitKey(1) & 0xFF == ord('q') or cv2.getWindowProperty(window_name, cv2.WND_PROP_VISIBLE) < 1:
        print("System closed by user.")
        break

# Final Cleanup
cap.release()
cv2.destroyAllWindows()
sys.exit() # Completely stops the Python process