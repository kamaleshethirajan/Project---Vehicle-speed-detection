import cv2
import numpy as np
import time

# Load video
cap = cv2.VideoCapture('input_video.mp4')

# Background subtractor
fgbg = cv2.createBackgroundSubtractorMOG2()

# Variables
vehicle_count = 0
frame_rate = cap.get(cv2.CAP_PROP_FPS)
pixel_to_meter = 0.05  # adjust based on camera view

# Store previous positions
previous_positions = {}

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.resize(frame, (640, 480))

    fgmask = fgbg.apply(frame)

    # Remove noise
    kernel = np.ones((5,5), np.uint8)
    fgmask = cv2.morphologyEx(fgmask, cv2.MORPH_CLOSE, kernel)

    contours, _ = cv2.findContours(fgmask, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)

    current_positions = {}
    vehicle_id = 0

    for cnt in contours:
        area = cv2.contourArea(cnt)

        if area > 1500:
            x, y, w, h = cv2.boundingRect(cnt)

            cx = int(x + w/2)
            cy = int(y + h/2)

            current_positions[vehicle_id] = (cx, cy)

            # Draw box
            cv2.rectangle(frame, (x,y), (x+w,y+h), (0,255,0), 2)

            # Speed calculation
            if vehicle_id in previous_positions:
                prev_x, prev_y = previous_positions[vehicle_id]

                distance_pixels = np.sqrt((cx - prev_x)**2 + (cy - prev_y)**2)
                distance_meters = distance_pixels * pixel_to_meter

                speed = distance_meters * frame_rate * 3.6  # km/h

                cv2.putText(frame, f"{int(speed)} km/h", (x, y-10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,255,255), 2)

            vehicle_id += 1
            vehicle_count += 1

    previous_positions = current_positions

    # Display count
    cv2.putText(frame, f"Vehicles: {vehicle_count}", (10,30),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (255,0,0), 2)

    cv2.imshow("Vehicle Speed Detection", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()