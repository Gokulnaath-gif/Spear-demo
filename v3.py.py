import cv2
import pyzed.sl as sl
import torch
import numpy as np
import serial
import time
import math
from ultralytics import YOLO

# --- 1. SYSTEM INITIALIZATION ---

# Serial Setup (Adjust 'COM3' or '/dev/ttyUSB0' for your OS)
    # try:
    #     ser = serial.Serial('COM', 115200, timeout=1)
    #     time.sleep(2) 
    #     print("Serial initialized.")
    # except Exception as e:
    #     print(f"Serial Error: {e}")
    #     ser = None

# ZED Camera Setup
zed = sl.Camera()
init_params = sl.InitParameters()
init_params.camera_resolution = sl.RESOLUTION.HD720
init_params.depth_mode = sl.DEPTH_MODE.NEURAL_PLUS  # High precision
init_params.coordinate_units = sl.UNIT.METER  # Use meters

if zed.open(init_params) != sl.ERROR_CODE.SUCCESS:
    print("Failed to open ZED camera")
    exit()

runtime_params = sl.RuntimeParameters()
image_zed = sl.Mat()
depth_zed = sl.Mat()
point_cloud = sl.Mat()

# YOLO Setup
model = YOLO(r"C:\Users\Admin\OneDrive\Desktop\SPEAR\best.pt") # Ensure your .pt file is in the directory
CONF_THRESHOLD = 0.5


# def send_command(cmd):
#     if ser:
#         ser.write(f"{cmd}\n".encode())
#         print(f"Sent: {cmd}")

# --- 2. MAIN PERCEPTION LOOP ---

try:
    while True:
        if zed.grab(runtime_params) == sl.ERROR_CODE.SUCCESS:
            # Retrieve data
            zed.retrieve_image(image_zed, sl.VIEW.LEFT)
            zed.retrieve_measure(point_cloud, sl.MEASURE.XYZRGBA)
            
            # Convert ZED image to OpenCV format
            frame = image_zed.get_data()
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGRA2BGR)

            # 3. RUN YOLO DETECTION
            results = model(frame_rgb, conf=CONF_THRESHOLD, verbose=False)

        for r in results:
            boxes = r.boxes
            
            for box in boxes:
                # Extract coordinates and calculate center
                x1, y1, x2, y2 = box.xyxy[0].tolist()
                cx, cy = int((x1 + x2) / 2), int((y1 + y2) / 2)

                # Draw bounding box
                cv2.rectangle(frame_rgb, (int(x1), int(y1)), (int(x2), int(y2)), (0, 255, 0), 2)

                # Draw center point
                cv2.circle(frame_rgb, (cx, cy), 5, (0, 0, 255), -1)

                # Retrieve 3D data from point cloud
                err, point_cloud_value = point_cloud.get_value(cx, cy)

                # Check for valid numerical data
                if not np.isnan(point_cloud_value[0]) and not np.isinf(point_cloud_value[0]):
                    x_coord = point_cloud_value[0]
                    z_coord = point_cloud_value[2]

                    # Calculate angle and Euclidean distance
                    angle_rad = math.atan2(x_coord, z_coord)
                    angle_deg = math.degrees(angle_rad)
                    distance = math.sqrt(x_coord**2 + z_coord**2)

                    print(f"Target Found: {angle_deg:.2f}° at {distance:.2f}m")

                    # Annotate frame with data
                    label = f"{angle_deg:.1f}deg | {distance:.2f}m"
                    cv2.putText(
                        frame_rgb,
                        label,
                        (int(x1), int(y1) - 10),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.6,
                        (0, 255, 0),
                        2
                    )
    
                        # --- 6. NAVIGATION COMMAND GENERATION ---
                        # Step 1: Rotate
                    send_command(f"TURN {angle_deg:.2f}")
                    time.sleep(1) # Wait for rotation (adjust based on robot speed)
                        
                    # Step 2: Stop
                    send_command("STOP")
                    time.sleep(0.5)

                    # Step 3: Move Forward (Safety check: don't move if too close)
                    if distance > 0.3: 
                        send_command(f"MOVE {distance:.2f}")
                        # Approximate time to reach target or wait for ESP32 feedback
                        time.sleep(distance * 2) 
                    
                    # Step 4: Final Stop
                    send_command("STOP")
                    
                    # Break after first valid target to prevent command spam
                    break 

            # Optional: Display for debugging
            cv2.imshow("ZED Vision", frame_rgb)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

finally:
    zed.close()
    # if ser:
    #     ser.close()
    cv2.destroyAllWindows()