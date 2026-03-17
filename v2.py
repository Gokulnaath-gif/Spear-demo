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
try:
    ser = serial.Serial('COM3', 115200, timeout=1)
    time.sleep(2) 
    print("Serial initialized.")
except Exception as e:
    print(f"Serial Error: {e}")
    ser = None

# ZED Camera Setup
zed = sl.Camera()
init_params = sl.InitParameters()
init_params.camera_resolution = sl.RESOLUTION.HD720
init_params.depth_mode = sl.DEPTH_MODE.ULTRA  # High precision
init_params.coordinate_units = sl.UNIT.METER  # Use meters

if zed.open(init_params) != sl.ERROR_CODE.SUCCESS:
    print("Failed to open ZED camera")
    exit()

runtime_params = sl.RuntimeParameters()
image_zed = sl.Mat()
depth_zed = sl.Mat()
point_cloud = sl.Mat()

# YOLO Setup
model = YOLO("custom_model.pt") # Ensure your .pt file is in the directory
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
                    # Get Bounding Box
                    x1, y1, x2, y2 = box.xyxy[0].tolist()
                    cx, cy = int((x1 + x2) / 2), int((y1 + y2) / 2)

                    # 4. EXTRACT 3D COORDINATES
                    # Get the 3D point (X, Y, Z) at the center pixel
                    err, point_cloud_value = point_cloud.get_value(cx, cy)
                    
                    if not np.isnan(point_cloud_value[0]) and not np.isinf(point_cloud_value[0]):
                        x_coord = point_cloud_value[0] # Horizontal offset
                        z_coord = point_cloud_value[2] # Forward depth
                        
                        # --- 5. COMPUTE ORIENTATION & DISTANCE ---
                        # Angle in radians: theta = atan(X / Z)
                        angle_rad = math.atan2(x_coord, z_coord)
                        angle_deg = math.degrees(angle_rad)
                        
                        # Euclidean distance
                        distance = math.sqrt(x_coord**2 + z_coord**2)

                        print(f"Target Found: {angle_deg:.2f}° at {distance:.2f}m")

                        # # --- 6. NAVIGATION COMMAND GENERATION ---
                        # # Step 1: Rotate
                        # send_command(f"TURN {angle_deg:.2f}")
                        # time.sleep(1) # Wait for rotation (adjust based on robot speed)
                        
                        # # Step 2: Stop
                        # send_command("STOP")
                        # time.sleep(0.5)

                        # # Step 3: Move Forward (Safety check: don't move if too close)
                        # if distance > 0.3: 
                        #     send_command(f"MOVE {distance:.2f}")
                        #     # Approximate time to reach target or wait for ESP32 feedback
                        #     time.sleep(distance * 2) 
                        
                        # # Step 4: Final Stop
                        # send_command("STOP")
                        
                        # # Break after first valid target to prevent command spam
                        # break 

            # Optional: Display for debugging
            cv2.imshow("ZED Vision", frame_rgb)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

finally:
    zed.close()
    # if ser:
    #     ser.close()
    cv2.destroyAllWindows()