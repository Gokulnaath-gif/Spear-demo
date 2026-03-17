import cv2
import pyzed.sl as sl
import torch
import numpy as np
import serial
import time
import math
from ultralytics import YOLO

# --- 1. SYSTEM INITIALIZATION ---

# Constants for Tuning
CONTROL_DELAY = 0.4        # Time to wait for 'passive coasting' to settle
STOP_TARGET = 0.075        # 75mm final gap target
COAST_OFFSET = 0.05        # 50mm of expected sliding distance
X_DEADZONE = 0.04          # 4cm window to consider "Centered"
CONF_THRESHOLD = 0.5

try:
    # Update 'COM' to your actual port (e.g., '/dev/ttyACM0' for Jetson/Linux)
    ser = serial.Serial('COM11', 115200, timeout=1)
    time.sleep(2) 
    print("Serial initialized.")
except Exception as e:
    print(f"Serial Error: {e}")
    ser = None
 
# ZED Camera Setup
zed = sl.Camera()
init_params = sl.InitParameters()
init_params.camera_resolution = sl.RESOLUTION.HD720
init_params.depth_mode = sl.DEPTH_MODE.NEURAL  # High precision
init_params.coordinate_units = sl.UNIT.METER       # Use meters

if zed.open(init_params) != sl.ERROR_CODE.SUCCESS:
    print("Failed to open ZED camera")
    exit()

runtime_params = sl.RuntimeParameters()
image_zed = sl.Mat()
point_cloud = sl.Mat()

# YOLO Setup
# Use the absolute path to your exported YOLO11n engine or pt file
model = YOLO(r"C:\Users\Admin\OneDrive\Desktop\SPEAR\best.pt") 

def send_command(cmd):
    if ser:
        ser.write(f"{cmd}\n".encode())
        print(f"Sent: {cmd}")

# --- 2. MAIN PERCEPTION & CONTROL LOOP ---

last_command_time = 0

try:
    while True:
        if zed.grab(runtime_params) == sl.ERROR_CODE.SUCCESS:
            # Retrieve data from ZED
            zed.retrieve_image(image_zed, sl.VIEW.LEFT)
            zed.retrieve_measure(point_cloud, sl.MEASURE.XYZRGBA)

            frame = image_zed.get_data()
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGRA2BGR)

            # Run YOLO Inference
            results = model(frame_rgb, conf=CONF_THRESHOLD, verbose=False)

            target_found = False

            for r in results:
                for box in r.boxes:
                    # Get Bounding Box center
                    x1, y1, x2, y2 = box.xyxy[0].tolist()
                    cx = int((x1 + x2) / 2)
                    cy = int((y1 + y2) / 2)

                    # Retrieve 3D coordinates from Point Cloud
                    err, point_cloud_value = point_cloud.get_value(cx, cy)

                    if err == sl.ERROR_CODE.SUCCESS and not np.isnan(point_cloud_value[2]):
                        x_coord = point_cloud_value[0] # Left(-) / Right(+)
                        z_coord = point_cloud_value[2] # Forward Distance

                        # Calculate Angle and Euclidean Distance
                        angle_deg = math.degrees(math.atan2(x_coord, z_coord))
                        distance = math.sqrt(x_coord**2 + z_coord**2)

                        target_found = True

                        # --- CONTROL LOGIC ---
                        current_time = time.time()
                        if current_time - last_command_time > CONTROL_DELAY:
                            
                            # PRIORITY 1: Z-STOP (Distance check)
                            # Stop early to allow for the coasting glide
                            if z_coord <= (STOP_TARGET + COAST_OFFSET):
                                print(f"CRITICAL: Target Reached. Final Z: {z_coord:.3f}m. Coasting...")
                                send_command("0") 
                            

                            
                            # PRIORITY 2: X-ALIGNMENT (Track squaring)
                            # If X is outside the deadzone, pivot instead of driving forward
                            elif x_coord > X_DEADZONE:
                                print(f"ALIGN RIGHT: X={x_coord:.3f}m ({angle_deg:.1f}deg)")
                                send_command("7") # Right Pivot
                            
                            elif x_coord < -X_DEADZONE:
                                print(f"ALIGN LEFT: X={x_coord:.3f}m ({angle_deg:.1f}deg)")
                                send_command("6") # Left Pivot
                            
                            # PRIORITY 3: FORWARD DASH
                            else:
                                print(f"CENTERED: Moving Forward. Distance to target: {z_coord:.3f}m")
                                send_command("1") # Forward
                                if z_coord <= 0.5:
                                    print("Target Reached.")
                                    send_command("0") 
                                

                            last_command_time = current_time

                        # Visual Feedback on Frame
                        cv2.rectangle(frame_rgb, (int(x1), int(y1)), (int(x2), int(y2)), (0, 255, 0), 2)
                        label = f"X:{x_coord:.2f} Z:{z_coord:.2f}"
                        cv2.putText(frame_rgb, label, (int(x1), int(y1)-10), 
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
                        break # Process only the first detected target

            # Failsafe: Stop if object is lost
            if not target_found:
                send_command("0")

            # Display Output
            cv2.imshow("Robocon Brain - ZED + YOLO", frame_rgb)

            if cv2.waitKey(1) & 0xFF == ord('q'):
                send_command("0")
                break

finally:
    send_command("0")
    zed.close()
    cv2.destroyAllWindows()