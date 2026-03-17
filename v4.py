import cv2
import pyzed.sl as sl
import torch
import numpy as np
import serial
import time
import math
from ultralytics import YOLO

# --- 1. SYSTEM INITIALIZATION ---

try:
        ser = serial.Serial('COM', 115200, timeout=1)
        time.sleep(2) 
        print("Serial initialized.")
except Exception as e:
        print(f"Serial Error: {e}")
        ser = None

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


def send_command(cmd):
    if ser:
        ser.write(f"{cmd}\n".encode())
        print(f"Sent: {cmd}")

# --- 2. MAIN PERCEPTION LOOP ---
# --- CONTROL PARAMETERS ---

CONTROL_DELAY = 0.2
STOP_DISTANCE = 0.5
ANGLE_THRESHOLD = 10
last_command_time = 0
try:
    while True:

        if zed.grab(runtime_params) == sl.ERROR_CODE.SUCCESS:

            zed.retrieve_image(image_zed, sl.VIEW.LEFT)
            zed.retrieve_measure(point_cloud, sl.MEASURE.XYZRGBA)

            frame = image_zed.get_data()
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGRA2BGR)

            results = model(frame_rgb, conf=CONF_THRESHOLD, verbose=False)

            target_found = False

            for r in results:
                boxes = r.boxes

                for box in boxes:

                    x1, y1, x2, y2 = box.xyxy[0].tolist()
                    cx = int((x1 + x2) / 2)
                    cy = int((y1 + y2) / 2)

                    # Draw bounding box
                    cv2.rectangle(frame_rgb,(int(x1),int(y1)),(int(x2),int(y2)),(0,255,0),2)

                    # Draw center point
                    cv2.circle(frame_rgb,(cx,cy),5,(0,0,255),-1)

                    err, point_cloud_value = point_cloud.get_value(cx, cy)

                    if err == sl.ERROR_CODE.SUCCESS and not np.isnan(point_cloud_value[2]):

                        x_coord = point_cloud_value[0]
                        z_coord = point_cloud_value[2]

                        angle_rad = math.atan2(x_coord, z_coord)
                        angle_deg = math.degrees(angle_rad)

                        distance = math.sqrt(x_coord**2 + z_coord**2)

                        print(f"Target: {angle_deg:.2f}° | {distance:.2f}m")

                        label = f"{angle_deg:.1f}° | {distance:.2f}m"

                        cv2.putText(frame_rgb,label,
                                    (int(x1),int(y1)-10),
                                    cv2.FONT_HERSHEY_SIMPLEX,
                                    0.6,(0,255,0),2)

                        target_found = True

                        # --- CONTROLING LOGIC ---

                        current_time = time.time()

                        if current_time - last_command_time > CONTROL_DELAY:

                            if distance < STOP_DISTANCE:
                                send_command("0")  # STOP

                            elif abs(angle_deg) > ANGLE_THRESHOLD:

                                if angle_deg > 0:
                                    send_command("7")  # RIGHT
                                else:
                                    send_command("8")  # LEFT

                            else:
                                send_command("1")  # FORWARD

                            last_command_time = current_time

                        break

                if target_found:
                    break

            if not target_found:
                send_command("0")  # STOP if no target

            cv2.imshow("ZED Vision", frame_rgb)

            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

finally:
    zed.close()
    cv2.destroyAllWindows()