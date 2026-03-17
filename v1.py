import serial
import time
from ultralytics import YOLO
import cv2
import numpy as np

#TASK 1:
# 1. INITIALIZATION & HANDSHAKE

try:
    # Connects to your ESP32 on COM11
    esp32 = serial.Serial("COM11", 115200, timeout=1)
    time.sleep(2) # Stabilize connection
except:
    esp32 = None
    print("[MOCK MODE] ESP32 not detected. Printing to console.")

def send(cmd):
    """Sends a specific command flag to the bot."""
    if esp32:
        esp32.write((cmd + "\n").encode())
    else:
        print(f"[MOCK SERIAL] {cmd}")
# 2. LOCOMOTION EXECUTION
def run_maneuver():
    """Executes the forward-then-left sequence with explicit stopping."""
    
    # STEP 1: MOVE FORWARD
    print("Action: Moving Forward...")
    send("1") 
    delayy(timeout=3.0) 
    send("0") # Force stop to kill forward inertia
    time.sleep(0.2) # Let the bot settle

    # STEP 2: TURN LEFT
    print("Action: Turning Left...")
    send("6") 
    delayy(timeout=4.0) 
    
    # STEP 3: LOCK POSITION
    print("Action: Sending Stop Command...")
    send("0") # Ensures the bot is perfectly still for the camera
    
    print("Success: Maneuver Completed. Bot is ready for Manhattan alignment.")02

if __name__ == "__main__":
    run_maneuver()
