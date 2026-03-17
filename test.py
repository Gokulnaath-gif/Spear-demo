import serial
import time

# --- SERIAL INITIALIZATION ---
try:
    esp32 = serial.Serial('COM3', 115200, timeout=1)   # Change COM3 if needed
    time.sleep(2)  # Allow ESP32 to reset
    print("ESP32 connected")
except:
    esp32 = None
    print("Running in MOCK mode")

# --- COMMAND FUNCTION ---
def send(cmd):
    if esp32:
        esp32.write((cmd + "\n").encode())
        print(f"Sent to Bot: {cmd}")
    else:
        print(f"[MOCK SERIAL] {cmd}")

# --- DELAY FUNCTION ---
def delay(t):
    time.sleep(t)

# --- MAIN PROGRAM ---
if __name__ == "__main__":

    # Move Forward
    send("1")
    delay(3)

    # Turn Right
    send("6")
    delay(4)

    # Stop
    send("0")
    delay(2)