import cv2
import mediapipe as mp
import serial
import time
import math
from collections import deque, Counter

# Mathematical Kinematics & Autonomous Trajectory Engine
# (Homogeneous DH Transforms, Closed-Form IK, Jacobian, Dynamics, Quintic Profiles)
try:
    from kinematics_engine import (
        ForwardKinematics, InverseKinematics,
        ManipulatorJacobian, ManipulatorDynamics, QuinticTrajectoryGenerator
    )
except ImportError:
    pass

# ==========================================================
# 1. ARDUINO SERIAL CONNECTION
# ==========================================================
SERIAL_PORT = 'COM4'      
BAUD_RATE = 115200

try:
    arduino = serial.Serial(port=SERIAL_PORT, baudrate=BAUD_RATE, timeout=0.1)
    time.sleep(2)  # Wait for Arduino auto-reset on connection
    print(f"Connected to Arduino on {SERIAL_PORT} safely!")
except Exception as e:
    print(f"Error connecting to Arduino on {SERIAL_PORT}: {e}")
    print("Check your COM port assignment or USB connection.")
    exit()

# ==========================================================
# 2. MEDIAPIPE INITIALIZATION
# ==========================================================
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(
    max_num_hands=1,
    min_detection_confidence=0.75,
    min_tracking_confidence=0.75
)
mp_draw = mp.solutions.drawing_utils

# ==========================================================
# 3. CONTROL TARGETS & SMOOTHING
# ==========================================================
# Resting servo positions
target3 = 90    # Base:  0 (Left), 90 (Center/Right)
target9 = 180   # Lift:  120 (Up), 180 (Down)
target10 = 90   # Grip:  70 (Open), 180 (Closed)

# Majority-vote filter for rock-solid stability (last 7 frames ~ 0.2s)
history_len = 7
gesture_history = deque(maxlen=history_len)
last_confirmed_fingers = -1
last_send_time = 0
SEND_INTERVAL = 0.05  # Transmit at max 20Hz to prevent serial buffer overflow

# Gesture action names for HUD
GESTURE_NAMES = {
    0: "GRIPPER: CLOSE (P10 -> 180)",
    1: "BASE: LEFT (P3 -> 0)",
    2: "BASE: CENTER/RIGHT (P3 -> 90)",
    3: "ARM: UP (P9 -> 120)",
    4: "ARM: DOWN (P9 -> 180)",
    5: "GRIPPER: OPEN (P10 -> 70)"
}

FINGER_NAMES = ['T', 'I', 'M', 'R', 'P']

# ==========================================================
# 4. HIGH-ACCURACY 3D FINGER DETECTION
# ==========================================================
def detect_fingers(lm, w, h):
    """
    Robust 3D coordinate-frame invariant finger detection:
    - 4 Fingers (Index, Middle, Ring, Pinky):
      Uses hand longitudinal axis (Wrist -> Middle MCP) and
      Wrist-to-Tip vs Wrist-to-PIP distances.
    - Thumb:
      Uses palm lateral axis (Pinky MCP -> Index MCP) and
      Pinky/Index base distances.
    Returns:
      finger_states: list of [thumb, index, middle, ring, pinky] (1=open, 0=closed)
      tip_positions: list of (x, y) coordinates for visualization
    """
    pts = [(lm[i].x * w, lm[i].y * h, lm[i].z * w) for i in range(21)]

    def dist(p1, p2):
        return math.sqrt((p1[0]-p2[0])**2 + (p1[1]-p2[1])**2 + (p1[2]-p2[2])**2)

    wrist = pts[0]
    mcp_mid = pts[9]   # Middle knuckle: longitudinal axis
    mcp_idx = pts[5]   # Index knuckle
    mcp_pky = pts[17]  # Pinky knuckle

    # 1. Hand Longitudinal Vector (Wrist -> Middle Knuckle)
    hand_axis = (mcp_mid[0] - wrist[0], mcp_mid[1] - wrist[1], mcp_mid[2] - wrist[2])
    hand_len = math.sqrt(hand_axis[0]**2 + hand_axis[1]**2 + hand_axis[2]**2) + 1e-6
    hand_unit = (hand_axis[0]/hand_len, hand_axis[1]/hand_len, hand_axis[2]/hand_len)

    # 2. Palm Lateral Vector (Pinky Knuckle -> Index Knuckle: always points towards thumb)
    lat_axis = (mcp_idx[0] - mcp_pky[0], mcp_idx[1] - mcp_pky[1], mcp_idx[2] - mcp_pky[2])
    lat_len = math.sqrt(lat_axis[0]**2 + lat_axis[1]**2 + lat_axis[2]**2) + 1e-6
    lat_unit = (lat_axis[0]/lat_len, lat_axis[1]/lat_len, lat_axis[2]/lat_len)

    finger_states = []
    tip_coords = []

    # --- THUMB DETECTION (Landmarks: 2=MCP, 3=IP, 4=TIP) ---
    thumb_mcp = pts[2]
    thumb_ip  = pts[3]
    thumb_tip = pts[4]

    thumb_vec = (thumb_tip[0] - thumb_mcp[0], thumb_tip[1] - thumb_mcp[1], thumb_tip[2] - thumb_mcp[2])
    thumb_lat_proj = thumb_vec[0]*lat_unit[0] + thumb_vec[1]*lat_unit[1] + thumb_vec[2]*lat_unit[2]
    thumb_open = 1 if (dist(thumb_tip, mcp_pky) > dist(thumb_ip, mcp_pky) * 1.05 and thumb_lat_proj > 0) else 0
    finger_states.append(thumb_open)
    tip_coords.append((int(thumb_tip[0]), int(thumb_tip[1])))

    # --- 4 FINGERS DETECTION (Index, Middle, Ring, Pinky) ---
    finger_landmarks = [
        (6, 8),    # Index:  PIP=6,  TIP=8
        (10, 12),  # Middle: PIP=10, TIP=12
        (14, 16),  # Ring:   PIP=14, TIP=16
        (18, 20)   # Pinky:  PIP=18, TIP=20
    ]

    for pip_idx, tip_idx in finger_landmarks:
        pip = pts[pip_idx]
        tip = pts[tip_idx]

        finger_vec = (tip[0] - pip[0], tip[1] - pip[1], tip[2] - pip[2])
        long_proj = finger_vec[0]*hand_unit[0] + finger_vec[1]*hand_unit[1] + finger_vec[2]*hand_unit[2]
        is_open = 1 if (dist(tip, wrist) > dist(pip, wrist) * 1.05 and long_proj > 0) else 0

        finger_states.append(is_open)
        tip_coords.append((int(tip[0]), int(tip[1])))

    return finger_states, tip_coords


# ==========================================================
# 5. MAIN VIDEO CAPTURE & CONTROL LOOP
# ==========================================================
cap = cv2.VideoCapture(0)
if not cap.isOpened():
    print("Error: Could not open webcam.")
    arduino.close()
    exit()

print("Webcam active. Show 0-5 fingers to control the robotic arm. Press 'q' to quit.")

while True:
    success, img = cap.read()
    if not success:
        continue

    img = cv2.flip(img, 1)
    h, w, _ = img.shape

    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    results = hands.process(img_rgb)

    active_gesture_text = "None (No Hand Detected)"
    confirmed_count = last_confirmed_fingers

    if results.multi_hand_landmarks:
        for hand_lms in results.multi_hand_landmarks:
            # Detect finger states using invariant 3D hand geometry
            finger_states, tip_coords = detect_fingers(hand_lms.landmark, w, h)
            raw_count = sum(finger_states)

            # Majority voting filter over recent frames for zero-flicker stability
            gesture_history.append(raw_count)
            confirmed_count = Counter(gesture_history).most_common(1)[0][0]
            last_confirmed_fingers = confirmed_count

            # --- MAP CONFIRMED GESTURE TO SERVO TARGETS ---
            if confirmed_count == 0:
                target10 = 180   # 0: Close Gripper
            elif confirmed_count == 5:
                target10 = 70    # 5: Open Gripper
            elif confirmed_count == 1:
                target3 = 0      # 1: Left
            elif confirmed_count == 2:
                target3 = 90     # 2: Right/Center
            elif confirmed_count == 3:
                target9 = 150    # 3: Up
            elif confirmed_count == 4:
                target9 = 180    # 4: Down

            active_gesture_text = GESTURE_NAMES.get(confirmed_count, "Unknown")

            # Draw standard skeleton connections
            mp_draw.draw_landmarks(img, hand_lms, mp_hands.HAND_CONNECTIONS)

            # Draw clear visual indicators on each fingertip
            # GREEN = OPEN, RED = CLOSED
            for idx, (coord, state) in enumerate(zip(tip_coords, finger_states)):
                color = (0, 255, 0) if state == 1 else (0, 0, 255)
                cv2.circle(img, coord, 10, color, cv2.FILLED)
                cv2.circle(img, coord, 12, (255, 255, 255), 2)
                cv2.putText(img, FINGER_NAMES[idx], (coord[0]-6, coord[1]-15),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)

    # Rate-limited Serial Transmission (max 20 Hz)
    current_time = time.time()
    if current_time - last_send_time >= SEND_INTERVAL:
        data_packet = f"{target3},{target9},{target10}\n"
        try:
            arduino.write(data_packet.encode())
        except Exception as e:
            print(f"Serial write error: {e}")
        last_send_time = current_time

    # ==========================================================
    # 6. SEMI-TRANSPARENT DIAGNOSTIC HUD
    # ==========================================================
    overlay = img.copy()
    cv2.rectangle(overlay, (10, 10), (w - 10, 130), (20, 20, 20), cv2.FILLED)
    cv2.addWeighted(overlay, 0.75, img, 0.25, 0, img)

    # Row 1: Fingers count and active action
    count_display = str(confirmed_count) if confirmed_count >= 0 else "-"
    cv2.putText(img, f"Fingers Detected: {count_display}  |  Action: {active_gesture_text}",
                (20, 45), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 255, 255), 2)

    # Row 2: Target Servo Angles
    cv2.putText(img, f"Servos -> Base (P3): {target3} deg  |  Lift (P9): {target9} deg  |  Grip (P10): {target10} deg",
                (20, 85), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)

    # Row 3: Guide reference
    cv2.putText(img, "Guide: [0=Close Grip] [1=Left] [2=Right] [3=Up] [4=Down] [5=Open Grip]  ('q' to quit)",
                (20, 115), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (180, 180, 180), 1)

    cv2.imshow("Robotic Arm Gesture Control", img)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
arduino.close()
print("Session closed safely.")

