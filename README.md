# Gesture-Triggered 4-DOF Robotic Arm

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)
![MediaPipe](https://img.shields.io/badge/MediaPipe-Hand_Tracking-0097A7?style=for-the-badge&logo=google&logoColor=white)
![OpenCV](https://img.shields.io/badge/OpenCV-Computer_Vision-5C3EE8?style=for-the-badge&logo=opencv&logoColor=white)
![Arduino](https://img.shields.io/badge/Arduino-C%2B%2B_Controller-00979D?style=for-the-badge&logo=arduino&logoColor=white)
![Kinematics](https://img.shields.io/badge/Kinematics-Analytical_IK_%26_Dynamics-8A2BE2?style=for-the-badge)
![License](https://img.shields.io/badge/License-MIT-F1C40F?style=for-the-badge)

**Gesture-Triggered 4-DOF Robotic Arm** is a computer vision and analytical robotics control system engineered for kinematically autonomous pick-and-place actuation on low-cost 3D-printed hardware.

By unifying **MediaPipe 3D Hand Landmarks**, **coordinate-frame invariant finger detection**, **closed-form Law-of-Cosines Inverse Kinematics**, **Jacobian singularity analysis**, **Lagrangian torque estimation**, and **quintic polynomial trajectory planning**, the system decouples human gesture intent from smooth, singularity-free servo actuation over high-speed Arduino serial communication.

## Architecture & Kinematics Pipeline

```mermaid
flowchart TD
    A["Webcam Stream<br/>OpenCV Capture<br/>640x480 @ 30 FPS"] -->|RGB Video Frame| B["Vision & Gesture Engine<br/>(arm_control.py)"]

    subgraph B ["Vision & Gesture Processing"]
        direction TB
        B1["MediaPipe Hands<br/>21 3D Landmarks"] --> B2["3D-Invariant Finger Detection<br/>Longitudinal & Lateral Palm Vectors"]
        B2 --> B3["7-Frame Majority-Vote Filter<br/>Zero-Flicker Stability"]
    end

    B -->|Confirmed Gesture 0-5| C["Analytical Kinematics & Dynamics<br/>(kinematics_engine.py)"]

    subgraph C ["Kinematics & Control Engine"]
        direction LR
        C1["Closed-Form IK<br/>Law of Cosines"] --> C2["Jacobian Check<br/>det(J) = L1·L2·sin(θ2)"]
        C2 --> C3["Lagrangian Torque<br/>MG90S Margin"]
        C3 --> C4["Quintic Trajectory<br/>s(τ) = 10τ³ - 15τ⁴ + 6τ⁵"]
    end

    C -->|20 Hz Serial Packet: base,lift,grip| D["Arduino Controller<br/>(arduino_arm_controller.ino)<br/>115200 Baud UART"]
    D -->|PWM Signals| E["4-DOF Robotic Arm<br/>Base (P3) · Lift (P9) · Gripper (P10)"]
```

## Hardware Prototype & Demo

### Assembled 4-DOF Arm & Electronics
![Assembled 4-DOF Robotic Arm Prototype](assets/assembled-prototype.jpg)

### Demo Video
- [Watch Gesture-Controlled Robotic Arm Demo (MP4)](assets/demo-gesture-control.mp4)

<video src="assets/demo-gesture-control.mp4" controls width="100%"></video>

### 3D-Printed Parts & Build Layout
| Parts & Fasteners Layout | Top-Down Assembly Workspace |
| :---: | :---: |
| ![3D Printed Parts Layout](assets/parts-layout.jpg) | ![Top-Down Build Workspace](assets/parts-topdown.jpg) |

## Mathematical & Control Highlights

| Module | Formulation | Purpose |
| :--- | :--- | :--- |
| **Forward Kinematics** | $x = \cos\theta_0(L_1\cos\theta_1 + L_2\cos(\theta_1+\theta_2))$ | Maps joint angles to 3D Cartesian tip position ($L_1 = 83.5\text{ mm}, L_2 = 109.5\text{ mm}, z_0 = 39.5\text{ mm}$) |
| **Inverse Kinematics** | $\cos\theta_2 = \frac{r^2 + z^2 - L_1^2 - L_2^2}{2 L_1 L_2}$ | Closed-form elbow-up joint solution for Cartesian pick/place targets |
| **Velocity Jacobian** | $\det(J) = L_1 L_2 \sin\theta_2$ | Identifies boundary/fold singularities ($\theta_2 = 0^\circ, 180^\circ$) and manipulability |
| **Lagrangian Dynamics** | $\tau = \frac{d}{dt}\left(\frac{\partial L}{\partial \dot{\theta}}\right) - \frac{\partial L}{\partial \theta}$ | Verifies worst-case static shoulder torque ($0.042\text{ N}\cdot\text{m}$, ~76% margin vs MG90S $1.8\text{ kgf}\cdot\text{cm}$) |
| **Quintic Trajectory** | $s(\tau) = 10\tau^3 - 15\tau^4 + 6\tau^5$ | Zero endpoint velocity and acceleration for jerk-free servo motion |

## Gesture-to-Servo Mapping

| Fingers Shown | Action | Target Servo Command |
| :---: | :--- | :--- |
| **0** | Close Gripper | `P10 -> 180°` |
| **1** | Base Left | `P3 -> 0°` |
| **2** | Base Center / Right | `P3 -> 90°` |
| **3** | Arm Lift Up | `P9 -> 150°` (`120°` in `gesture_control.py`) |
| **4** | Arm Lift Down | `P9 -> 180°` |
| **5** | Open Gripper | `P10 -> 70°` |

## Hardware Connections

| Component | Arduino Pin | Notes |
| :--- | :---: | :--- |
| **Base Servo (MG90S)** | `Pin 3` | `0°` Left, `90°` Center/Right |
| **Lift Servo (MG90S)** | `Pin 9` | `120°–150°` Up, `180°` Down |
| **Gripper Servo (SG90)** | `Pin 10` | `70°` Open, `180°` Closed |
| **Power Supply** | `5V External + Common GND` | Share ground between external 5V supply and Arduino |

## Project Structure

```text
├── arm_control.py              # Real-time MediaPipe gesture controller + HUD + serial TX
├── gesture_control.py          # Standalone gesture controller variant
├── kinematics_engine.py        # DH, FK/IK, Jacobian, Lagrangian dynamics & quintic solver
├── arduino_arm_controller.ino  # Arduino Uno/Nano 115200-baud PWM servo firmware
├── assets/                     # Prototype photos and gesture control demo video
├── requirements.txt            # Python dependencies
└── .gitignore
```

## Setup & Usage

1. **Create and activate a virtual environment, then install dependencies:**
   ```powershell
   python -m venv venv
   .\venv\Scripts\Activate.ps1
   pip install -r requirements.txt
   ```

2. **Upload firmware to Arduino:**
   Open `arduino_arm_controller.ino` in the Arduino IDE and flash it to your board (`115200` baud).

3. **Run the standalone kinematics & dynamics validation:**
   ```powershell
   python kinematics_engine.py
   ```

4. **Run the live gesture controller:**
   Update `SERIAL_PORT` in `arm_control.py` (default `'COM4'`) if needed, connect your webcam and Arduino, and run:
   ```powershell
   python arm_control.py
   ```

