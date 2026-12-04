/*
 * Robotic Arm Controller for Gesture Control System
 * 
 * Communication:
 *   - Baud Rate: 115200
 *   - Expected Serial Format: "angleBase,angleLift,angleGrip\n" (e.g. "90,180,90\n")
 * 
 * Hardware Connections:
 *   - Base Servo:    Pin 3  (Target 3: 0 deg Left, 90 deg Center/Right)
 *   - Lift Servo:    Pin 9  (Target 9: 120-150 deg Up, 180 deg Down)
 *   - Gripper Servo: Pin 10 (Target 10: 70 deg Open, 180 deg Closed)
 *   - Common Ground (GND) between Arduino and external 5V servo power supply
 */

#include <Servo.h>

// Servo pin definitions
const int PIN_BASE = 3;
const int PIN_LIFT = 9;
const int PIN_GRIP = 10;

// Servo objects
Servo servoBase;
Servo servoLift;
Servo servoGrip;

void setup() {
  // Start serial communication at 115200 baud matching Python script
  Serial.begin(115200);

  // Attach servos to PWM pins
  servoBase.attach(PIN_BASE);
  servoLift.attach(PIN_LIFT);
  servoGrip.attach(PIN_GRIP);

  // Set initial resting positions
  servoBase.write(90);   // Base: Center (90 deg)
  servoLift.write(180);  // Lift: Down (180 deg)
  servoGrip.write(90);   // Gripper: Neutral (90 deg)
}

void loop() {
  // Check if packet received from Python
  if (Serial.available() > 0) {
    String input = Serial.readStringUntil('\n');
    input.trim();

    if (input.length() > 0) {
      // Find delimiter positions
      int firstComma = input.indexOf(',');
      int secondComma = input.indexOf(',', firstComma + 1);

      // Verify valid packet structure
      if (firstComma != -1 && secondComma != -1) {
        int baseAngle = input.substring(0, firstComma).toInt();
        int liftAngle = input.substring(firstComma + 1, secondComma).toInt();
        int gripAngle = input.substring(secondComma + 1).toInt();

        // Safety clamp within servo range [0, 180]
        baseAngle = constrain(baseAngle, 0, 180);
        liftAngle = constrain(liftAngle, 0, 180);
        gripAngle = constrain(gripAngle, 0, 180);

        // Update servo positions
        servoBase.write(baseAngle);
        servoLift.write(liftAngle);
        servoGrip.write(gripAngle);
      }
    }
  }
}

