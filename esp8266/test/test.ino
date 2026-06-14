/*
 * Simple SG90 servo test for NodeMCU ESP8266
 *
 * Wiring:
 *   Servo signal (orange/yellow) -> D5
 *   Servo VCC   (red)            -> VIN or 5V  (NOT 3V3!)
 *   Servo GND   (brown/black)    -> GND
 *
 * If Serial prints but servo only buzzes / does not move:
 *   1. Confirm all 3 wires are connected (red is the most often missed)
 *   2. Power servo from external 5V supply; tie supply GND to NodeMCU GND
 *   3. Remove camera mount — test bare servo first
 *   4. Try another servo if available
 *
 * Board: NodeMCU 1.0 (ESP-12E Module)   Serial: 115200 baud
 */

#include <Servo.h>

Servo testServo;
const int SERVO_PIN = D5;  // GPIO14 — same pin as vision_servo.ino

// SG90 pulse widths in microseconds
const int US_MIN = 1000;
const int US_CENTER = 1500;
const int US_MAX = 2000;
const int MOVE_DELAY_MS = 1500;

void moveServoUs(int us, const char* label) {
  Serial.print("PWM ");
  Serial.print(us);
  Serial.print(" us — ");
  Serial.println(label);
  testServo.writeMicroseconds(us);
  delay(MOVE_DELAY_MS);
}

void setup() {
  Serial.begin(115200);
  delay(800);

  Serial.println();
  Serial.println("=== Servo hardware test (microseconds) ===");
  Serial.println("Signal pin: D5 (GPIO14)");
  Serial.println("Required: Red->VIN/5V, Orange->D5, Brown->GND");
  Serial.println("Sweep: 1000 us -> 1500 us -> 2000 us -> 1500 us");
  Serial.println();

  // Explicit SG90 pulse range
  testServo.attach(SERVO_PIN, US_MIN, US_MAX);
  delay(300);
  testServo.writeMicroseconds(US_CENTER);
  delay(500);
}

void loop() {
  moveServoUs(US_MIN, "0 deg (left)");
  moveServoUs(US_CENTER, "90 deg (center)");
  moveServoUs(US_MAX, "180 deg (right)");
  moveServoUs(US_CENTER, "90 deg (center)");
  Serial.println("--- sweep complete, repeating ---");
  Serial.println();
}
