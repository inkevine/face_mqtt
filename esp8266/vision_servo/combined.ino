/*
 * vision_servo.ino — ESP8266 MQTT servo driver
 *
 * Topic: vision/dragonfly/movement
 * Status: MOVED_LEFT | MOVED_RIGHT | CENTERED | STOPPED | SCAN | OUT_OF_FRAME
 */

#include <ESP8266WiFi.h>
#include <PubSubClient.h>
#include <Servo.h>

// WiFi
const char* ssid = "M";
const char* password = "123452227";

// MQTT broker PC IP
const char* mqtt_server = "192.168.1.197";
const int mqtt_port = 1883;

const char* client_id = "esp8266_dragonfly";
const char* topic_movement = "vision/dragonfly/movement";
const char* topic_heartbeat = "vision/dragonfly/heartbeat";

// Servo pin
const int servoPin = D5;

Servo myServo;

// Faster servo settings
const int SERVO_MIN_ANGLE = 0;
const int SERVO_MAX_ANGLE = 180;

const int TRACK_STEP_DEG = 3;     // faster tracking
const int SWEEP_STEP_DEG = 5;     // faster scan sweep
const unsigned long SWEEP_INTERVAL_MS = 35;

int currentAngle = 90;

bool isSearching = true;
unsigned long lastSweepTime = 0;
int sweepStep = SWEEP_STEP_DEG;

unsigned long lastFaceDetectTime = 0;
const unsigned long FACE_TIMEOUT = 2500; // faster return to scan

int scanStreak = 0;
const int SCAN_STREAK_REQUIRED = 2; // starts scan faster

unsigned long lastMqttRetry = 0;
const unsigned long MQTT_RETRY_MS = 5000;

WiFiClient espClient;
PubSubClient client(espClient);

bool hasCommand(const String& msg, const char* cmd) {
  return msg.indexOf(cmd) >= 0;
}

bool isTrackingCommand(const String& msg) {
  return hasCommand(msg, "MOVED_LEFT") ||
         hasCommand(msg, "MOVE_LEFT") ||
         hasCommand(msg, "MOVED_RIGHT") ||
         hasCommand(msg, "MOVE_RIGHT") ||
         hasCommand(msg, "CENTERED") ||
         hasCommand(msg, "STOPPED");
}

bool isSearchCommand(const String& msg) {
  return hasCommand(msg, "SCAN") ||
         hasCommand(msg, "NO_FACE") ||
         hasCommand(msg, "OUT_OF_FRAME");
}

void setup_wifi() {
  Serial.println("\nConnecting to WiFi...");
  WiFi.mode(WIFI_STA);
  WiFi.begin(ssid, password);

  while (WiFi.status() != WL_CONNECTED) {
    delay(500);
    Serial.print(".");
  }

  Serial.println("\nWiFi connected");
  Serial.print("ESP8266 IP: ");
  Serial.println(WiFi.localIP());
  Serial.print("MQTT broker: ");
  Serial.print(mqtt_server);
  Serial.print(":");
  Serial.println(mqtt_port);
}

void writeServoAngle(int angle, const char* reason) {
  currentAngle = constrain(angle, SERVO_MIN_ANGLE, SERVO_MAX_ANGLE);
  myServo.write(currentAngle);

  Serial.print("SERVO -> ");
  Serial.print(currentAngle);
  Serial.print(" deg (");
  Serial.print(reason);
  Serial.println(")");
}

void moveServo(int delta, const char* reason) {
  writeServoAngle(currentAngle + delta, reason);
}

void startSearch(const char* reason) {
  isSearching = true;
  Serial.print("Mode: SEARCH — ");
  Serial.println(reason);
}

void stopSearch() {
  isSearching = false;
  scanStreak = 0;
  lastFaceDetectTime = millis();
}

void callback(char* topic, byte* payload, unsigned int length) {
  String message = "";

  for (unsigned int i = 0; i < length; i++) {
    message += (char)payload[i];
  }

  Serial.print("MQTT: ");
  Serial.println(message.length() > 120 ? message.substring(0, 120) + "..." : message);

  // If Python says target is locked, stop scanning immediately
  if (message.indexOf("\"locked\": true") >= 0 ||
      message.indexOf("\"locked\":true") >= 0) {
    stopSearch();
  }

  // Search/scan commands
  if (isSearchCommand(message)) {
    scanStreak++;

    if (scanStreak >= SCAN_STREAK_REQUIRED) {
      startSearch("SCAN command");
    } else {
      Serial.print("SCAN debounce ");
      Serial.print(scanStreak);
      Serial.print("/");
      Serial.println(SCAN_STREAK_REQUIRED);
    }

    return;
  }

  // Tracking commands
  if (isTrackingCommand(message)) {
    stopSearch();
    Serial.println("Mode: TRACK");

    if (hasCommand(message, "MOVED_LEFT") || hasCommand(message, "MOVE_LEFT")) {
      moveServo(-TRACK_STEP_DEG, "MOVED_LEFT");
    } 
    else if (hasCommand(message, "MOVED_RIGHT") || hasCommand(message, "MOVE_RIGHT")) {
      moveServo(TRACK_STEP_DEG, "MOVED_RIGHT");
    } 
    else {
      Serial.println("Hold position");
    }
  }
}

void ensure_mqtt() {
  if (client.connected()) return;

  unsigned long now = millis();

  if (now - lastMqttRetry < MQTT_RETRY_MS) return;
  lastMqttRetry = now;

  Serial.print("MQTT connect to ");
  Serial.print(mqtt_server);
  Serial.print("...");

  if (client.connect(client_id)) {
    Serial.println("OK");
    client.subscribe(topic_movement);

    Serial.print("Subscribed: ");
    Serial.println(topic_movement);
  } else {
    Serial.print("failed rc=");
    Serial.println(client.state());
    Serial.println("Fix: start Mosquitto and check mqtt_server IP");
  }
}

void setup() {
  Serial.begin(115200);
  delay(300);

  Serial.println();
  Serial.println("=== face-mqtt-servo ESP8266 FAST SCAN ===");

  myServo.attach(servoPin, 1000, 2000);
  writeServoAngle(currentAngle, "startup center");

  setup_wifi();

  client.setServer(mqtt_server, mqtt_port);
  client.setCallback(callback);
  client.setBufferSize(2048);
}

void loop() {
  ensure_mqtt();
  client.loop();

  unsigned long now = millis();

  // If no face/tracking command for a short time, scan again
  if (!isSearching && (now - lastFaceDetectTime > FACE_TIMEOUT)) {
    startSearch("watchdog timeout");
  }

  // Fast sweep while searching
  if (isSearching && (now - lastSweepTime > SWEEP_INTERVAL_MS)) {
    lastSweepTime = now;

    currentAngle += sweepStep;

    if (currentAngle >= SERVO_MAX_ANGLE) {
      currentAngle = SERVO_MAX_ANGLE;
      sweepStep = -SWEEP_STEP_DEG;
    } 
    else if (currentAngle <= SERVO_MIN_ANGLE) {
      currentAngle = SERVO_MIN_ANGLE;
      sweepStep = SWEEP_STEP_DEG;
    }

    myServo.write(currentAngle);
  }

  static unsigned long lastHeartbeat = 0;

  if (client.connected() && now - lastHeartbeat > 5000) {
    lastHeartbeat = now;
    client.publish(topic_heartbeat, "{\"node\":\"esp8266\",\"status\":\"ONLINE\"}");
  }
}