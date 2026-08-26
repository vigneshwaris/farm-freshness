/*************************************************************
  E-Nose Fruit Ripeness Monitoring & Alert System
  Hardware: ESP32 / NodeMCU ESP-12E + MQ-9 Gas Sensor
*************************************************************/

// Fill in your Blynk Template configuration
#define BLYNK_TEMPLATE_ID   "YOUR_TEMPLATE_ID"
#define BLYNK_TEMPLATE_NAME "E Nose"
#define BLYNK_AUTH_TOKEN    "YOUR_BLYNK_AUTH_TOKEN"

#define BLYNK_PRINT Serial

// For ESP32 use <WiFi.h> & <BlynkSimpleEsp32.h>
// For NodeMCU/ESP8266 use <ESP8266WiFi.h> & <BlynkSimpleEsp8266.h>
#include <WiFi.h>
#include <BlynkSimpleEsp32.h>

// Wi-Fi Credentials
char auth[] = BLYNK_AUTH_TOKEN;
char ssid[] = "YOUR_WIFI_SSID";
char pass[] = "YOUR_WIFI_PASSWORD";

BlynkTimer timer;

// Pin Definitions
#define GasSensor A0      // MQ-9 Analog output pin
#define GreenLED  D4      // Status indicator: Normal / Unripe
#define RedLED    D5      // Alert indicator: Ripened / Threshold Exceeded

// Operational Threshold
const int sensorThreshold = 600; // Configured response threshold

// Function to read sensor and transmit telemetry
void sendSensorData() {
  int gasValue = analogRead(GasSensor);
  
  // Transmit telemetry to Blynk Virtual Pin V0
  Blynk.virtualWrite(V0, gasValue);
  
  Serial.print("Gas Value: ");
  Serial.println(gasValue);
  
  // Threshold Decision Logic
  if (gasValue < sensorThreshold) {
    digitalWrite(GreenLED, HIGH);
    digitalWrite(RedLED, LOW);
    Serial.println("Ethylene Level: Fruit is Not Ripened");
  } else {
    digitalWrite(GreenLED, LOW);
    digitalWrite(RedLED, HIGH);
    Serial.println("Ripend Alert: Ethylene Gas Detected!");
    
    // Trigger remote in-app push and email alert
    Blynk.logEvent("ripend_alert", "Fruit is Ripened! , it's time to harvest");
  }
}

void setup() {
  Serial.begin(115200);
  
  pinMode(GasSensor, INPUT);
  pinMode(GreenLED, OUTPUT);
  pinMode(RedLED, OUTPUT);
  
  // Initialise Blynk connection
  Blynk.begin(auth, ssid, pass);
  
  // Sample and send sensor data every 5 seconds
  timer.setInterval(5000L, sendSensorData);
}

void loop() {
  Blynk.run();
  timer.run();
}