#include <DHT.h>

#define DHTPIN 2
#define DHTTYPE DHT11

DHT dht(DHTPIN, DHTTYPE);

int ldrPin = A0;

int redPin = 9;
int greenPin = 10;
int bluePin = 11;

// Threshold values
float tempMin = 20;
float tempMax = 28;
float humMin = 70;
float humMax = 90;
int lightMax = 300;

void setColor(int r, int g, int b) {
  analogWrite(redPin, r);
  analogWrite(greenPin, g);
  analogWrite(bluePin, b);
}

void setup() {
  Serial.begin(9600);
  dht.begin();

  pinMode(redPin, OUTPUT);
  pinMode(greenPin, OUTPUT);
  pinMode(bluePin, OUTPUT);

  Serial.println("System Initialized");
}

void loop() {

  float temp = dht.readTemperature();
  float hum = dht.readHumidity();
  int light = analogRead(ldrPin);

  if (isnan(temp) || isnan(hum)) {
    Serial.println("Sensor Error");
    setColor(0, 0, 255);  // Blue for error
    delay(2000);
    return;
  }

  String status;

  // Status Logic
  bool tempOk = (temp >= tempMin && temp <= tempMax);
  bool humOk = (hum >= humMin && hum <= humMax);
  bool lightOk = (light <= lightMax);

  if (tempOk && humOk && lightOk) {
      status = "OK";
      setColor(0,255,0);
  }
  else if (!tempOk && !humOk && !lightOk) {
      status = "CRIT";
      setColor(255,0,0);
  }
  else {
      status = "WARN";
      setColor(255,255,0);
  }
  // Structured Serial Output
  Serial.print(temp);
  Serial.print(",");
  Serial.print(hum);
  Serial.print(",");
  Serial.print(light);
  Serial.print(",");
  Serial.println(status);

  delay(2000);
}