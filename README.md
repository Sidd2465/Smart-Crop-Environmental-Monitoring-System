# 🌾 Smart Crop Environmental Monitoring System

A configurable smart agriculture monitoring system built using **Arduino** and **Streamlit** for multi-crop environmental analysis.

---

## 🚀 Project Overview

This system monitors:

- 🌡 Temperature (DHT11)
- 💧 Humidity (DHT11)
- ☀ Light Intensity (LDR)

Sensor data is transmitted via USB to a Streamlit web dashboard, where environmental conditions are evaluated based on crop-specific thresholds.

---

## 🌱 Supported Crop Profiles

- Mushroom
- Wheat
- Tomato

Each crop has predefined environmental thresholds for temperature, humidity, and light intensity.

---

## 🏗 System Architecture

Sensors → Arduino → USB Serial → Streamlit Dashboard → Crop-Based Evaluation

---

## 🛠 Hardware Components

- Arduino UNO
- DHT11 Sensor
- LDR Sensor
- RGB LED
- (Optional) I2C LCD

---

## 💻 Technologies Used

- Arduino C++
- Python
- Streamlit
- Pandas

---

## ▶️ Run Locally

Install dependencies:

```bash
pip install -r requirements.txt