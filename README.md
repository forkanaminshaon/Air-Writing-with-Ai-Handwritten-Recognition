# ✍️ Air Writing with AI Handwriting Recognition

A real-time **Air Writing system** that allows users to write in the air using **hand gestures**, powered by **MediaPipe Hand Landmarker (Tasks API)**, **OpenCV**, and **AI-based OCR**.

This project was inspired by a simple curiosity during online classes:

> *“I was wondering while doing online classes, if I can use my hand gesture for writing or slide marking instead of a mouse or stylus.”*

That curiosity turned into a full **Computer Vision + AI** system.

---

## ✨ Key Features

- ✋ Real-time hand tracking using **MediaPipe Tasks API**
- ☝️ **Index finger up → Draw**
- ✊ **Finger down → Pen up (stop writing)**
- 🧠 Smooth handwriting using anti-jitter logic
- 🎥 Live webcam-based interaction
- 🔤 **AI Handwriting Recognition (OCR)** using Tesseract
- ⌨️ Keyboard controls for clear, recognize, and quit
- 💻 Works with **Python 3.12 on Windows**

---

## 🧠 How the System Works

1. Webcam captures live video frames
2. MediaPipe detects **hand landmarks**
3. Index finger tip is tracked for drawing
4. A virtual canvas stores air-written strokes
5. Preprocessing improves handwriting clarity
6. OCR converts handwritten strokes into digital text
7. Recognized text is displayed on screen / terminal

This project connects **Human–Computer Interaction**, **Computer Vision**, and **AI** into a single pipeline.

---

## 📂 Project Structure


air-writing-mediapipe/
│
├── src/
│ └── air_writing.py
│
├── models/
│ └── hand_landmarker.task
│
├── requirements.txt
├── README.md
└── .gitignore


---

## ⚙️ Installation & Setup

### 1️⃣ Clone the Repository
```bash
git clone https://github.com/your-username/air-writing-mediapipe.git
cd air-writing-mediapipe
