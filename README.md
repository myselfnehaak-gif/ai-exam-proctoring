🎓 AI Exam Proctoring System

An intelligent real-time exam monitoring system built using Computer Vision and AI to detect suspicious activities during online exams. This project ensures fair assessment by tracking candidate behavior through webcam analysis.

---

Features :

-  Real-time webcam monitoring using Streamlit
-  AI-powered cheating detection
-  Eye movement tracking (Looking Left / Right / Center)
-  Multiple person detection
-  Mobile phone detection
-  No face / multiple face alerts
- Live event logging system
-  AI-generated cheating analysis report
-  Final summary generation after exam

---

Tech Stack :

- Python
- Streamlit (Web App UI)
- OpenCV (Image Processing)
- MediaPipe (Face & Eye Tracking)
- YOLOv8 (Ultralytics) (Object Detection)
- Streamlit WebRTC (Live Video Streaming)
- Ollama (TinyLlama) (AI Report Generation)

---

Project Structure :

AI-Exam-Proctoring/
│
├── app1.py                # Main Streamlit application  
├── work1.ipynb       # Development & experimentation  
├── requirements.txt     # Project dependencies  
├── yolov8n.pt           # YOLO model (optional / downloadable)  
└── README.md           # Project documentation  

---

Installation & Setup :

1️⃣ Clone the repository

git clone https://github.com/myselfnehaak-gif/ai-exam-proctoring.git
cd ai-exam-proctoring

2️⃣ Install dependencies

pip install -r requirements.txt

3️⃣ Run the application

streamlit run app1.py

---

How It Works :

1. Webcam captures live video
2. YOLO detects objects (person, phone, etc.)
3. MediaPipe tracks face & eye movement
4. Events are logged in real-time
5. AI analyzes behavior and generates reports
6. Final summary is created after exam ends

---

Output :

- Live monitoring dashboard
- Real-time event logs
- AI-based cheating level analysis
- Final exam summary report

---

Notes :

- Ensure webcam permissions are enabled
- Download "yolov8n.pt" model if not included
- Works best with stable internet and good lighting

---

Future Improvements :

- Multi-student monitoring
- Audio-based cheating detection
- Cloud deployment & scalability
- Advanced behavior analytics

---

Author :

Neha
Aspiring Data Scientist | AI & ML Enthusiast

---

Conclusion :

This project demonstrates the application of AI, Computer Vision, and real-time analytics in solving real-world problems like online exam integrity. It highlights skills in model integration, live streaming, and intelligent decision-making systems.

---