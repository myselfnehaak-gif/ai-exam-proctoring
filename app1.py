import streamlit as st         # web app ui
import cv2
import time
import av              # video frame conversion     
import ollama
import mediapipe as mp
import queue                 # temporary storage for logs 
from ultralytics import YOLO
from streamlit_webrtc import webrtc_streamer, VideoProcessorBase   # real tym webcam streaming 
from streamlit_autorefresh import st_autorefresh   # auto refreshing page 

# ----------------------------------------------------------------------------------------------------------------------------
st.set_page_config(page_title="AI Proctor", layout="wide")
st.title(" AI Exam Proctoring System ")

# ------------------------------------------------------------------------------------------------------------------------------

#  SESSION STATE - MEMORY OF APP:

# here session state is used instead of normal variables bcz streamlit reruns the codes again and again 
# normal variables - reset while refereshing 
# session state - stay saved in every reruns 

if "summary" not in st.session_state:
    st.session_state.summary = ""             # if no final summary create it

if "last_report" not in st.session_state:
    st.session_state.last_report = ""           # real time cheating analysis

if "last_ai_time" not in st.session_state:
    st.session_state.last_ai_time = 0           # prevent running ai in every frame ,  gets the last time which ai runs

if "logs" not in st.session_state:
    st.session_state.logs = []                  # store logs (event , time , eye)

if "generate_summary" not in st.session_state:
    st.session_state.generate_summary = False      # controls when summary should generated , while clicking - true , after summary
                                                   # generated it resets to false 
if "stop_refresh" not in st.session_state:
    st.session_state.stop_refresh = False         # controls auto refresh
                                                  # during exam refresh on , after - refresh off 

# ----------------------------------------------------------------------------------------------------------------------------------

#  AUTO REFRESH CONTROL 
if not st.session_state.stop_refresh:
    st_autorefresh(interval=2000, key="refresh")            # every 2 sec app refershes automatically during exam is on 
                                                            # used for updating logs and ai response 
# --------------------------------------------------------------------------------------------------------------------------------------

# LOAD MODELS 

@st.cache_resource   # load models only once for fast performance 
def load_models():
    model = YOLO("yolov8n.pt")                  # loading pretrained object detection model

    mp_face = mp.solutions.face_detection
    face_detection = mp_face.FaceDetection(0.5)     # detect faces 

    mp_mesh = mp.solutions.face_mesh
    face_mesh = mp_mesh.FaceMesh(refine_landmarks=False)      # track eyes by using facial landmarks

    return model, face_detection, face_mesh

model, face_detection, face_mesh = load_models()       # function which returns 3 trained models 

# when we don't use the function and cache , all models will reruns in every refresh , by using this it loads once only 

# ---------------------------------------------------------------------------------------------------------------------------------------

#  VIDEO PROCESSOR 

class VideoProcessor(VideoProcessorBase):

    def __init__(self):                              # stores model , face detection , face mesh
        self.model = model
        self.face_detection = face_detection
        self.face_mesh = face_mesh

        self.log_queue = queue.Queue()               # temporary storage for logs 
        self.last_log_time = 0                       # prevents too frequent logging 

    def recv(self, frame):                           # runs for every frame 
        img = frame.to_ndarray(format="bgr24")       # bgr - opencv format

        img = cv2.resize(img, (320, 240))
        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

        detected_classes = []
        events = []
        eye_direction = "Center"
        face_count = 0

# -------------------------------------------------------------------------------------------------------------------------------------

        # YOLO
        results = self.model(img, imgsz=320, verbose=False)      # verbose shows detailed logs,is false bcz ,
                                                                 # already result is  shown in screen , 
                                                                 # too may logs will slow the process

        for r in results:
            for box in r.boxes:
                if box.conf[0] < 0.4:
                    continue

                label = self.model.names[int(box.cls[0])]
                detected_classes.append(label)

                x1, y1, x2, y2 = map(int, box.xyxy[0])
                cv2.rectangle(img, (x1, y1), (x2, y2), (0,255,0), 2)                     # bounding box
                cv2.putText(img, label, (x1, y1-10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,255,0), 2)                  # label 

# --------------------------------------------------------------------------------------------------------------------------------------
        # Face detection
        face_results = self.face_detection.process(rgb)
        if face_results.detections:
            face_count = len(face_results.detections)

        # Eye tracking
        mesh_results = self.face_mesh.process(rgb)
        if mesh_results.multi_face_landmarks:
            for face_landmarks in mesh_results.multi_face_landmarks:
                left_eye = face_landmarks.landmark[33]
                right_eye = face_landmarks.landmark[263]

                if left_eye.x < 0.3:
                    eye_direction = "Looking Left"
                elif right_eye.x > 0.7:
                    eye_direction = "Looking Right"

        # Events
        if detected_classes.count("person") > 1:
            events.append("Multiple persons")

        if detected_classes.count("cell phone") > 0:
            events.append("Mobile phone")

        if face_count == 0:
            events.append("No face")

        if face_count > 1:
            events.append("Multiple faces")

        if eye_direction != "Center":
            events.append("Looking away")

        # Logging
        current_time = time.time()

        if current_time - self.last_log_time > 2:                 # captures one log in every 2 sec 
            log_entry = {
                "time": time.strftime("%H:%M:%S"),
                "events": events if events else ["Normal"],
                "eye": eye_direction                              # create log with tym , events and eye 
            }

            self.log_queue.put(log_entry)                  # send logs to streamlit 
            self.last_log_time = current_time              # update last log tym 

# --------------------------------------------------------------------------------------------------------------------------------------

        # Display
        cv2.putText(img, f"Eye: {eye_direction}", (10, 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255,255,0), 2)                 # shows eye direction

        if events:
            cv2.putText(img, f"Events: {', '.join(events)}",
                        (10, 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,0,255), 2)               # shows detected events 

        return av.VideoFrame.from_ndarray(img, format="bgr24")                     # send processed frame back to browser 
    
# ---------------------------------------------------------------------------------------------------------------------------------------

# STREAM 
st.subheader("Live Monitoring")

ctx = webrtc_streamer(                           # it creates a live video stream inside browser instead of opencv window 
    
    key="exam-proctor",      # unique id for the stream  , that helpss streamlit to manage multiple streams , like name in camera session

    video_processor_factory=VideoProcessor,  # it tells streamlit that send every frames in camera to video processor 
                                             # (camera - video processor - process frame - output )

    media_stream_constraints={"video": True, "audio": False}, # enables camera not audio

    async_processing=True         # for smooth video not freezing 
)

# ---------------------------------------------------------------------------------------------------------------------------------------

# LIVE LOGS 

st.subheader("Live Logs")      # display logs heading 

if ctx.video_processor:       # check if the video stream is active , if camera running processor exists , if stopped - none 
    while not ctx.video_processor.log_queue.empty():
        st.session_state.logs.append(
            ctx.video_processor.log_queue.get()
        )

st.write(st.session_state.logs[-5:])

logs = st.session_state.logs


# if camera is on , video processing exist
# loop runs until all logs are read 
# take one log from queue (stores temporarily in video processer)
# add it to session state (which permanently stores)
# and display the last 5 logs

# ---------------------------------------------------------------------------------------------------------------------------------------

# AI REPORT 
st.subheader("AI Report")

if logs:
    if time.time() - st.session_state.last_ai_time > 10:
        try:
            history = logs[-5:]

            prompt = f"""
Events History:
{history}

Give:
- Cheating level
- Reason
- Action
"""
            response = ollama.chat(
                model="tinyllama",
                messages=[{"role": "user", "content": prompt}]
            )

            st.session_state.last_report = response['message']['content']
            st.session_state.last_ai_time = time.time()

        except Exception as e:
            st.session_state.last_report = f"Error: {str(e)}"

st.write(st.session_state.last_report)

# if there is logs

# AI runs only once in every 10 sec (by updating last ai runtym)

# last 5 logs   prompt         AI model (tinyllama)       process     generate result (save output)
#              ---------->                             ------------>

# if there is error , it gives the error instead of crashing 

#-------------------------------------------------------------------------------------------------------------------------------------

#  SUMMARY 
if st.button("Stop & Generate Summary"):
    st.session_state.generate_summary = True
    st.session_state.stop_refresh = True  # stop refresh

if st.session_state.generate_summary:
    if logs:
        st.write("Generating summary..")

        try:
            prompt = prompt = f"""
You are an AI exam proctoring system.

Analyze the following exam logs and generate a summary ONLY based on the given data.

Logs:
{logs}

Instructions:
- Do NOT assume anything outside the logs
- Do NOT add extra information
- Use only the provided events

Output format:

Cheating Level: (Low / Medium / High)

Key Events:
- ...

Final Conclusion:
- ...
"""

            response = ollama.chat(
                model="tinyllama",
                messages=[{"role": "user", "content": prompt}]
            )

            st.session_state.summary = response['message']['content']

        except Exception as e:
            st.session_state.summary = f"Error: {str(e)}"

        st.session_state.generate_summary = False

# SHOW SUMMARY 
if st.session_state.summary:
    st.subheader("Final Summary")
    st.write(st.session_state.summary)


# stop monitoring 

# stop camera and refresh 

# collect full logs      prompt     AI(tinyllama)        analysing         final cheating summary
#                      ---------->                      ------------>

# if there is error give the error instead of crashing

# prevents summary running again

# display final summary 

#-------------------------------------------------------------------------------------------------------------------------------------