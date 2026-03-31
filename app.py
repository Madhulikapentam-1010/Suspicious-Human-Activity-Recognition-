import streamlit as st
import cv2
from ultralytics import YOLO
import tempfile
import winsound
import time

# --- 1. THEME & BRANDING ---
st.set_page_config(page_title="Suspicious Human Activity Recognition", layout="wide")

st.markdown("""
    <style>
    .main { background-color: #ffffff; }
    
    /* Title Styling */
    .hero-title {
        font-size: 48px;
        font-weight: 800;
        color: #1a1a1a;
        line-height: 1.2;
        margin-bottom: 20px;
        font-family: 'Helvetica Neue', Helvetica, Arial, sans-serif;
    }
    
    /* Blue Security Buttons */
    .stButton>button {
        background-color: #007bff;
        color: white;
        border-radius: 50px;
        padding: 0.5rem 2rem;
        border: none;
        font-weight: bold;
        width: 100%;
    }

    /* Auth Card */
    .auth-card {
        background-color: #f8f9fa;
        padding: 30px;
        border-radius: 15px;
        box-shadow: 0 4px 15px rgba(0,0,0,0.05);
        border: 1px solid #eeeeee;
    }
    </style>
    """, unsafe_allow_html=True)

# --- 2. SESSION LOGIC ---
if 'logged_in' not in st.session_state:
    st.session_state['logged_in'] = False
if 'users' not in st.session_state:
    st.session_state['users'] = {"admin": "123"}

# --- 3. LANDING & LOGIN PAGE ---
def auth_page():
    col1, col2 = st.columns([1, 1])
    
    with col1:
        st.markdown('<p class="hero-title">Suspicious Human Activity Recognition</p>', unsafe_allow_html=True)
        st.write("Ensuring workplace safety through real-time AI surveillance and automated threat detection.")
        
        st.markdown('<div class="auth-card">', unsafe_allow_html=True)
        tab1, tab2 = st.tabs(["🔐 Sign In", "📝 Register"])
        
        with tab1:
            u = st.text_input("Username")
            p = st.text_input("Password", type="password")
            if st.button("Access System"):
                if u in st.session_state['users'] and st.session_state['users'][u] == p:
                    st.session_state['logged_in'] = True
                    st.rerun()
                else:
                    st.error("Invalid Credentials")
        
        with tab2:
            new_u = st.text_input("New User ID")
            new_p = st.text_input("New User Key", type="password")
            if st.button("Create Account"):
                st.session_state['users'][new_u] = new_p
                st.success("Account Created! Please Sign In.")
        st.markdown('</div>', unsafe_allow_html=True)

    with col2:
        # High-quality security monitoring graphic
        st.image("https://cdni.iconscout.com/illustration/premium/thumb/network-security-specialist-monitoring-suspicious-activity-8769359-7128526.png", use_column_width=True)

# --- 4. SURVEILLANCE DASHBOARD ---
def main_dashboard():
    st.sidebar.title("🛡️ Guardian AI")
    if st.sidebar.button("Log Out"):
        st.session_state['logged_in'] = False
        st.rerun()

    st.markdown('<p class="hero-title" style="font-size:32px;">Real-Time Monitoring Unit</p>', unsafe_allow_html=True)
    
    uploaded_file = st.file_uploader("Upload Surveillance Footage", type=["mp4", "avi"])

    if uploaded_file:
        tfile = tempfile.NamedTemporaryFile(delete=False)
        tfile.write(uploaded_file.read())
        
        model = YOLO('best.pt')
        cap = cv2.VideoCapture(tfile.name)
        st_frame = st.empty()

        while cap.isOpened():
            ret, frame = cap.read()
            if not ret: break
            
            # Resize for web display
            frame = cv2.resize(frame, (960, 540))
            results = model(frame, conf=0.5, verbose=False)
            
            for r in results:
                for box in r.boxes:
                    x1, y1, x2, y2 = map(int, box.xyxy[0])
                    label_id = int(box.cls[0])
                    
                    # ALERT LOGIC: ID 1 is Suspicious
                    if label_id == 1:
                        color, text = (0, 0, 255), "ALERT: SUSPICIOUS"
                        winsound.Beep(1000, 150)
                    else:
                        color, text = (0, 255, 0), "Normal Behavior"
                    
                    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 3)
                    cv2.putText(frame, text, (x1, y1-10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)

            st_frame.image(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB), use_column_width=True)

# --- NAVIGATION ---
if st.session_state['logged_in']:
    main_dashboard()
else:
    auth_page()