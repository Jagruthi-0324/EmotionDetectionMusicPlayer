import streamlit as st
import cv2
import numpy as np
import av
import threading
import time
import queue
from streamlit_webrtc import webrtc_streamer, VideoTransformerBase, WebRtcMode, RTCConfiguration
import streamlit.components.v1 as components
import onnxruntime as ort
import os
from textblob import TextBlob
import speech_recognition as sr
import games  # Import our new module

# --- Page Config ---
st.set_page_config(
    page_title="Emotion Detection using AI",
    page_icon="🧘",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# --- Custom CSS (Glassmorphism & Professional UI) ---
st.markdown("""
<style>
    /* Global Styles */
    .stApp {
        background: radial-gradient(circle at 10% 20%, rgb(15, 12, 41) 0%, rgb(48, 43, 99) 50%, rgb(36, 36, 62) 100%);
        font-family: 'Inter', 'Segoe UI', sans-serif;
        color: #ffffff;
    }
    
    /* Title Styling */
    .main-title {
        font-size: 4rem;
        font-weight: 850;
        background: linear-gradient(90deg, #ff00cc, #3333ff);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        text-align: center;
        margin-top: 10px;
        margin-bottom: 5px;
        filter: drop-shadow(0 0 15px rgba(255, 0, 204, 0.4));
    }
    
    .subtitle {
        text-align: center;
        color: #b3b3b3;
        font-size: 1.2rem;
        margin-bottom: 30px;
        font-weight: 400;
        letter-spacing: 2px;
        text-transform: uppercase;
    }

    /* Glassmorphism Containers */
    .glass-container {
        background: rgba(255, 255, 255, 0.03);
        backdrop-filter: blur(20px);
        -webkit-backdrop-filter: blur(20px);
        border-radius: 24px;
        border: 1px solid rgba(255, 255, 255, 0.1);
        padding: 30px;
        margin-bottom: 25px;
        box-shadow: 0 12px 40px 0 rgba(0, 0, 0, 0.6);
        transition: all 0.4s cubic-bezier(0.175, 0.885, 0.32, 1.275);
    }
    .glass-container:hover {
        transform: translateY(-5px);
        background: rgba(255, 255, 255, 0.06);
        border-color: rgba(255, 255, 255, 0.3);
        box-shadow: 0 20px 60px 0 rgba(102, 126, 234, 0.2);
    }
    
    /* Headings */
    h3 {
        color: #ffffff !important;
        font-weight: 800;
        border-bottom: 2px solid rgba(255,255,255,0.1);
        padding-bottom: 15px;
        margin-bottom: 25px;
        text-align: left;
        font-size: 1.6rem;
        letter-spacing: 0.5px;
    }

    /* Custom Buttons */
    .stButton>button {
        width: 100%;
        border-radius: 15px;
        height: 55px;
        font-weight: 700;
        border: none;
        background: linear-gradient(135deg, #8E2DE2 0%, #4A00E0 100%);
        color: white !important;
        text-transform: uppercase;
        letter-spacing: 1px;
        transition: all 0.3s ease;
        box-shadow: 0 4px 15px rgba(142, 45, 226, 0.3);
    }
    .stButton>button:hover {
        transform: scale(1.03);
        box-shadow: 0 8px 25px rgba(142, 45, 226, 0.5);
        background: linear-gradient(135deg, #9f44f5 0%, #5a11f2 100%);
    }
    
    /* Input Fields Fix */
    .stTextArea label {
        color: white !important;
    }
    .stTextArea textarea {
        background-color: white !important;
        color: black !important;
        border-radius: 15px !important;
        border: 2px solid rgba(255, 255, 255, 0.2) !important;
        font-size: 1.1rem !important;
        caret-color: #ff00cc !important;
    }
    .stTextArea textarea:focus {
        border-color: #ff4b4b !important;
        box-shadow: 0 0 15px rgba(255, 75, 75, 0.4) !important;
    }

    
    .stSelectbox div[data-baseweb="select"] {
        background-color: rgba(255, 255, 255, 0.05) !important;
        color: white !important;
        border-radius: 12px !important;
    }

    /* Metric & Text Visibility Fixes */
    [data-testid="stMetricLabel"] {
        color: rgba(255, 255, 255, 0.9) !important;
        font-weight: 600 !important;
        font-size: 1rem !important;
    }
    [data-testid="stMetricValue"] {
        color: #ffffff !important;
        font-weight: 800 !important;
        font-size: 2.2rem !important;
        text-shadow: 0 0 15px rgba(255, 255, 255, 0.2);
    }
    .stMarkdown p, .stText p {
        color: white !important;
    }
    
    /* Ensure metric delta is also visible if used */
    [data-testid="stMetricDelta"] {
        color: #00ffcc !important;
    }

</style>
""", unsafe_allow_html=True)

# --- Session State Initialization ---
if 'mood_history' not in st.session_state: st.session_state.mood_history = []
if 'current_mood' not in st.session_state: st.session_state.current_mood = None
if 'user_intent' not in st.session_state: st.session_state.user_intent = None # 'match' or 'uplift'
if 'final_playlist_mood' not in st.session_state: st.session_state.final_playlist_mood = None
if 'text_emotion' not in st.session_state: st.session_state.text_emotion = None
if 'voice_emotion' not in st.session_state: st.session_state.voice_emotion = None
if 'face_emotion' not in st.session_state: st.session_state.face_emotion = None

# --- Helper Functions ---
@st.cache_resource
def load_models():
    # Load Face & Smile Cascades
    face_path = cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
    smile_path = cv2.data.haarcascades + 'haarcascade_smile.xml'
    face_cascade = cv2.CascadeClassifier(face_path)
    smile_cascade = cv2.CascadeClassifier(smile_path)
    
    # Load ONNX Model
    sess = None
    if os.path.exists("emotion-ferplus-8.onnx"):
        try:
            sess = ort.InferenceSession("emotion-ferplus-8.onnx")
        except: pass
    return sess, face_cascade, smile_cascade

session_ort, face_cascade, smile_cascade = load_models()
EMOTION_LABELS = ['neutral', 'happy', 'surprise', 'sad', 'angry', 'disgust', 'fear', 'contempt']

def get_youtube_embed(emotion):
    # Jukeboxes are usually more embed-friendly than official music videos
    telugu_music = {
        "happy": ["695D-y-4I7U", "j-q1F4_0L4Q", "AUZIYQHT5tdLyniZfVgTM85QP7VHjOEGzVC5o1OnknouIeavryFGI0bQ_tiXBsXUxs-Jf4wybND7os4NZVGoR1Ui8kPgeTowmvraMiWF-KYtLs4ROU3i0WJn3bvtIj8viSNz4m-WwQhoF24="],
        "sad": ["t_M9b_S7aHk", "5e_mN7bA0B8", "AUZIYQFOqMokBKo8hE3xzw7ybEtAPCp7y5jydoanaZYYtvhEMi4fdlPk3g_Euy5jtjxvLphl5s2J0NNq3vgAVsSXkF8Z58AyBq0o3TV8gICzqk0b0pfLRgC4XQGuGYMNYhJ41NEo66Xx1iw="],
        "angry": ["yC8_j_0hU_Y", "6N_G6-fU1S8", "jPCHvD1sR1w"],
        "neutral": ["5j6X5g6X8zU", "eE0U_M6D3p4", "qLCHfKj1_Lw"],
        "surprise": ["695D-y-4I7U", "j-q1F4_0L4Q"],
        "fear": ["5e_mN7bA0B8", "t_M9b_S7aHk"]
    }
    
    # Mapping for Search Fallback
    search_queries = {
        "happy": "telugu+happy+trending+songs+2025",
        "sad": "telugu+sad+emotional+songs+2025",
        "angry": "telugu+intense+bgm+mass+songs",
        "neutral": "telugu+melodious+lofi+songs+2025",
        "surprise": "telugu+energetic+dance+hits",
        "fear": "telugu+calm+melodies+instrumental"
    }
    
    import random
    mood_list = telugu_music.get(emotion, telugu_music["neutral"])
    vid_id = random.choice(mood_list)
    
    # Remove channel/playlist prefixes if they were copied by mistake in research
    if "https" in vid_id: vid_id = vid_id.split("v=")[-1]
    
    embed_url = f"https://www.youtube.com/embed/{vid_id}?autoplay=1&mute=1&rel=0&origin=http://localhost:8501"
    search_url = f"https://www.youtube.com/results?search_query={search_queries.get(emotion, 'telugu+songs')}"
    
    return embed_url, search_url





# --- WebRTC Processor ---
class EmotionProcessor(VideoTransformerBase):
    def __init__(self):
        self.latest_emotion = "neutral"
        self.frame_count = 0
        self.history = [] # For temporal smoothing
        self.max_history = 15

    def transform(self, frame):
        img = frame.to_ndarray(format="bgr24")
        self.frame_count += 1
        
        # Process every 4th frame for responsiveness
        if self.frame_count % 4 != 0: 
            return img
        
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(gray, 1.3, 5) # Better face detection params
        
        current_frame_emotion = "neutral"
        
        for (x, y, w, h) in faces:
            cv2.rectangle(img, (x, y), (x+w, y+h), (142, 45, 226), 3) # Brand purple border
            
            # Crop and add padding
            roi_gray = gray[max(0, y-20):min(img.shape[0], y+h+20), 
                           max(0, x-20):min(img.shape[1], x+w+20)]
            
            # Helper to preprocess
            def preprocess(image):
                image = cv2.resize(image, (64, 64))
                image = image.astype(np.float32)
                # Normalization: improves accuracy significantly
                image = (image - 127.5) / 127.5
                image = image.reshape(1, 1, 64, 64)
                return image

            if session_ort:
                try:
                    roi = preprocess(roi_gray)
                    out = session_ort.run(None, {session_ort.get_inputs()[0].name: roi})
                    # Use softmax-like normalization if model output is raw scores
                    logits = out[0][0]
                    prob = np.exp(logits) / np.sum(np.exp(logits))
                    idx = np.argmax(prob)
                    
                    # Boost sensitivity for non-neutral emotions
                    if prob[0] < 0.6 and np.max(prob[1:]) > 0.15:
                        idx = np.argmax(prob[1:]) + 1
                        
                    current_frame_emotion = EMOTION_LABELS[idx]
                except Exception: 
                    pass
            else:
                smiles = smile_cascade.detectMultiScale(roi_gray, 1.8, 20)
                if len(smiles) > 0: current_frame_emotion = "happy"
            
            # Update history and apply smoothing
            self.history.append(current_frame_emotion)
            if len(self.history) > self.max_history:
                self.history.pop(0)
            
            from collections import Counter
            self.latest_emotion = Counter(self.history).most_common(1)[0][0]
            
            # Label overlay
            cv2.putText(img, self.latest_emotion.upper(), (x, y-15), 
                        cv2.FONT_HERSHEY_DUPLEX, 1.0, (255, 255, 255), 2)
            
        return img


# --- Main Layout ---
st.markdown("<h1 class='main-title'>Emotion Detection using AI</h1>", unsafe_allow_html=True)
st.markdown("<div class='subtitle'>Your AI-Powered Emotional Companion</div>", unsafe_allow_html=True)

# 1. INPUT SECTION
with st.container():
    col1, col2, col3 = st.columns(3)
    
    # --- Column 1: Visual (Face) ---
    with col1:
        st.markdown("<div class='glass-container'><h3>👁️ Visual Mood</h3>", unsafe_allow_html=True)
        ctx = webrtc_streamer(
            key="face_input",
            mode=WebRtcMode.SENDRECV,
            rtc_configuration=RTCConfiguration({"iceServers": [{"urls": ["stun:stun.l.google.com:19302"]}]}),
            video_processor_factory=EmotionProcessor,
            media_stream_constraints={"video": True, "audio": False},
            async_processing=True
        )
        
        if ctx and hasattr(ctx, "video_transformer") and ctx.video_transformer is not None:
            face_emo = ctx.video_transformer.latest_emotion
            st.session_state.face_emotion = face_emo
            st.metric("Face Detect", face_emo.capitalize() if face_emo else "Waiting...")
        else:
            st.metric("Face Detect", "Waiting...")

    # --- Column 2: Verbal (Text) ---
    with col2:
        st.markdown("<div class='glass-container'><h3>📝 Text Mood</h3>", unsafe_allow_html=True)
        user_text = st.text_area("How are you feeling right now?", height=100)
        if st.button("Analyze Text"):
            if user_text:
                blob = TextBlob(user_text)
                polarity = blob.sentiment.polarity
                if polarity > 0.1: t_emo = "happy"
                elif polarity < -0.1: t_emo = "sad"
                else: t_emo = "neutral"
                st.session_state.text_emotion = t_emo
                st.success(f"Detected: {t_emo.capitalize()}")
        st.markdown("</div>", unsafe_allow_html=True)

    # --- Column 3: Vocal (Voice) ---
    with col3:
        st.markdown("<div class='glass-container'><h3>🎙️ Vocal Mood</h3>", unsafe_allow_html=True)
        if st.button("Record Voice (3s)"):
            try:
                import pyaudio # Check if installed
                r = sr.Recognizer()
                with sr.Microphone() as source:
                    status_box = st.info("Listening...")
                    try:
                        audio = r.listen(source, timeout=3, phrase_time_limit=3)
                        status_box.success("Processing...")
                        text = r.recognize_google(audio)
                        st.write(f"You said: '{text}'")
                        blob = TextBlob(text)
                        polarity = blob.sentiment.polarity
                        if polarity > 0.1: v_emo = "happy"
                        elif polarity < -0.1: v_emo = "sad"
                        else: v_emo = "neutral"
                        st.session_state.voice_emotion = v_emo
                    except Exception as e:
                        status_box.error(f"Error: {str(e)}")
            except ImportError:
                st.error("🎙️ **Voice Recording Unavailable**: The `PyAudio` library is missing. To fix this on Windows, try running: `pip install pipwin` and then `pipwin install pyaudio` in your terminal.")
            except Exception as e:
                st.error(f"❌ **Microphone Error**: {str(e)}")

        
        if st.session_state.voice_emotion:
            st.metric("Voice Detect", st.session_state.voice_emotion.capitalize())
        st.markdown("</div>", unsafe_allow_html=True)

st.divider()

# 2. DECISION SECTION
# Calculate Consensus Mood
emotions = [e for e in [st.session_state.face_emotion, st.session_state.text_emotion, st.session_state.voice_emotion] if e]
if emotions:
    from collections import Counter
    c = Counter(emotions)
    detected_mood = c.most_common(1)[0][0]
    st.session_state.current_mood = detected_mood
    
    st.markdown(f"<h2 style='text-align: center; color: white; margin-bottom: 20px;'>We sense you are feeling: <span style='color: #89f7fe;'>{detected_mood.upper()}</span></h2>", unsafe_allow_html=True)
    
    # Preference Dialog
    if not st.session_state.final_playlist_mood:
        col_buttons = st.columns([1, 1, 1]) # Centered buttons
        with col_buttons[0]:
            pass
        with col_buttons[1]:
            col_a, col_b = st.columns(2)
            with col_a:
                if st.button(f"🎵 Play {detected_mood.capitalize()} Music"):
                    st.session_state.user_intent = 'match'
                    st.session_state.final_playlist_mood = detected_mood
                    st.rerun()
            with col_b:
                # Determine opposite mood
                uplift_map = {"sad": "happy", "angry": "calm", "fear": "confident", "neutral": "energetic", "happy": "celebration"}
                target = uplift_map.get(detected_mood, "happy")
                if st.button(f"✨ Play {target.capitalize()} Music"):
                    st.session_state.user_intent = 'uplift'
                    st.session_state.final_playlist_mood = target
                    st.rerun()
        with col_buttons[2]:
            pass

# 3. DASHBOARD SECTION (Only if music is selected)
if st.session_state.final_playlist_mood:
    st.markdown("---")
    
    # Use columns to align the Player and the Game Zone
    dashboard_cols = st.columns([1.5, 1]) # 60% Music, 40% Games
    
    with dashboard_cols[0]:
        st.markdown(f"<div class='glass-container'><h3>🎵 AI Jukebox: {st.session_state.final_playlist_mood.capitalize()}</h3>", unsafe_allow_html=True)
        embed_url, search_url = get_youtube_embed(st.session_state.final_playlist_mood)
        
        # Display the video with clearer error handling
        components.html(f"""
            <div style="background: #000; border-radius: 15px; position: relative; overflow: hidden;">
                <iframe width="100%" height="450" src="{embed_url}" 
                frameborder="0" allow="accelerometer; autoplay; clipboard-write; encrypted-media; gyroscope; picture-in-picture" 
                allowfullscreen style="z-index: 1;"></iframe>
            </div>
        """, height=460)
        
        # Fallback section
        st.markdown(f"""
            <div style='text-align: center; margin-top: 10px; background: rgba(0,0,0,0.4); padding: 15px; border-radius: 15px;'>
                <p style='color: #89f7fe; font-weight: 600; margin-bottom: 5px;'>🎥 Native Player not Loading?</p>
                <p style='color: #b3b3b3; font-size: 0.85rem; margin-bottom: 15px;'>Some music videos restrict embedding on private sites. <b>Click below to launch your mood's full collection:</b></p>
                <a href="{search_url}" target="_blank" style="text-decoration: none;">
                    <button style="background: linear-gradient(135deg, #ff00cc 0%, #3333ff 100%); color: white; border: none; padding: 12px 25px; border-radius: 12px; font-weight: 700; cursor: pointer; box-shadow: 0 5px 15px rgba(255, 0, 204, 0.4);">
                        🔥 OPEN TELUBU {st.session_state.final_playlist_mood.upper()} COLLECTION
                    </button>
                </a>
            </div>
        """, unsafe_allow_html=True)
        st.markdown("</div>", unsafe_allow_html=True)


    
    with dashboard_cols[1]:
        st.markdown("<div class='glass-container'><h3>🎮 Interactive Zone</h3>", unsafe_allow_html=True)
        tab1, tab2 = st.tabs(["❌⭕ Game", "🃏 AI Joker"])
        
        with tab1:
            games.tic_tac_toe()
            
        with tab2:
            games.ai_joker()
        st.markdown("</div>", unsafe_allow_html=True)

# Footer
st.markdown("---")
st.markdown("<p style='text-align: center; color: rgba(255,255,255,0.5); font-size: 0.9em;'>Powered by AI Emotion Detection | IDP Project</p>", unsafe_allow_html=True)
