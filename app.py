import os
import numpy as np
import sounddevice as sd
import scipy.io.wavfile as wav
import librosa
import streamlit as st
import requests
from dotenv import load_dotenv

st.set_page_config(
    page_title="AI Singing Coach",
    layout="centered"
)

st.markdown("""
<style>
 @import url('https://fonts.googleapis.com/css2?family=Poppins:wght@500;600;700&display=swap');
.stApp {
    background: #f4f6fb;
}
            
.app-card {
    background: white;
    padding: 24px;
    border-radius: 18px;
    box-shadow: 0 6px 18px rgba(0,0,0,0.06);
}

.header {
    background: linear-gradient(90deg, #6a5cff, #8f7cff);
    padding: 24px;
    border-radius: 20px;
    color: white;
    margin-bottom: 32px;
    box-shadow: 0px 0px 2px 1px white; 
}

.header h1 {
    display:flex; 
    justify-content: center; 
    margin: 0;
    font-size: 2.5rem;
    color: black; 
    font-family: 'Poppins'; 
}

.header p {
    display:flex; 
    justify-content: center; 
    margin: 6px 0 0;
    opacity: 0.9;
    font-family: 'Poppins'; 
    
}

.ref-card {
    background: linear-gradient(180deg, #ffffff 0%, #f9fafb 100%);
    border-radius: 16px;
    padding: 16px;
    height: 30.7vh; 
    box-shadow: 0px 0px 2px 1px white; 
}

.ref-header {
    display: flex;
    align-items: center;
    justify-content: space-between;
}

.ref-title {
    color: #0f172a;
    font-weight: 600;
    font-size: 1.15rem;
}

.ref-badge {
    background: #e0e7ff;
    color: #3730a3;
    font-size: 1rem;
    padding: 4px 8px;
    border-radius: 999px;
}

.ref-meta {
    color: #475569;
    font-size: 0.85rem;
    margin-top: 6px;
}

.waveform {
    height: 32px;
    border-radius: 8px;
    background: linear-gradient(
        90deg,
        #c7d2fe 0%,
        #818cf8 50%,
        #c7d2fe 100%
    );
    opacity: 0.6;
    margin: 12px 0;
}

.ref-footer {
    display: flex;
    align-items: center;
    gap: 8px;
    color: #475569;
    font-size: 0.85rem;
}
        
.right-header{ 
    background: linear-gradient(9deg, #f2f2f7 0%, #ffffff 100%);
    padding: 24px;
    border-radius: 20px;
    margin-bottom: 20px;
    box-shadow: 0px 0px 2px 1px white; 
    height: 30.5vh; 
}
            
.right-header h3{
    display:flex; 
    justify-content: center; 
    font-size: 2.5rem; 
    font-family: 'Poppins'; 
}

.right-header p{
    display:flex; 
    justify-content: center; 
    font-size: 1.5rem; 
    font-family: 'Poppins'; 
}
            
.right-header:hover, .ref-card:hover{
    transform: scale(1,1); 
    box-shadow: 0 10px 20px rgba(0, 0, 0, 0.3);
}
        
button {
    background-color: #6a5cff !important;
    color: black !important;
    border-radius: 14px !important;
    height: 3em !important;
    font-size: 1.05em !important;
    padding: 25px; 
}
</style>
""", unsafe_allow_html=True)


load_dotenv()
ELEVEN_API_KEY = os.getenv("ELEVEN_API_KEY")

SAMPLE_RATE = 44100
RECORD_SECONDS = 10 

def record_audio(filename):
    st.info("🎙️ Recording...")
    audio = sd.rec(
        int(RECORD_SECONDS * SAMPLE_RATE),
        samplerate=SAMPLE_RATE,
        channels=1
    )
    sd.wait()
    wav.write(filename, SAMPLE_RATE, audio)
    st.success("✅ Recording complete")
    st.info("Recording Stopped")

def extract_pitch(filepath):
    y, sr = librosa.load(filepath)
    pitches, magnitudes = librosa.piptrack(y=y, sr=sr)

    pitch_values = []
    for t in range(pitches.shape[1]):
        idx = magnitudes[:, t].argmax()
        pitch = pitches[idx, t]
        if pitch > 0:
            pitch_values.append(pitch)

    return np.array(pitch_values)

def analyze_singing(user_pitch, ref_pitch):
    min_len = min(len(user_pitch), len(ref_pitch))
    diff = user_pitch[:min_len] - ref_pitch[:min_len]
    avg_diff = np.mean(diff)

    if avg_diff > 25:
        return "You are singing sharp. Try relaxing and aiming slightly lower."
    elif avg_diff < -25:
        return "You are singing flat. Support your breath and aim slightly higher."
    else:
        return "Great job! Your pitch is very accurate."


def generate_voice_feedback(text):
    url = "https://api.elevenlabs.io/v1/text-to-speech/EXAVITQu4vr4xnSDxMaL"
    headers = {
        "xi-api-key": ELEVEN_API_KEY,
        "Content-Type": "application/json"
    }
    payload = {
        "text": text,
        "voice_settings": {
            "stability": 0.6,
            "similarity_boost": 0.7
        }
    }

    response = requests.post(url, json=payload, headers=headers)
    with open("feedback.mp3", "wb") as f:
        f.write(response.content)



#UI for Streamlit 
st.markdown("""
        <div class="header">
            <h1>🎤 AI Singing Coach</h1>
            <p>Train your pitch accuracy with real-time AI feedback</p>
        </div>
    """, unsafe_allow_html=True)

st.markdown('<div class="app-card">', unsafe_allow_html=True)

st.markdown("""
    <div class="upload-header"> 
        <h3 style="color:black">Upload a Reference Song</h3>  
        <p style="color:black">Make sure it is a .wav file. Best result is with a single voice and no background noise</p>
    </div>
""", unsafe_allow_html=True)

uploaded_ref = st.file_uploader(
    "reference song", 
    type=["wav"],
    label_visibility="collapsed" 
)

if uploaded_ref:
    with open("reference.wav", "wb") as f:
        f.write(uploaded_ref.read())
    st.success("Reference uploaded successfully")

left, right = st.columns([1, 2])

with left:
   st.container() 
   st.markdown("""
        <div class="ref-card">
            <div class="ref-title">🎼 Reference Vocal</div>
            <div class="ref-meta">Clean single-voice reference</div>
            <div class="waveform"></div>
            <div class="ref-footer">▶️ Duration: 10s</div>
        </div>
    """, unsafe_allow_html=True)


with right:
        st.markdown("""
            <div class="right-header"> 
                    <h3 style="color:grey;">Sing First</h3>
                    <p style="color:#0f172a;">Then lets Analyze Your Voice!</p>
            </div> 
        """, unsafe_allow_html=True) 


st.markdown('</div>', unsafe_allow_html=True)

record_col, info_col = st.columns([1, 2])

with record_col:
    record_clicked = st.button("🎙️ Start Recording")

with info_col:
    st.info("Recording lasts 10 seconds. Try to stay on pitch.")

if record_clicked:
    record_audio("user.wav")

    with st.spinner("Analyzing pitch..."):
        user_pitch = extract_pitch("user.wav")
        ref_pitch = extract_pitch("reference.wav")
        feedback_text = analyze_singing(user_pitch, ref_pitch)

    st.markdown('<div class="app-card">', unsafe_allow_html=True)
    st.subheader("📊 Pitch Feedback")
    st.write(feedback_text)

    st.line_chart({
        "Your Pitch 🎤": user_pitch[:200],
        "Reference 🎼": ref_pitch[:200]
    })
    st.markdown('</div>', unsafe_allow_html=True)

    generate_voice_feedback(feedback_text)

    st.markdown('<div class="app-card">', unsafe_allow_html=True)
    st.subheader("🗣️ AI Vocal Coach")
    st.audio("feedback.mp3")
    st.markdown('</div>', unsafe_allow_html=True)


