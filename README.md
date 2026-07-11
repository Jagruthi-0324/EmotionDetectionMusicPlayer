# Face Emotion Music Recommendation App

A real-time browser-based AI application that detects facial emotions via webcam and recommends music playlists.

## Features
-   **Real-time Emotion Detection**: Uses `onnxruntime` with the lightweight `ferplus` model to detect Happy, Sad, Angry, Neutral, Surprise, Fear, and Disgust.
-   **Face Detection**: Uses OpenCV Haar Cascades for fast real-time face tracking.
-   **Live Video Feed**: Powered by `streamlit-webrtc`.
-   **Smart Music Recommendation**: Automatically opens a curated YouTube playlist based on your mood.
-   **Stability Check**: Ensures the emotion is stable for 3 seconds before searching, preventing accidental triggers.

## Installation

1.  **Install Python**: Ensure you have Python 3.8+ installed.
2.  **Install Dependencies**:
    ```bash
    pip install -r requirements.txt
    ```
    *Note: The first run will download a small (~10MB) emotion detection model.*

## Running the App

1.  Navigate to the project directory:
    ```bash
    cd "c:\Users\Sneha\OneDrive\Desktop\IDP PROJECT"
    ```
2.  Run the Streamlit app:
    ```bash
    streamlit run app.py
    ```
3.  The app will open in your default browser (usually http://localhost:8501).
4.  Click **Start** to enable the camera.
5.  Allow browser permission for the webcam.

## Troubleshooting

-   **Camera not working**: Ensure no other app is using the webcam (Zoom, Teams, etc.).
-   **Slow detection**: The app utilizes CPU for detection. If it's too slow, the app automatically skips every other frame to maintain responsiveness.
-   **Model Download**: Ensure you have internet connection on first run to download the ONNX model.
-   **Popup Blocker**: If the YouTube tab doesn't open, check if your browser is blocking popups from localhost. Allow popups for the site.
