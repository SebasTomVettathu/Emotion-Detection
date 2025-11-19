import cv2
from deepface import DeepFace
import pyttsx3
import threading
import time

# Global shared states
current_emotion = "Analyzing...."
emotion_lock = threading.Lock()
last_detect_time = 0  # store time when new emotion was detected
EMOTION_DISPLAY_DURATION = 3.0  # show text for 1 sec only


def analyze_emotion(frame):
    """Function to run DeepFace analysis in a background thread."""
    global current_emotion, last_detect_time
    try:
        results = DeepFace.analyze(frame, actions=['emotion'], enforce_detection=False)
        new_emotion = results[0]['dominant_emotion']

        # Update shared emotion safely
        with emotion_lock:
            current_emotion = new_emotion
            last_detect_time = time.time()  # timestamp new detection
            pyttsx3.speak(new_emotion)

    except:
        with emotion_lock:
            current_emotion = ""
            last_detect_time = time.time()


# --- Webcam setup ---
cap = cv2.VideoCapture(0)

window_name = "Emotion Recognition"
cv2.namedWindow(window_name, cv2.WINDOW_AUTOSIZE)

last_analysis_time = time.time()
ANALYSIS_INTERVAL = 3   # analyze once every 3 seconds

while True:
    key, img = cap.read()
    if not key:
        break

    # --- Display logic ---
    with emotion_lock:
        # Show emotion only for limited time after detection
        if time.time() - last_detect_time < EMOTION_DISPLAY_DURATION:
            display_emotion = current_emotion
        else:
            display_emotion = ""  # hide old emotion

    # Draw emotion text (only when fresh)
    cv2.putText(img, display_emotion, (100, 100),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 0, 0), 2)

    cv2.imshow(window_name, img)

    # --- Background analysis trigger ---
    thread_alive = any(t.is_alive() for t in threading.enumerate() if t.name == "DeepFaceThread")

    if not thread_alive and (time.time() - last_analysis_time) > ANALYSIS_INTERVAL:
        frame_copy = img.copy()
        analysis_thread = threading.Thread(
            target=analyze_emotion,
            args=(frame_copy,),
            name="DeepFaceThread"
        )
        analysis_thread.start()
        last_analysis_time = time.time()

    # Exit keys
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break
    if cv2.getWindowProperty(window_name, cv2.WND_PROP_VISIBLE) < 1:
        break

# Cleanup
cap.release()
cv2.destroyAllWindows()
