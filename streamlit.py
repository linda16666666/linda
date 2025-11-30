import streamlit as st
import cv2
import mediapipe as mp
import numpy as np
import pickle

# ============= 1) تحميل المودل والسكيلر =============
with open("sign_model.pkl", "rb") as f:
    letters_model = pickle.load(f)

with open("scaler.pkl", "rb") as f:
    letters_scaler = pickle.load(f)

# ============= 2) إعداد MediaPipe =============
mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils

def extract_features_from_landmarks(hand_landmarks):
    """تحويل 21 نقطة (x,y,z) إلى فيكتور 63 قيمة."""
    features = []
    for lm in hand_landmarks.landmark:
        features.extend([lm.x, lm.y, lm.z])
    return np.array(features, dtype=np.float32)

# ============= 3) واجهة Streamlit =============
st.title("Linda Sign Assistant – Streamlit Live Demo")

st.write("✅ هذا فقط ديمو بسيط للحروف مع الكاميرا داخل Streamlit.")
st.write("📷 فعل الخيار تحت لتشغيل الكاميرا:")

run = st.checkbox("Start camera")

# مكان نعرض فيه الفيديو
frame_window = st.image([])
# مكان نعرض فيه الحرف الحي
live_letter_text = st.markdown("**Live letter:** `-`")

# نفتح الكاميرا
cap = cv2.VideoCapture(0)

# نجهز MediaPipe once
with mp_hands.Hands(
    max_num_hands=1,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7
) as hands:

    while run:
        ret, frame = cap.read()
        if not ret:
            st.error("Camera error. تأكد أن الكاميرا شغالة.")
            break

        # نقلب الصورة عشان تصير مثل المرآة
        frame = cv2.flip(frame, 1)

        # نجهز نسخة لـ MediaPipe
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        result = hands.process(rgb)

        predicted_label = "-"

        if result.multi_hand_landmarks:
            hand_landmarks = result.multi_hand_landmarks[0]

            # نرسم اليد على الفريم
            mp_drawing.draw_landmarks(
                frame, hand_landmarks, mp_hands.HAND_CONNECTIONS
            )

            # نطلع الخصائص
            features = extract_features_from_landmarks(hand_landmarks)
            features_scaled = letters_scaler.transform([features])
            pred_label = letters_model.predict(features_scaled)[0]
            predicted_label = str(pred_label)

            # نكتب الحرف على الفريم نفسه
            cv2.putText(
                frame,
                f"Letter: {predicted_label}",
                (10, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                1.0,
                (0, 255, 255),
                2
            )

        else:
            predicted_label = "-"

        # نحدّث النص في واجهة Streamlit
        live_letter_text.markdown(f"**Live letter:** `{predicted_label}`")

        # نعرض الفريم في Streamlit (لازم RGB)
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        frame_window.image(frame_rgb)

# لما يتوقف الـ run (تشيلين الصح من Start camera)
cap.release()