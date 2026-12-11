import pickle
import cv2
import mediapipe as mp
import numpy as np
from tensorflow.keras.models import load_model

import time
import threading
from collections import deque
import os
from gtts import gTTS
import pygame
pygame.mixer.init()


rf_model = pickle.load(open("model.p", "rb"))['model']
lstm_model = load_model("lstm_model.h5")

MEMORY_FILE = "adaptive_memory.pkl"

if os.path.exists(MEMORY_FILE):
    adaptive_memory = pickle.load(open(MEMORY_FILE, "rb"))
else:
    adaptive_memory = {}

last_learned = None


rf_labels = {
    0:'A',1:'B',2:'Next',3:'C',4:'D',5:'E',6:'F',7:'G',
    8:'H',9:'I',10:'K',11:'L',12:'M',13:'N',14:'O',
    15:'P',16:'Q',17:'R',18:'S',19:'T',20:'U',21:'V',
    22:'W',23:'X',24:'Y',26:'SPACE',27:'BACKSPACE'
}

lstm_labels = {0:"J",1:"THANK YOU",2:"Z"}


def speak_text(text):
    def run():
        filename = f"tts_{int(time.time())}.mp3"

        tts = gTTS(text=text, lang='en')
        tts.save(filename)

        pygame.mixer.music.load(filename)
        pygame.mixer.music.play()


        while pygame.mixer.music.get_busy():
            time.sleep(0.1)

        pygame.mixer.music.unload()
        os.remove(filename)

    threading.Thread(target=run, daemon=True).start()

MAX_MEMORY = 80
MIN_SAMPLES = 10
OUTLIER_THRESHOLD = 5
FALLBACK_THRESHOLD = 0.12
HARD_REJECT_DIST = 0.4


def save_memory():
    pickle.dump(adaptive_memory, open(MEMORY_FILE, "wb"))

def get_prototype(label):
    return np.mean(adaptive_memory[label], axis=0)


def get_threshold(label):
    if len(adaptive_memory[label]) < 2:
        return float('inf') 
    samples = np.array(adaptive_memory[label])
    prototype = np.mean(samples, axis=0)
    dists = np.linalg.norm(samples - prototype, axis=1)
    return np.mean(dists) + 2 * np.std(dists)  
def update_memory(label, features):
    global last_learned

    if label not in adaptive_memory:
        adaptive_memory[label] = []

    if len(adaptive_memory[label]) >= MIN_SAMPLES:
        prototype = get_prototype(label)
        dist = np.linalg.norm(features - prototype)
        if dist > OUTLIER_THRESHOLD:
            print(f"[REJECTED] {label}")
            return

    adaptive_memory[label].append(features)
    last_learned = (label, features)

    if len(adaptive_memory[label]) > MAX_MEMORY:
        adaptive_memory[label].pop(0)

    save_memory()
    print(f"[ADDED] {label}: {len(adaptive_memory[label])}")

def adaptive_predict(features):
    best_label = None
    best_dist = float('inf')

    for label in adaptive_memory:
        if len(adaptive_memory[label]) < MIN_SAMPLES:
            continue

        prototype = get_prototype(label)
        dist = np.linalg.norm(features - prototype)
        threshold = get_threshold(label)

        if dist < threshold and dist < best_dist:
            best_dist = dist
            best_label = label

    if best_label is None or best_dist > HARD_REJECT_DIST:
        return None, None

    return best_label, best_dist


current_text = ""
candidate_label = ""
confirmed_label = ""
candidate_features = None
last_action = ""
adaptive_active = False

last_time_added = 0
ADD_DELAY = 0.8

prediction_buffer = deque(maxlen=10)
CONFIDENCE_THRESHOLD = 0.4
STABILITY_COUNT = 5

cap = cv2.VideoCapture(0)
mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils
hands = mp_hands.Hands(max_num_hands=1)

sequence = deque(maxlen=80)
SEQ_LEN = 80

mode = "static"
movement_history = []


DYNAMIC_THRESHOLD = 0.01        
INSTANT_DYNAMIC_THRESHOLD = 0.03  
STATIC_THRESHOLD = 0.01   
cooldown_counter = 0
COOLDOWN_FRAMES = 3


# MAIN LOOP

while True:

    data_aux = []
    x_, y_ = [], []

    ret, frame = cap.read()
    if not ret:
        print("[ERROR] Camera feed lost.")
        break

    H, W, _ = frame.shape
    results = hands.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))

    label = ""
    confidence = 0.0

    if results.multi_hand_landmarks:
        for hand_landmarks in results.multi_hand_landmarks:

            mp_drawing.draw_landmarks(frame, hand_landmarks,
                                      mp_hands.HAND_CONNECTIONS)

            for lm in hand_landmarks.landmark:
                x_.append(lm.x)
                y_.append(lm.y)

            for lm in hand_landmarks.landmark:
                data_aux.append(lm.x - min(x_))
                data_aux.append(lm.y - min(y_))

        features = np.asarray(data_aux)

    
   
        if np.mean(features) < 0.01:
            cv2.imshow("ASL Recognition", frame)
            if cv2.waitKey(1) & 0xFF == 27:
                break
            continue

        sequence.append(features)

        if len(sequence) > 5:
            seq_list = list(sequence)
            movement = np.mean(np.abs(np.diff(seq_list, axis=0)))
            movement_history.append(movement)

            if len(movement_history) > 5:
                movement_history = movement_history[-5:]

            avg_movement = np.mean(movement_history)


            if mode == "static":
                if movement > INSTANT_DYNAMIC_THRESHOLD or avg_movement > DYNAMIC_THRESHOLD:
                    mode = "dynamic"

            elif mode == "dynamic":
                if avg_movement < STATIC_THRESHOLD:
                    cooldown_counter += 1
                else:
                    cooldown_counter = 0

                if cooldown_counter >= COOLDOWN_FRAMES:
                    mode = "static"
                    sequence.clear()
                    cooldown_counter = 0

        
            if mode == "static":
                probs = rf_model.predict_proba([features])[0]
                sorted_probs = np.sort(probs)[::-1]
                model_conf = sorted_probs[0]
                margin = sorted_probs[0] - sorted_probs[1]

                if margin < 0.15:
                    label = ""
                    confidence = 0.0
                else:
                    pred_class = rf_model.predict([features])[0]
                    model_label = rf_labels.get(int(pred_class), "")
                    adaptive_active = any(
                        len(v) >= MIN_SAMPLES for v in adaptive_memory.values()
                    )

                    if not adaptive_active:
                        label = model_label
                        confidence = model_conf
                    else:
                        adaptive_label, adaptive_dist = adaptive_predict(features)

                        if adaptive_label is not None:
                            threshold = get_threshold(adaptive_label)
                            adaptive_conf = max(0.0, min(1.0, 1 - (adaptive_dist / threshold)))

                            if adaptive_label == model_label:
                                # both agree — easy win
                                label = model_label
                                confidence = max(model_conf, adaptive_conf)

                            elif model_conf >= 0.6:
                                
                                label = model_label
                                confidence = model_conf

                            else:
                               
                                label = adaptive_label
                                confidence = adaptive_conf
                        else:
                            label = model_label
                            confidence = model_conf

            elif mode == "dynamic" and len(sequence) >= SEQ_LEN:
                input_data = np.expand_dims(list(sequence), axis=0)
                pred = lstm_model.predict(input_data, verbose=0)
                confidence = float(np.max(pred))
                label = lstm_labels.get(int(np.argmax(pred)), "")

        
        if label != "" and confidence >= CONFIDENCE_THRESHOLD:
            prediction_buffer.append(label)
            most_common = max(set(prediction_buffer), key=prediction_buffer.count)

            if prediction_buffer.count(most_common) >= STABILITY_COUNT:
                stable_label = most_common
            else:
                stable_label = ""
        else:
            stable_label = ""

        current_time = time.time()

    
        if stable_label != "" and (current_time - last_time_added > ADD_DELAY):

            if stable_label not in ["Next", "SPACE", "BACKSPACE"]:
                candidate_label = stable_label
                candidate_features = features  
                last_action = f"Detected: {stable_label}"

            elif stable_label == "Next":
                if candidate_label != "" and candidate_features is not None: 
                    current_text += candidate_label
                    confirmed_label = candidate_label
                    update_memory(candidate_label, candidate_features) 
                    last_action = f"Confirmed: {candidate_label}"
                    candidate_label = ""
                    candidate_features = None  

            elif stable_label == "BACKSPACE":
                if current_text:
                    current_text = current_text[:-1]
                if last_learned is not None:
                    lbl, _ = last_learned
                    if lbl in adaptive_memory and adaptive_memory[lbl]:
                        adaptive_memory[lbl].pop()
                        if len(adaptive_memory[lbl]) == 0:
                            del adaptive_memory[lbl]
                        save_memory()
                last_action = "Deleted"

            elif stable_label == "SPACE":
                if current_text:
                    speak_text(current_text)
                    current_text = ""
                    confirmed_label = ""
                    candidate_label = ""
                    last_action = "Spoken"

            last_time_added = current_time

        # DRAW BOX
        if len(x_) > 0:
            x1 = int(min(x_) * W) - 10
            y1 = int(min(y_) * H) - 10
            x2 = int(max(x_) * W) + 10
            y2 = int(max(y_) * H) + 10
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 0, 0), 3)
            cv2.putText(frame, label, (x1, y1 - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 0), 3)


    # DISPLAY
   
    cv2.putText(frame, f"Mode: {mode.upper()}", (50, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (200, 100, 0), 2)
    cv2.putText(frame, f"Word: {current_text}", (50, 80),
                cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 0, 0), 3)
    cv2.putText(frame, f"Candidate: {candidate_label}", (50, 130),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
    cv2.putText(frame, f"Confirmed: {confirmed_label}", (50, 170),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 150, 0), 2)
    cv2.putText(frame, f"Action: {last_action}", (50, 210),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (50, 50, 50), 2)
    cv2.putText(frame, f"Confidence: {confidence:.2f}", (50, 250),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 100, 200), 2)

    if len(adaptive_memory) > 0 and 'features' in dir():
        best_disp_label = None
        best_disp_dist = float('inf')
        for lbl in adaptive_memory:
            if len(adaptive_memory[lbl]) < MIN_SAMPLES:
                continue
            proto = get_prototype(lbl)
            dist = np.linalg.norm(features - proto)
            if dist < best_disp_dist:
                best_disp_dist = dist
                best_disp_label = lbl

        if best_disp_label is not None:
            threshold_disp = get_threshold(best_disp_label)
            adaptive_conf_disp = min(1.0, 1 - (best_disp_dist / threshold_disp))
            cv2.putText(frame, f"Adaptive: {best_disp_label} ({adaptive_conf_disp:.2f})",
                        (50, 330), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 200, 100), 2)
        else:
            cv2.putText(frame, "Adaptive: inactive (< MIN_SAMPLES)", (50, 330),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (100, 100, 100), 2)
    else:
        cv2.putText(frame, "Adaptive: no memory", (50, 330),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (100, 100, 100), 2)
    cv2.putText(frame, f"Adaptive Classes: {len(adaptive_memory)}", (50, 290),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (100, 0, 100), 2)

    cv2.imshow("ASL Recognition", frame)

    if cv2.waitKey(1) & 0xFF == 27:
        break


save_memory()
cap.release()
cv2.destroyAllWindows()

