"""
L-Frame Polaroid Cam
---------------------
Open the webcam, make an 'L' shape with each hand (thumb + index finger out,
other three fingers curled — like a director framing a shot). Bring the two
'L' corners to opposite corners of the photo you want, hold still for a
moment, and a 3-2-1 countdown captures a black & white polaroid-style photo.

"""

# --------------------------------------------------------------------- Imports ---
# ACCESS FILE
import os
# IMPORT SSL CERTIFICATE (FOR SECURING HTTPS CONNECTIONS ON MACOS)
import ssl
# DOWNLOAD MODEL FROM INTERNET
import urllib.request
# ACCESS CAMERA
import cv2
# POLAROID CANVAS
import numpy as np

# HAND LANDMARK DETECTION
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision

# ACCESS TIME
import time
from datetime import datetime


# ALLOW ACCESS CAMERA FOR MACOS SSL CERTIFICATE ISSUES 
try:
    import certifi
    SSL_CONTEXT = ssl.create_default_context(cafile=certifi.where())
except ImportError:
    SSL_CONTEXT = ssl.create_default_context()
    

# ---------------------------------------------------------------- Config ---
# FIND DEFULT CAMERA
CAM_INDEX = 0
# COUNTDOWN SECONDS BEFORE TAKING PHOTO
COUNTDOWN_SECONDS = 3
# TIME TO HOLD HANDS STILL BEFORE COUNTDOWN STARTS
HOLD_SECONDS = 0.8      
# PIXEL TOLERANCE FOR HANDS MOVEMENT DURING HOLDING
STABILITY_PX = 35 
# MINIMUM SIZE OF THE FRAMING BOX (TO AVOID ACCIDENTAL SMALL BOXES)
MIN_BOX_W, MIN_BOX_H = 140, 140
# OUTPUT DIRECTORY FOR POLAROID PHOTOS
OUTPUT_DIR = "polaroid_shots"

# POLAROID FRAME DIMENSIONS
BORDER = 28
BOTTOM_BORDER = 130

# MODEL DOWNLOAD URL AND LOCAL PATH
MODEL_PATH = "hand_landmarker.task"
MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
    "hand_landmarker/float16/latest/hand_landmarker.task"
)

# Standard 21-point MediaPipe hand skeleton, used only for the on-screen drawing.
HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20),
    (0, 17),
]

# Create output directory if it doesn't exist
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ------------------------------------------------------------ Model Download ---
def ensure_model():
    # Download the hand landmark model if it doesn't exist locally
    if os.path.exists(MODEL_PATH):
        return
    try:
        # DOWNLOAD MODEL FROM GOOGLE STORAGE
        with urllib.request.urlopen(MODEL_URL, context=SSL_CONTEXT) as resp, open(MODEL_PATH, "wb") as f:
            f.write(resp.read())
        print("Done.")
    except Exception as e:
        print(f"\nCould not download the model ({e}).")
        # CLOSE PROGRAM IF MODEL DOWNLOAD FAILS
        raise SystemExit(1)


# ------------------------------------------------------------- Gestures ---

# สูตรระยะห่างพื้นฐาน (Pythagoras) ใช้วัดระยะระหว่างจุด 2 จุดบนมือ (เช่น ปลายนิ้วกับข้อมือ)
def dist(a, b):
    return ((a.x - b.x) ** 2 + (a.y - b.y) ** 2) ** 0.5

# ตรวจสอบว่านิ้วที่กำหนด (tip) ยืดออกหรือไม่ โดยเปรียบเทียบระยะห่างจากข้อมือไปยังปลายนิ้วกับระยะห่างจากข้อมือไปยังข้อพับของนิ้ว (pip)
def finger_extended(lm, tip, pip, wrist):
    return dist(wrist, lm[tip]) > dist(wrist, lm[pip]) * 1.15

# ตรวจสอบว่านิ้วหัวแม่มือยืดออกหรือไม่ โดยเปรียบเทียบระยะห่างจากข้อมือไปยังปลายนิ้วหัวแม่มือกับระยะห่างจากข้อมือไปยังข้อพับของนิ้วหัวแม่มือ
def thumb_extended(lm, wrist):
    return dist(wrist, lm[4]) > dist(wrist, lm[3]) * 1.1

# ตรวจสอบว่ามืออยู่ในรูปตัว 'L' หรือไม่ โดยตรวจสอบว่านิ้วหัวแม่มือและนิ้วชี้ยืดออก ในขณะที่นิ้วกลาง นิ้วนาง และนิ้วก้อยงอ
def is_l_shape(lm):
    wrist = lm[0]
    index_ext = finger_extended(lm, 8, 6, wrist)
    middle_ext = finger_extended(lm, 12, 10, wrist)
    ring_ext = finger_extended(lm, 16, 14, wrist)
    pinky_ext = finger_extended(lm, 20, 18, wrist)
    return thumb_extended(lm, wrist) and index_ext and not middle_ext and not ring_ext and not pinky_ext


# ตำแหน่งจุดที่ MediaPipe ให้มาเป็นค่า normalized (0.0–1.0 เทียบกับขนาดภาพ) ฟังก์ชันนี้แปลงกลับเป็นพิกเซลจริงบนภาพ โดยดึงจุดปลายนิ้วชี้ (landmark index 8) มาใช้เป็น "มุม" ของกรอบ
def index_tip_px(lm, w, h):
    tip = lm[8]
    return int(tip.x * w), int(tip.y * h)

# DRAW HAND SKELETON ON SCREEN CONNECTING LANDMARKS WITH LINES AND CIRCLES
def draw_hand(frame, lm, w, h, color):
    # Convert normalized landmarks to pixel coordinates
    pts = [(int(p.x * w), int(p.y * h)) for p in lm]
    # Draw lines between connected landmarks and circles at each landmark
    for a, b in HAND_CONNECTIONS:
        # Draw anti-aliased lines for smoother appearance
        cv2.line(frame, pts[a], pts[b], color, 1, cv2.LINE_AA)
    # Draw circles at each landmark point
    for p in pts:
        #  Draw filled circles with anti-aliasing for better visual quality
        cv2.circle(frame, p, 3, color, -1, cv2.LINE_AA)


# -------------------------------------------------------------- Polaroid ---

def make_polaroid(photo_bgr):
    # FILTER PHOTO TO BLACK & WHITE, ADD WHITE BORDER AND BOTTOM CAPTION
    gray = cv2.cvtColor(photo_bgr, cv2.COLOR_BGR2GRAY)
    gray_bgr = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    h, w = gray_bgr.shape[:2]

    # CREATE A WHITE CANVAS LARGER THAN THE PHOTO TO ADD BORDERS
    canvas = np.full((h + BORDER * 2 + BOTTOM_BORDER, w + BORDER * 2, 3), 255, dtype=np.uint8)
    canvas[BORDER:BORDER + h, BORDER:BORDER + w] = gray_bgr

    # ADD DATE CAPTION AT THE BOTTOM OF THE POLAROID
    caption = datetime.now().strftime("%d.%m.%Y")
    font = cv2.FONT_HERSHEY_SCRIPT_SIMPLEX
    text_size = cv2.getTextSize(caption, font, 1.0, 2)[0]
    
    # CENTER THE TEXT
    tx = (canvas.shape[1] - text_size[0]) // 2
    ty = h + BORDER + (BOTTOM_BORDER + text_size[1]) // 2
    cv2.putText(canvas, caption, (tx, ty), font, 1.0, (40, 40, 40), 2, cv2.LINE_AA)
    return canvas


# ------------------------------------------------------------------ Main ---

def main():
    # DOWLOAD MODEL
    ensure_model()

    # OPEN CAMERA
    cap = cv2.VideoCapture(CAM_INDEX)
    
    if not cap.isOpened():
        print("Could not open the webcam.")
        return

    # CREATE HAND LANDMARKER + DETECTION HANDS (MUST BE 2 FOR FRAMING)
    base_options = mp_python.BaseOptions(model_asset_path=MODEL_PATH)
    options = mp_vision.HandLandmarkerOptions(
        base_options=base_options,
        num_hands=2,
        running_mode=mp_vision.RunningMode.VIDEO,
        min_hand_detection_confidence=0.7,
        min_hand_presence_confidence=0.6,
        min_tracking_confidence=0.6,
    )
    landmarker = mp_vision.HandLandmarker.create_from_options(options)

    # IDLE -> FRAMING -> COUNTDOWN -> RESULT
    state = "IDLE"
    # CHECK IF BOX APPEAR
    box = None
    # CHECK IF BOX IS STABLE
    stable_box = None
    # CHECK IF BOX IS STABLE FOR START COUNTDOWN
    stable_since = None
    countdown_start = None
    
    # INITIALIZE VARIABLES
    result_img = None
    # FRAME INDEX FOR SIMULATED TIMESTAMP (MS)
    frame_idx = 0

    print("Make an 'L' shape with each hand (thumb + index out) and bring them to")
    print("opposite corners of the photo you want. Hold still to start the countdown.")
    print("Press 'r' to reset, 'q' to quit.")

    # MAIN LOOP TO READ FRAMES FROM CAMERA AND PROCESS HAND LANDMARKS
    while True:
        # READ FRAME FROM CAMERA (CHECK IF CAMERA IS OPEN)
        ok, frame = cap.read()
        # IF CAMERA READ FAILS, BREAK THE LOOP
        if not ok:
            break
        # MIRROR THE FRAME FOR A MORE NATURAL SELFIE VIEW (LIKE LOOKING IN A MIRROR)
        frame = cv2.flip(frame, 1)
        # GET FRAME DIMENSIONS
        h, w = frame.shape[:2]
        # INITIALIZE CORNERS LIST TO STORE DETECTED 'L' HAND POSITIONS
        corners = []
        # PROCESS HAND LANDMARKS ONLY IF STATE IS IDLE OR FRAMING (NOT DURING COUNTDOWN OR RESULT)
        if state in ("IDLE", "FRAMING"):
            # OpenCV เก็บสีภาพเป็นลำดับ BGR (Blue-Green-Red) แต่ MediaPipe ต้องการ RGB (Red-Green-Blue) บรรทัดนี้แปลงลำดับ channel สีให้ตรงกับที่ MediaPipe ต้องการ ถ้าไม่แปลง สีจะเพี้ยนและโมเดลตรวจจับผิดพลาด
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            # ห่อ array ภาพ (rgb) ให้กลายเป็น object ชนิด mp.Image ที่ MediaPipe เข้าใจ ระบุ format เป็น SRGB บอกชนิดข้อมูลสีให้ชัดเจน — เป็นขั้นตอนบังคับก่อนส่งภาพเข้าโมเดล
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            # สร้าง timestamp สำหรับ frame ปัจจุบัน (ในหน่วยมิลลิวินาที) โดยสมมติว่า frame rate ประมาณ 30 fps (1 frame ทุก 33 ms) เพื่อให้ MediaPipe รู้ว่าภาพนี้อยู่ในลำดับเวลาใด
            timestamp_ms = frame_idx * 33
            # เพิ่ม frame index สำหรับ frame ถัดไป
            frame_idx += 1
            # print(f"Processing frame {frame_idx} at timestamp {timestamp_ms} ms")
            # เรียกใช้โมเดล MediaPipe เพื่อตรวจจับ landmark ของมือในภาพปัจจุบัน (mp_image) โดยส่ง timestamp ของ frame ปัจจุบันไปด้วย
            detection_result = landmarker.detect_for_video(mp_image, timestamp_ms)
            
            # ตรวจสอบ landmark ของมือที่ตรวจพบในภาพปัจจุบัน (detection_result.hand_landmarks) ว่ามีมือที่เป็นรูปตัว 'L' หรือไม่ ถ้าเจอ จะบันทึกตำแหน่งมุมของ 'L' ลงใน list corners และวาด skeleton ของมือด้วยสีส้ม (0, 200, 255) ถ้าไม่ใช่ 'L' จะวาด skeleton ด้วยสีเทา (120, 120, 120) เพื่อให้ผู้ใช้เห็นว่ามือไม่ได้อยู่ในท่าที่ถูกต้อง
            for lm in detection_result.hand_landmarks:
                if is_l_shape(lm):
                    corners.append(index_tip_px(lm, w, h))
                    draw_hand(frame, lm, w, h, (0, 200, 255))
                else:
                    draw_hand(frame, lm, w, h, (120, 120, 120))
                    
        # else: frame is locked (COUNTDOWN/RESULT) — skip hand tracking entirely,
        # no detection, no skeleton drawn, hands are free to move out of frame.
        
        # CLEAR STATUS MESSAGE
        status = ""

        # IF STATE IS IDLE, WAIT FOR TWO 'L' HANDS TO BE DETECTED TO START FRAMING
        if state == "IDLE":
            status = "show two 'L' hands to set the frame"
            if len(corners) == 2:
                state = "FRAMING"

        
        if state == "FRAMING":
            # CHECK IF 2 'L' HANDS ARE DEtECTED
            if len(corners) == 2:
                x1, y1 = corners[0]
                x2, y2 = corners[1]
                # CREATE A BOX
                box = (min(x1, x2), min(y1, y2), max(x1, x2), max(y1, y2))
                # CALCULATE BOX WIDTH AND HEIGHT
                bw, bh = box[2] - box[0], box[3] - box[1]
                # CHECK IF BOX IS BIG ENOUGH
                if bw < MIN_BOX_W or bh < MIN_BOX_H:
                    status = "move hands further apart"
                    stable_box, stable_since = None, None
                else:
                    status = "framing... hold still"
                    # CHECK IF BOX IS STABLE (NOT MOVING) FOR HOLD_SECONDS BEFORE STARTING COUNTDOWN
                    if stable_box is None or (
                        abs(box[0] - stable_box[0]) > STABILITY_PX or
                        abs(box[1] - stable_box[1]) > STABILITY_PX or
                        abs(box[2] - stable_box[2]) > STABILITY_PX or
                        abs(box[3] - stable_box[3]) > STABILITY_PX
                    ):
                        # IF BOX MOVES TOO MUCH, RESET TIMER
                        stable_box, stable_since = box, time.time()
                    # START COUNTDOWN IF BOX IS STABLE
                    elif time.time() - stable_since >= HOLD_SECONDS:
                        # START COUNTDOWN
                        state = "COUNTDOWN"
                        countdown_start = time.time()
            else:
                state = "IDLE"
                stable_box, stable_since = None, None

        if state == "COUNTDOWN":
            # LOCK THE BOX AND COUNTDOWN TO TAKE PHOTO
            box = stable_box
            # CALCULATE REMAINING TIME FOR COUNTDOWN
            remaining = COUNTDOWN_SECONDS - (time.time() - countdown_start)
            if remaining <= 0:
                # แตกค่าพิกัดกรอบออกมาเป็น 4 ตัวแปรแยก เตรียมใช้ตัดภาพ
                x1, y1, x2, y2 = box
                # CROP THE IMG TO THE BOX, (x1, y1) IS TOP-LEFT, (x2, y2) IS BOTTOM-RIGHT
                x1, y1 = max(0, x1), max(0, y1)
                x2, y2 = min(w, x2), min(h, y2)
                
                """
                ตัดเอาเฉพาะส่วนของภาพในกรอบนั้นออกมา (numpy slicing — [y1:y2, x1:x2] คือเลือกแถวและคอลัมน์ของ array)
                .copy() ทำสำเนาแยกออกมาต่างหาก ไม่ใช้อ้างอิงข้อมูลร่วมกับภาพต้นฉบับ กันปัญหาถ้าเผลอไปแก้ไขภาพต้นฉบับทีหลังแล้วกระทบ crop ไปด้วย
                """
                crop = frame[y1:y2, x1:x2].copy()
                
                # CREATE POLAROID IMAGE FROM CROPPED PHOTO
                result_img = make_polaroid(crop)
                # SAVE POLAROID IMAGE TO OUTPUT DIRECTORY WITH TIMESTAMPED FILENAME
                fname = datetime.now().strftime("polaroid_%Y%m%d_%H%M%S.png")
                # SAVE IMG TO FOLDER
                cv2.imwrite(os.path.join(OUTPUT_DIR, fname), result_img)
                state = "RESULT"
            else:
                # DISPLAY COUNTDOWN MESSAGE ON SCREEN
                status = f"frame locked! get ready... {int(remaining) + 1}"

        # DRAW BOX AROUND FRAMING AREA IF IN FRAMING OR COUNTDOWN STATE
        if box and state in ("FRAMING", "COUNTDOWN"):
            color = (0, 255, 255) if state == "FRAMING" else (0, 255, 0)
            cv2.rectangle(frame, (box[0], box[1]), (box[2], box[3]), color, 2)

        if state == "RESULT":
            status = "saved! press 'r' for another, 'q' to quit"

        cv2.putText(frame, status, (20, 36), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2, cv2.LINE_AA)
        cv2.imshow("L-Frame Polaroid Cam", frame)
        
        # SHOW THE POLAROID RESULT IMAGE IN A SEPARATE WINDOW IF AVAILABLE
        if state == "RESULT" and result_img is not None:
            cv2.imshow("Your Polaroid", result_img)

        # HANDLE KEYBOARD INPUT
        key = cv2.waitKey(1) & 0xFF
        # 'q' TO QUIT
        if key == ord('q'):
            break
        # 'r' TO RESET
        if key == ord('r'):
            state = "IDLE"
            # RESET VARIABLES
            box, stable_box, stable_since, result_img = None, None, None, None
            try:
                # CLOSE THE POLAROID RESULT WINDOW IF OPEN
                cv2.destroyWindow("Your Polaroid")
            except cv2.error:
                pass
    
    # RELEASE CAMERA AND CLOSE WINDOWS
    cap.release()
    # CLOSE HANDS LANDMARKER
    landmarker.close()
    # CLOSE ALL OPEN CV WINDOWS
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()