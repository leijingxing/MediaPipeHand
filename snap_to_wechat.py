import os
import time
import subprocess

import cv2
import numpy as np
try:
    from PIL import ImageFont, ImageDraw, Image as PILImage
except Exception:
    ImageFont = None
    ImageDraw = None
    PILImage = None
from mediapipe.tasks import python as mp_tasks
from mediapipe.tasks.python import vision
from mediapipe import Image as MpImage, ImageFormat


WECHAT_ENV = "WECHAT_EXE"
COMMON_WECHAT_PATHS = [
    r"C:\Program Files (x86)\Tencent\WeChat\WeChat.exe",
    r"C:\Program Files\Tencent\WeChat\WeChat.exe",
]
MODEL_ENV = "HAND_LANDMARKER_TASK"
DEFAULT_MODEL_PATH = os.path.join(
    os.path.dirname(__file__), "hand_landmarker.task"
)
MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/"
    "hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task"
)


HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20),
    (0, 17),
]
FONT_CANDIDATES = [
    r"C:\Windows\Fonts\msyh.ttc",
    r"C:\Windows\Fonts\msyh.ttf",
    r"C:\Windows\Fonts\simhei.ttf",
    r"C:\Windows\Fonts\simsun.ttc",
]


def find_wechat_exe():
    env_path = os.environ.get(WECHAT_ENV)
    if env_path and os.path.exists(env_path):
        return env_path
    for path in COMMON_WECHAT_PATHS:
        if os.path.exists(path):
            return path
    return None


def is_wechat_running():
    try:
        result = subprocess.run(
            ["tasklist", "/FI", "IMAGENAME eq WeChat.exe"],
            capture_output=True,
            text=True,
            check=False,
        )
        return "WeChat.exe" in result.stdout
    except Exception:
        return False


def open_wechat():
    if is_wechat_running():
        return True
    exe = find_wechat_exe()
    if not exe:
        print(
            "未找到 WeChat.exe。请设置环境变量 WECHAT_EXE 为完整路径，"
            "例如：C:\\Program Files (x86)\\Tencent\\WeChat\\WeChat.exe"
        )
        return False
    subprocess.Popen([exe])
    return True


def resolve_model_path():
    env_path = os.environ.get(MODEL_ENV)
    if env_path and os.path.exists(env_path):
        return env_path
    if os.path.exists(DEFAULT_MODEL_PATH):
        return DEFAULT_MODEL_PATH
    print("未找到手势模型文件。")
    print("请下载并保存到：")
    print(f"  {DEFAULT_MODEL_PATH}")
    print("或者设置环境变量为完整路径：")
    print(f"  {MODEL_ENV}=C:\\path\\to\\hand_landmarker.task")
    print(f"模型下载地址：{MODEL_URL}")
    return None


def normalized_distance(landmarks, idx_a, idx_b, idx_scale_a=0, idx_scale_b=9):
    ax, ay = landmarks[idx_a].x, landmarks[idx_a].y
    bx, by = landmarks[idx_b].x, landmarks[idx_b].y
    sx, sy = landmarks[idx_scale_a].x, landmarks[idx_scale_a].y
    tx, ty = landmarks[idx_scale_b].x, landmarks[idx_scale_b].y
    dist = ((ax - bx) ** 2 + (ay - by) ** 2) ** 0.5
    scale = ((sx - tx) ** 2 + (sy - ty) ** 2) ** 0.5
    if scale <= 1e-6:
        return dist
    return dist / scale


def is_finger_extended(landmarks, tip_idx, pip_idx):
    return landmarks[tip_idx].y < landmarks[pip_idx].y


def classify_gestures(landmarks):
    index_up = is_finger_extended(landmarks, 8, 6)
    middle_up = is_finger_extended(landmarks, 12, 10)
    ring_up = is_finger_extended(landmarks, 16, 14)
    pinky_up = is_finger_extended(landmarks, 20, 18)
    thumb_up = landmarks[4].y < landmarks[2].y

    gestures = []

    if index_up and middle_up and not ring_up and not pinky_up:
        gestures.append("比耶")
    if thumb_up and not index_up and not middle_up and not ring_up and not pinky_up:
        gestures.append("点赞")
    if index_up and middle_up and ring_up and pinky_up and thumb_up:
        gestures.append("张开手掌")

    return gestures


def draw_landmarks(frame, landmarks):
    h, w = frame.shape[:2]
    for a, b in HAND_CONNECTIONS:
        ax, ay = int(landmarks[a].x * w), int(landmarks[a].y * h)
        bx, by = int(landmarks[b].x * w), int(landmarks[b].y * h)
        cv2.line(frame, (ax, ay), (bx, by), (0, 255, 0), 2)
    for lm in landmarks:
        x, y = int(lm.x * w), int(lm.y * h)
        cv2.circle(frame, (x, y), 3, (0, 255, 0), -1)


def draw_text(frame, text, origin, font_size=32, color=(0, 255, 0)):
    if ImageFont is None or ImageDraw is None or PILImage is None:
        cv2.putText(
            frame,
            text,
            origin,
            cv2.FONT_HERSHEY_SIMPLEX,
            1.0,
            color,
            2,
            cv2.LINE_AA,
        )
        return

    font_path = None
    for cand in FONT_CANDIDATES:
        if os.path.exists(cand):
            font_path = cand
            break
    if not font_path:
        cv2.putText(
            frame,
            text,
            origin,
            cv2.FONT_HERSHEY_SIMPLEX,
            1.0,
            color,
            2,
            cv2.LINE_AA,
        )
        return

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    img = PILImage.fromarray(rgb)
    draw = ImageDraw.Draw(img)
    font = ImageFont.truetype(font_path, font_size)
    draw.text(origin, text, font=font, fill=(color[2], color[1], color[0]))
    frame[:] = cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)


def main():
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        raise RuntimeError("无法打开摄像头。")

    model_path = resolve_model_path()
    if not model_path:
        return

    base_options = mp_tasks.BaseOptions(model_asset_path=model_path)
    options = vision.HandLandmarkerOptions(
        base_options=base_options,
        num_hands=1,
        running_mode=vision.RunningMode.VIDEO,
        min_hand_detection_confidence=0.6,
        min_hand_presence_confidence=0.6,
        min_tracking_confidence=0.6,
    )

    close_thresh = 0.32
    open_thresh = 0.48
    snap_window_s = 0.5
    cooldown_s = 2.0
    last_snap_time = 0.0
    pending_close_time = None
    gesture_cooldown_s = 1.5
    last_gesture_time = {}

    with vision.HandLandmarker.create_from_options(options) as landmarker:
        while True:
            ok, frame = cap.read()
            if not ok:
                break

            frame = cv2.flip(frame, 1)
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_image = MpImage(image_format=ImageFormat.SRGB, data=rgb)
            timestamp_ms = int(time.time() * 1000)
            result = landmarker.detect_for_video(mp_image, timestamp_ms)

            status_text = "未检测到手"
            now = time.time()

            if result.hand_landmarks:
                hand_landmarks = result.hand_landmarks[0]
                draw_landmarks(frame, hand_landmarks)

                dist = normalized_distance(
                    hand_landmarks, idx_a=4, idx_b=12
                )

                if dist < close_thresh:
                    if pending_close_time is None:
                        pending_close_time = now
                    status_text = "拇指中指靠近"
                elif dist > open_thresh and pending_close_time is not None:
                    if now - pending_close_time <= snap_window_s:
                        if now - last_snap_time >= cooldown_s:
                            if open_wechat():
                                last_snap_time = now
                                status_text = "响指：打开微信"
                    pending_close_time = None
                else:
                    status_text = f"距离 {dist:.2f}"

                gestures = classify_gestures(hand_landmarks)
                for gesture in gestures:
                    last_time = last_gesture_time.get(gesture, 0.0)
                    if now - last_time >= gesture_cooldown_s:
                        print(f"{time.strftime('%H:%M:%S')} {gesture}")
                        last_gesture_time[gesture] = now

            draw_text(frame, status_text, (20, 10), font_size=32)
            cv2.imshow("响指开微信", frame)
            if cv2.waitKey(1) & 0xFF == 27:
                break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
