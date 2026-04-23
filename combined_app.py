import cv2
import numpy as np
import pyautogui
import time
from hand_tracker import HandTracker

# =====================
# CONFIG
# =====================
SMOOTHING = 5
CLICK_DISTANCE = 40
CLICK_COOLDOWN = 0.4
RIGHT_CLICK_COOLDOWN = 1

mode = "MOUSE"
typed_text = ""
last_switch_time = 0

# keyboard layout
keys = [
    ["Q","W","E","R","T","Y","U","I","O","P"],
    ["A","S","D","F","G","H","J","K","L"],
    ["Z","X","C","V","B","N","M"],
    ["SPACE","BACK"]
]

key_w = 60
key_h = 60
start_x = 50
start_y = 100


def distance(p1, p2):
    return np.hypot(p1[0]-p2[0], p1[1]-p2[1])


def map_range(val, in_min, in_max, out_min, out_max):
    val = max(in_min, min(val, in_max))
    return out_min + (val-in_min)*(out_max-out_min)/(in_max-in_min)


def draw_keyboard(frame):
    key_positions = []

    for i, row in enumerate(keys):
        x_offset = start_x

        for key in row:
            if key == "SPACE":
                w = key_w * 5
            elif key == "BACK":
                w = key_w * 2
            else:
                w = key_w

            x = x_offset
            y = start_y + i * (key_h + 10)

            cv2.rectangle(frame, (x,y), (x+w,y+key_h), (0,255,150), 2)
            cv2.putText(frame, key, (x+10,y+40),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (200,255,200), 2)

            key_positions.append((key,x,y,w))
            x_offset += w + 10

    return key_positions


def main():
    global mode, typed_text, last_switch_time

    pyautogui.FAILSAFE = False
    pyautogui.PAUSE = 0

    screen_w, screen_h = pyautogui.size()

    cap = cv2.VideoCapture(0)
    cap.set(3, 640)
    cap.set(4, 480)

    tracker = HandTracker(max_hands=1, detection_confidence=0.8)

    prev_x, prev_y = 0, 0
    prev_scroll_y = 0

    last_click_time = 0
    last_right_click = 0

    p_time = 0

    while True:
        success, frame = cap.read()
        if not success:
            continue

        frame = cv2.flip(frame, 1)
        frame = tracker.find_hands(frame)

        fingers = tracker.fingers_up()

        # 🔥 MODE SWITCH (5 fingers)
        if sum(fingers) == 5:
            if time.time() - last_switch_time > 1:
                mode = "KEYBOARD" if mode == "MOUSE" else "MOUSE"
                last_switch_time = time.time()

        index_pos = tracker.get_landmark_position(frame, landmark_id=HandTracker.INDEX_TIP)
        middle_pos = tracker.get_landmark_position(frame, landmark_id=HandTracker.MIDDLE_TIP)

        # =====================
        # MOUSE MODE
        # =====================
        if mode == "MOUSE":
            if index_pos and middle_pos:
                ix, iy = index_pos
                mx, my = middle_pos

                index_up = fingers[1]
                middle_up = fingers[2]
                ring_up = fingers[3]

                # MOVE
                if index_up and not middle_up:
                    x = map_range(ix, 100, 540, 0, screen_w)
                    y = map_range(iy, 100, 380, 0, screen_h)

                    smooth_x = prev_x + (x - prev_x) / SMOOTHING
                    smooth_y = prev_y + (y - prev_y) / SMOOTHING

                    pyautogui.moveTo(int(smooth_x), int(smooth_y))
                    prev_x, prev_y = smooth_x, smooth_y
                    prev_scroll_y = 0

                # RIGHT CLICK
                elif index_up and middle_up and ring_up:
                    if time.time() - last_right_click > RIGHT_CLICK_COOLDOWN:
                        pyautogui.rightClick()
                        last_right_click = time.time()

                # CLICK + SCROLL
                elif index_up and middle_up:
                    dist = distance(index_pos, middle_pos)

                    if dist < CLICK_DISTANCE:
                        if time.time() - last_click_time > CLICK_COOLDOWN:
                            pyautogui.click()
                            last_click_time = time.time()
                        prev_scroll_y = 0
                    else:
                        if prev_scroll_y != 0:
                            scroll = (prev_scroll_y - iy) * 2
                            pyautogui.scroll(int(scroll))
                        prev_scroll_y = iy

        # =====================
        # KEYBOARD MODE
        # =====================
        else:
            key_positions = draw_keyboard(frame)

            if index_pos and middle_pos:
                ix, iy = index_pos
                mx, my = middle_pos

                dist = distance(index_pos, middle_pos)

                for key, x, y, w in key_positions:
                    if x < ix < x+w and y < iy < y+key_h:

                        cv2.rectangle(frame, (x,y), (x+w,y+key_h), (0,255,0), cv2.FILLED)

                        if dist < CLICK_DISTANCE and time.time() - last_click_time > CLICK_COOLDOWN:

                            if key == "SPACE":
                                pyautogui.press("space")
                                typed_text += " "
                            elif key == "BACK":
                                pyautogui.press("backspace")
                                typed_text = typed_text[:-1]
                            else:
                                pyautogui.press(key.lower())
                                typed_text += key

                            last_click_time = time.time()

            # typing box
            cv2.rectangle(frame,(40,10),(1200,90),(20,20,20),cv2.FILLED)
            cv2.rectangle(frame,(40,10),(1200,90),(0,255,150),2)

            display_text = typed_text[-30:]

            cv2.putText(frame, display_text,(60,65),
                        cv2.FONT_HERSHEY_SIMPLEX,1,(0,255,200),2)

        # =====================
        # FPS + MODE UI
        # =====================
        c_time = time.time()
        fps = 1/(c_time - p_time + 1e-6)
        p_time = c_time

        cv2.putText(frame, f"MODE: {mode}", (10, 450),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0,255,150), 2)

        cv2.putText(frame, f"FPS: {int(fps)}", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,255,0), 2)

        cv2.imshow("Gesture System PRO", frame)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()