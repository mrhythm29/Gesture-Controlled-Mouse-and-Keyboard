import cv2
import numpy as np
import pyautogui
import time

from hand_tracker import HandTracker

# Keys layout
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


def draw_keyboard(frame):
    key_positions = []

    for i, row in enumerate(keys):
        x_offset = start_x  # 🔥 reset per row

        for key in row:

            # width set
            if key == "SPACE":
                w = key_w * 5
            elif key == "BACK":
                w = key_w * 2
            else:
                w = key_w

            x = x_offset
            y = start_y + i * (key_h + 10)

            cv2.rectangle(frame, (x, y), (x + w, y + key_h), (0, 225, 150), 2)
            cv2.putText(frame, key, (x + 10, y + 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (200, 255, 200), 2)

            key_positions.append((key, x, y, w))

            # 🔥 move next key position
            x_offset += w + 10

    return key_positions


def main():
    typed_text = ""
    cap = cv2.VideoCapture(0)
    tracker = HandTracker()

    last_click_time = 0

    while True:
        success, frame = cap.read()
        frame = cv2.flip(frame, 1)

        frame = tracker.find_hands(frame)

        index_pos = tracker.get_landmark_position(frame, landmark_id=HandTracker.INDEX_TIP)
        middle_pos = tracker.get_landmark_position(frame, landmark_id=HandTracker.MIDDLE_TIP)

        key_positions = draw_keyboard(frame)

        if index_pos and middle_pos:
            ix, iy = index_pos
            mx, my = middle_pos

            cv2.circle(frame, (ix, iy), 12, (0,255,255), cv2.FILLED)

            dist = np.hypot(ix - mx, iy - my)

            for key, x, y, w in key_positions:
                if x < ix < x + w and y < iy < y + key_h:

                    cv2.rectangle(frame, (x, y), (x + w, y + key_h), (0,255,0), cv2.FILLED)
                    cv2.putText(frame, key, (x + 10, y + 40),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 2)

                    if dist < 40 and time.time() - last_click_time > 0.5:
                        if key == "SPACE":
                            pyautogui.press("space")
                            typed_text += " "
                        elif key == "BACK":
                            pyautogui.press("backspace")
                            typed_text = typed_text[:-1]
                        else:
                            pyautogui.press(key.lower())
                            typed_text += key
                        print(key)
                        last_click_time = time.time()
        # Draw text box
        cv2.rectangle(frame, (50, 20), (1000, 80), (0, 0, 0), cv2.FILLED)

        # Show typed text
        cv2.putText(frame, typed_text, (60, 60),
            cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        cv2.imshow("Virtual Keyboard", frame)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()