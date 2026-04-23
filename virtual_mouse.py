import cv2
import numpy as np
import pyautogui
import time

from hand_tracker import HandTracker

WEBCAM_INDEX = 0
FRAME_W = 640
FRAME_H = 480

ACTIVE_LEFT = 0.15
ACTIVE_RIGHT = 0.85
ACTIVE_TOP = 0.15
ACTIVE_BOTTOM = 0.85

SMOOTHING = 5
CLICK_DISTANCE = 40
CLICK_COOLDOWN = 0.8


def map_range(value, in_min, in_max, out_min, out_max):
    value = max(in_min, min(value, in_max))
    fraction = (value - in_min) / (in_max - in_min)
    return out_min + fraction * (out_max - out_min)


def distance(p1, p2):
    return np.hypot(p1[0] - p2[0], p1[1] - p2[1])


def main():
    pyautogui.FAILSAFE = False
    pyautogui.PAUSE = 0

    screen_w, screen_h = pyautogui.size()

    cap = cv2.VideoCapture(WEBCAM_INDEX)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_W)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_H)

    tracker = HandTracker(max_hands=1, detection_confidence=0.8)

    smooth_x, smooth_y = screen_w // 2, screen_h // 2

    prev_y = 0
    scroll_sensitivity = 2

    last_click_time = 0
    last_right_click = 0

    zone_x1 = int(ACTIVE_LEFT * FRAME_W)
    zone_x2 = int(ACTIVE_RIGHT * FRAME_W)
    zone_y1 = int(ACTIVE_TOP * FRAME_H)
    zone_y2 = int(ACTIVE_BOTTOM * FRAME_H)

    while True:
        ok, frame = cap.read()
        if not ok:
            break

        frame = cv2.flip(frame, 1)
        frame = tracker.find_hands(frame, draw=True)

        index_pos = tracker.get_landmark_position(frame, landmark_id=HandTracker.INDEX_TIP)
        middle_pos = tracker.get_landmark_position(frame, landmark_id=HandTracker.MIDDLE_TIP)
        fingers = tracker.fingers_up()

        mode = "idle"

        if index_pos is not None and middle_pos is not None:
            ix, iy = index_pos
            mx, my = middle_pos

            index_up = fingers[1]
            middle_up = fingers[2]
            ring_up = fingers[3]

            # MOVE
            if index_up and not middle_up:
                mode = "move"

                target_x = map_range(ix, zone_x1, zone_x2, 0, screen_w)
                target_y = map_range(iy, zone_y1, zone_y2, 0, screen_h)

                smooth_x += (target_x - smooth_x) / SMOOTHING
                smooth_y += (target_y - smooth_y) / SMOOTHING

                pyautogui.moveTo(int(smooth_x), int(smooth_y))
                cv2.circle(frame, (ix, iy), 10, (0, 255, 0), cv2.FILLED)

                prev_y = 0

            # RIGHT CLICK (3 fingers)
            elif index_up and middle_up and ring_up:
                mode = "right click"

                now = time.time()
                if now - last_right_click > 1:
                    pyautogui.rightClick()
                    last_right_click = now

            # CLICK + SCROLL
            elif index_up and middle_up:
                mode = "click/scroll"

                cv2.circle(frame, (ix, iy), 10, (0, 255, 255), cv2.FILLED)
                cv2.circle(frame, (mx, my), 10, (0, 255, 255), cv2.FILLED)
                cv2.line(frame, (ix, iy), (mx, my), (0, 255, 255), 2)

                tip_dist = distance(index_pos, middle_pos)

                # CLICK
                if tip_dist < CLICK_DISTANCE:
                    now = time.time()
                    if now - last_click_time > CLICK_COOLDOWN:
                        pyautogui.click()
                        last_click_time = now

                    prev_y = 0

                # SCROLL
                else:
                    if prev_y != 0:
                        scroll_amount = (prev_y - iy) * scroll_sensitivity
                        pyautogui.scroll(int(scroll_amount))

                    prev_y = iy

        cv2.rectangle(frame, (zone_x1, zone_y1), (zone_x2, zone_y2),
                      (100, 100, 255), 1)

        cv2.putText(frame, f"Mode: {mode}", (10, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 200, 0), 2)

        cv2.imshow("Virtual Mouse", frame)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()