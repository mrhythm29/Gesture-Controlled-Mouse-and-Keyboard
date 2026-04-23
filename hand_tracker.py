
import cv2
import mediapipe as mp


class HandTracker:
  
    # Landmark IDs we care about most
    WRIST        = 0
    INDEX_TIP    = 8   # tip of index finger
    INDEX_MID    = 7   # middle joint of index finger
    MIDDLE_TIP   = 12  # tip of middle finger
    THUMB_TIP    = 4   # tip of thumb

    def __init__(self, max_hands: int = 1, detection_confidence: float = 0.8):
        self._mp_hands = mp.solutions.hands
        self._mp_draw  = mp.solutions.drawing_utils

        self.hands = self._mp_hands.Hands(
            max_num_hands=max_hands,
            min_detection_confidence=detection_confidence,
            min_tracking_confidence=0.7,
        )

        # Stores the raw landmark list after each call to find_hands()
        self.landmarks = []

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def find_hands(self, frame: "np.ndarray", draw: bool = True) -> "np.ndarray":
      
        # MediaPipe works in RGB
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = self.hands.process(rgb)

        self.landmarks = []  # reset each frame

        if results.multi_hand_landmarks:
            for hand_lms in results.multi_hand_landmarks:
                if draw:
                    self._mp_draw.draw_landmarks(
                        frame, hand_lms, self._mp_hands.HAND_CONNECTIONS
                    )
                self.landmarks.append(hand_lms)

        return frame

    def get_landmark_position(
        self, frame: "np.ndarray", hand_index: int = 0, landmark_id: int = 0
    ) -> tuple[int, int] | None:
        
        if not self.landmarks:
            return None

        h, w = frame.shape[:2]
        lm = self.landmarks[hand_index].landmark[landmark_id]
        x = int(lm.x * w)
        y = int(lm.y * h)
        return x, y

    def fingers_up(self, hand_index: int = 0) -> list[bool]:
        
        if not self.landmarks:
            return [False] * 5

        lm = self.landmarks[hand_index].landmark

        # Landmark IDs for each finger: [tip, pip]
        finger_pairs = [
            (4,  3),   # Thumb   – special case handled below
            (8,  6),   # Index
            (12, 10),  # Middle
            (16, 14),  # Ring
            (20, 18),  # Pinky
        ]

        up = []
        for i, (tip_id, pip_id) in enumerate(finger_pairs):
            if i == 0:
                # Thumb: compare x-coordinates (works for mirrored frame)
                up.append(lm[tip_id].x > lm[pip_id].x)
            else:
                up.append(lm[tip_id].y < lm[pip_id].y)

        return up
