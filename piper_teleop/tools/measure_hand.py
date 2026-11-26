import math
import cv2
import mediapipe as mp

mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils


def dist(a, b):
    """Distance between two landmarks in the image."""
    return math.hypot(a.x - b.x, a.y - b.y)


cap = cv2.VideoCapture(0)
hands = mp_hands.Hands(max_num_hands=1,
                       min_detection_confidence=0.7,
                       min_tracking_confidence=0.5)

EDGE = -0.10           # palm_side when edge-on
NEUTRAL = 0.08         # half-width of the neutral zone around EDGE
EXIT = 0.37            # above this: palm facing camera, leave rotation mode
FULL_BACK = -0.40      # full speed toward the back
FULL_PALM = 0.30       # full speed toward the palm

rotating = False       # the latch: are we in rotation mode?


def rotation_command(palm_side):
    """Returns a rotation speed from -1 to 1 (0 = no rotation)."""
    global rotating

    # Switch the mode on or off
    if not rotating and abs(palm_side - EDGE) < NEUTRAL:
        rotating = True            # reached edge-on: enter
    elif rotating and palm_side > EXIT:
        rotating = False           # palm facing camera again: leave
    if not rotating:
        return 0.0

    # In rotation mode: joystick around the edge-on point
    if palm_side < EDGE - NEUTRAL:        # toward the back
        t = (EDGE - NEUTRAL - palm_side) / (EDGE - NEUTRAL - FULL_BACK)
        return -min(t, 1.0)
    if palm_side > EDGE + NEUTRAL:        # toward the palm
        t = (palm_side - EDGE - NEUTRAL) / (FULL_PALM - EDGE - NEUTRAL)
        return min(t, 1.0)
    return 0.0                             # neutral zone


while True:
    ok, frame = cap.read()
    if not ok:
        break
    frame = cv2.flip(frame, 1)
    results = hands.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))

    if results.multi_hand_landmarks:
        hand = results.multi_hand_landmarks[0]
        lm = hand.landmark
        mp_draw.draw_landmarks(frame, hand, mp_hands.HAND_CONNECTIONS)

        hand_size = dist(lm[0], lm[9])     # wrist to middle-finger base

        # Bend: hand length vs width, negative when the fingers point below the wrist
        length = dist(lm[0], lm[9]) / dist(lm[5], lm[17])
        bend = length if lm[9].y < lm[0].y else -length

        # Palm side: triangle wrist / index base / pinky base
        # positive = palm facing camera, ~0 = edge-on, negative = back of hand
        cross = ((lm[5].x - lm[0].x) * (lm[17].y - lm[0].y)
                 - (lm[5].y - lm[0].y) * (lm[17].x - lm[0].x))
        palm_side = cross / hand_size ** 2

        wrist_rotation = rotation_command(palm_side)

        # 1. Doorknob: angle of the knuckle line (index base -> pinky base), in degrees
        doorknob = math.degrees(math.atan2(lm[17].y - lm[5].y, lm[17].x - lm[5].x))

        # 2. Wrist turn: which side of the hand is closer to the camera
        wrist_turn = (lm[5].z - lm[17].z) / hand_size

        # 3. Palm facing down: is the middle-finger base closer or further than the wrist
        palm_down = (lm[9].z - lm[0].z) / hand_size

        # 4. Openness: average fingertip distance from the wrist
        openness = sum(dist(lm[0], lm[t]) for t in [8, 12, 16, 20]) / 4 / hand_size

        lines = [f'doorknob:   {doorknob:7.1f} deg',
                 f'wrist turn: {wrist_turn:7.2f}',
                 f'palm down:  {palm_down:7.2f}',
                 f'openness:   {openness:7.2f}',
                 f'palm side:  {palm_side:7.2f}',
                 f'wrist rotation: {wrist_rotation:7.2f}',
                 f'bend:       {bend:7.2f}',]
        for i, text in enumerate(lines):
            cv2.putText(frame, text, (10, 30 + 30 * i),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

    cv2.imshow('Hand measurements (q to quit)', frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()