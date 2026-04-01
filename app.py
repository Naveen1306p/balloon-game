import cv2
import math
import random
import time
import threading
import os
import json
import urllib.request
from flask import Flask, render_template, request, redirect, url_for, session, Response, jsonify

# ── MediaPipe ─────────────────────────────────────────────────────────────────
MEDIAPIPE_AVAILABLE = False
MP_MODE = None

try:
    import mediapipe as mp
    if hasattr(mp, "solutions") and hasattr(mp.solutions, "hands"):
        MEDIAPIPE_AVAILABLE = True
        MP_MODE = "legacy"
        print("[MediaPipe] Legacy API")
    else:
        from mediapipe.tasks import python as _mp_tasks
        from mediapipe.tasks.python import vision as _mp_vision
        MEDIAPIPE_AVAILABLE = True
        MP_MODE = "tasks"
        print("[MediaPipe] Tasks API (0.10.x)")
except Exception as _e:
    print(f"[MediaPipe] Not available: {_e}")

# ── Flask ─────────────────────────────────────────────────────────────────────
app = Flask(__name__)
app.secret_key = "balloon_game_secret_2024"

LEADERBOARD_FILE = os.path.join(os.path.dirname(__file__), "leaderboard.json")

game_state = {
    "running":    False,
    "score":      0,
    "game_over":  False,
    "objects":    [],
    "particles":  [],
    "lock":       threading.Lock(),
    "last_spawn": 0,
    "frame":      None,
    "level":      1,
    "combo":      0,
    "last_pop":   0,
    "events":     [],   # ["pop", "bomb"] consumed by /status
    "lives":      3,
    "shield_active": False,
    "shield_end":    0,
    "powerups":   [],
    "last_powerup": 0,
}

BALLOON_COLORS = [
    (0, 0, 220), (0, 180, 0), (220, 0, 0),
    (0, 200, 200), (200, 0, 200), (0, 140, 255),
    (0, 220, 180), (180, 100, 0),
]
BALLOON_RADIUS = 35
BOMB_RADIUS    = 32
FRAME_W, FRAME_H = 800, 600

LEVELS = [
    {"score": 0,   "label": "Rookie",      "bomb_chance": 0.12, "max_speed": 5.0},
    {"score": 10,  "label": "Amateur",     "bomb_chance": 0.15, "max_speed": 6.0},
    {"score": 25,  "label": "Pro",         "bomb_chance": 0.18, "max_speed": 7.0},
    {"score": 50,  "label": "Expert",      "bomb_chance": 0.20, "max_speed": 8.0},
    {"score": 80,  "label": "Master",      "bomb_chance": 0.22, "max_speed": 9.5},
    {"score": 120, "label": "Legend",      "bomb_chance": 0.25, "max_speed": 11.0},
]

# ── Leaderboard ───────────────────────────────────────────────────────────────
def load_leaderboard():
    try:
        if os.path.exists(LEADERBOARD_FILE):
            with open(LEADERBOARD_FILE) as f:
                return json.load(f)
    except Exception:
        pass
    return []

def save_leaderboard(board):
    try:
        with open(LEADERBOARD_FILE, "w") as f:
            json.dump(board, f)
    except Exception:
        pass

def add_to_leaderboard(name, score, level_label):
    board = load_leaderboard()
    board.append({"name": name, "score": score, "level": level_label,
                  "date": time.strftime("%d %b %Y")})
    board = sorted(board, key=lambda x: x["score"], reverse=True)[:10]
    save_leaderboard(board)
    rank = next((i+1 for i, e in enumerate(board) if e["name"]==name and e["score"]==score), None)
    return rank, board

# ── MediaPipe helpers ─────────────────────────────────────────────────────────
def _ensure_model():
    path = os.path.join(os.path.dirname(__file__), "hand_landmarker.task")
    if not os.path.exists(path):
        url = ("https://storage.googleapis.com/mediapipe-models/"
               "hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task")
        print("[MediaPipe] Downloading model (~5 MB)...")
        try:
            urllib.request.urlretrieve(url, path)
            print("[MediaPipe] Model ready.")
        except Exception as e:
            print(f"[MediaPipe] Download failed: {e}")
            return None
    return path

def init_mediapipe():
    if not MEDIAPIPE_AVAILABLE:
        return None, None
    try:
        if MP_MODE == "legacy":
            hands_mod = mp.solutions.hands
            det = hands_mod.Hands(static_image_mode=False, max_num_hands=2,
                                  min_detection_confidence=0.6, min_tracking_confidence=0.5)
            return "legacy", det
        elif MP_MODE == "tasks":
            model_path = _ensure_model()
            if model_path is None:
                return None, None
            from mediapipe.tasks import python as mp_tasks
            from mediapipe.tasks.python import vision as mp_vision
            opts = mp_vision.HandLandmarkerOptions(
                base_options=mp_tasks.BaseOptions(model_asset_path=model_path),
                running_mode=mp_vision.RunningMode.VIDEO,
                num_hands=2,
                min_hand_detection_confidence=0.6,
                min_hand_presence_confidence=0.5,
                min_tracking_confidence=0.5,
            )
            return "tasks", mp_vision.HandLandmarker.create_from_options(opts)
    except Exception as e:
        print(f"[MediaPipe] Init error: {e}")
    return None, None

def get_finger_points(frame_rgb, mode, detector, ts_ms=0):
    pts = []
    if detector is None:
        return pts
    try:
        if mode == "legacy":
            res = detector.process(frame_rgb)
            if res.multi_hand_landmarks:
                for hl in res.multi_hand_landmarks:
                    lm = hl.landmark[8]
                    pts.append((int(lm.x * FRAME_W), int(lm.y * FRAME_H)))
        elif mode == "tasks":
            import mediapipe as mp2
            img = mp2.Image(image_format=mp2.ImageFormat.SRGB, data=frame_rgb)
            res = detector.detect_for_video(img, ts_ms)
            if res.hand_landmarks:
                for hand in res.hand_landmarks:
                    lm = hand[8]
                    pts.append((int(lm.x * FRAME_W), int(lm.y * FRAME_H)))
    except Exception as e:
        print(f"[detect] {e}")
    return pts

# ── Drawing ────────────────────────────────────────────────────────────────────
def draw_balloon(frame, obj):
    cx, cy = int(obj["x"]), int(obj["y"])
    r = BALLOON_RADIUS
    color = obj["color"]
    dark  = tuple(max(0, c - 60) for c in color)
    light = tuple(min(255, c + 80) for c in color)
    # Pulse size for special balloons
    if obj.get("special"):
        r = int(r * (1 + 0.1 * math.sin(time.time() * 8)))
        cv2.circle(frame, (cx, cy), r + 6, (255, 255, 100), 1)
    cv2.circle(frame, (cx, cy), r, color, -1)
    cv2.circle(frame, (cx, cy), r, dark, 2)
    cv2.circle(frame, (cx - r//4, cy - r//4), r//4, light, -1)
    kny = cy + r
    cv2.circle(frame, (cx, kny), 4, dark, -1)
    cv2.line(frame, (cx, kny+4), (cx+5, kny+22), dark, 1)
    cv2.line(frame, (cx+5, kny+22), (cx-3, kny+38), dark, 1)
    if obj.get("special"):
        cv2.putText(frame, "x2", (cx-10, cy+5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255,255,0), 2)

def draw_bomb(frame, obj):
    cx, cy = int(obj["x"]), int(obj["y"])
    r = BOMB_RADIUS
    cv2.circle(frame, (cx, cy), r, (30, 30, 30), -1)
    cv2.circle(frame, (cx, cy), r, (80, 80, 80), 2)
    cv2.circle(frame, (cx - r//4, cy - r//4), r//5, (90, 90, 90), -1)
    fuse = (cx + 10, cy - r - 12)
    cv2.line(frame, (cx+3, cy-r), fuse, (100, 80, 40), 2)
    # Flicker spark
    if int(time.time() * 8) % 2 == 0:
        cv2.circle(frame, fuse, 5, (0, 120, 255), -1)
    else:
        cv2.circle(frame, fuse, 4, (0, 200, 255), -1)
    cv2.putText(frame, "BOMB", (cx-22, cy+5),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 80, 80), 2)

def draw_powerup(frame, obj):
    cx, cy = int(obj["x"]), int(obj["y"])
    r = 28
    pulse = int(r * (1 + 0.15 * math.sin(time.time() * 6)))
    icons = {"shield": ("S", (100,200,255)), "slow": ("~", (100,255,150)),
             "multi": ("x3", (255,200,50))}
    label, color = icons.get(obj["kind"], ("?", (200,200,200)))
    cv2.circle(frame, (cx, cy), pulse, color, 2)
    cv2.circle(frame, (cx, cy), r, tuple(c//2 for c in color), -1)
    cv2.putText(frame, label, (cx - len(label)*7, cy+6),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2)

def draw_particles(frame, particles):
    alive = []
    for p in particles:
        p["x"] += p["vx"]
        p["y"] += p["vy"]
        p["vy"] += 0.3
        p["life"] -= 1
        if p["life"] > 0:
            alpha = p["life"] / p["max_life"]
            r = max(1, int(p["r"] * alpha))
            color = tuple(int(c * alpha) for c in p["color"])
            cv2.circle(frame, (int(p["x"]), int(p["y"])), r, color, -1)
            alive.append(p)
    return alive

def spawn_pop_particles(cx, cy, color):
    parts = []
    for _ in range(14):
        angle = random.uniform(0, math.pi * 2)
        speed = random.uniform(2, 7)
        parts.append({
            "x": cx, "y": cy,
            "vx": math.cos(angle) * speed,
            "vy": math.sin(angle) * speed - 2,
            "color": color, "r": random.randint(4, 10),
            "life": random.randint(12, 22), "max_life": 22
        })
    return parts

def draw_hud(frame, gs):
    score = gs["score"]
    lives = gs["lives"]
    combo = gs["combo"]
    level_info = get_level_info(score)
    level_label = level_info["label"]

    # Score panel
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (FRAME_W, 58), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.55, frame, 0.45, 0, frame)
    cv2.line(frame, (0, 58), (FRAME_W, 58), (60, 60, 80), 1)

    cv2.putText(frame, f"SCORE: {score}", (12, 38),
                cv2.FONT_HERSHEY_DUPLEX, 1.1, (255, 220, 50), 2)

    # Level badge
    cv2.putText(frame, f"LVL: {level_label}", (FRAME_W//2 - 70, 38),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (150, 220, 255), 2)

    # Lives hearts
    for i in range(3):
        color = (0, 80, 255) if i < lives else (50, 50, 50)
        hx = FRAME_W - 38 - i * 34
        cv2.putText(frame, "♥", (hx, 38), cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, 2)

    # Combo display
    if combo >= 3:
        txt = f"COMBO x{combo}!"
        color = (0, 255, 200) if combo < 6 else (0, 200, 255)
        cv2.putText(frame, txt, (FRAME_W//2 - 70, FRAME_H - 20),
                    cv2.FONT_HERSHEY_DUPLEX, 0.9, color, 2)

    # Shield indicator
    if gs.get("shield_active") and time.time() < gs["shield_end"]:
        remaining = int(gs["shield_end"] - time.time())
        cv2.rectangle(frame, (0, 0), (FRAME_W, FRAME_H), (100, 200, 255), 3)
        cv2.putText(frame, f"SHIELD: {remaining}s", (12, FRAME_H - 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (100, 200, 255), 2)

def draw_cursor(frame, fx, fy, combo=0):
    color = (255, 255, 255) if combo < 3 else (0, 255, 200) if combo < 6 else (0, 200, 255)
    r = 18 + min(combo, 8)
    cv2.circle(frame, (fx, fy), r, color, 2)
    cv2.circle(frame, (fx, fy), 5, (255, 220, 50), -1)
    if combo >= 3:
        cv2.circle(frame, (fx, fy), r + 6, color, 1)

# ── Game logic ────────────────────────────────────────────────────────────────
def get_level_info(score):
    lvl = LEVELS[0]
    for l in LEVELS:
        if score >= l["score"]:
            lvl = l
    return lvl

def spawn_object(score):
    info = get_level_info(score)
    base_speed = 2.5 + score * 0.07
    speed = min(base_speed, info["max_speed"])
    is_bomb = random.random() < info["bomb_chance"]
    is_special = (not is_bomb) and random.random() < 0.08
    return {
        "x":       float(random.randint(60, FRAME_W - 60)),
        "y":       float(-BALLOON_RADIUS),
        "speed":   speed,
        "is_bomb": is_bomb,
        "special": is_special,
        "color":   random.choice(BALLOON_COLORS),
        "wobble":  random.uniform(0, math.pi * 2),
        "id":      random.randint(0, 999999),
    }

def spawn_powerup():
    kinds = ["shield", "slow", "multi"]
    return {
        "x":    float(random.randint(60, FRAME_W - 60)),
        "y":    float(-30),
        "speed": 2.0,
        "kind": random.choice(kinds),
        "wobble": random.uniform(0, math.pi * 2),
    }

def process_frame(frame, mode, detector, ts_ms):
    frame = cv2.flip(frame, 1)
    frame = cv2.resize(frame, (FRAME_W, FRAME_H))
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    finger_pts = get_finger_points(rgb, mode, detector, ts_ms)

    with game_state["lock"]:
        if not game_state["running"] or game_state["game_over"]:
            draw_hud(frame, game_state)
            return frame

        now = time.time()
        score = game_state["score"]

        # Spawn interval shrinks with level
        interval = max(0.4, 1.3 - score * 0.015)
        if now - game_state["last_spawn"] > interval:
            game_state["objects"].append(spawn_object(score))
            game_state["last_spawn"] = now

        # Powerup spawn every 20s
        if now - game_state["last_powerup"] > 20 and score > 5:
            game_state["powerups"].append(spawn_powerup())
            game_state["last_powerup"] = now

        # Check shield expiry
        if game_state["shield_active"] and now > game_state["shield_end"]:
            game_state["shield_active"] = False

        # Slow effect
        slow_factor = 0.4 if game_state.get("slow_until", 0) > now else 1.0

        wt = now * 1.5
        survived, popped_count, popped_pts = [], 0, []

        for obj in game_state["objects"]:
            obj["y"] += obj["speed"] * slow_factor
            obj["x"] += math.sin(wt + obj["wobble"]) * 0.7
            hit = False
            for fx, fy in finger_pts:
                r = BOMB_RADIUS if obj["is_bomb"] else BALLOON_RADIUS
                if math.hypot(fx - obj["x"], fy - obj["y"]) < r + 14:
                    hit = True
                    if obj["is_bomb"]:
                        if game_state["shield_active"]:
                            game_state["shield_active"] = False
                            game_state["events"].append("shield_block")
                        else:
                            game_state["lives"] -= 1
                            game_state["events"].append("bomb")
                            if game_state["lives"] <= 0:
                                game_state["game_over"] = True
                                game_state["running"]   = False
                    else:
                        pts = 2 if obj["special"] else 1
                        popped_count += pts
                        popped_pts.append((int(obj["x"]), int(obj["y"]), obj["color"]))
                        game_state["events"].append("pop")
                    break
            if not hit and obj["y"] < FRAME_H + 80:
                survived.append(obj)

        # Combo logic
        if popped_count > 0:
            if now - game_state["last_pop"] < 1.5:
                game_state["combo"] += popped_count
            else:
                game_state["combo"] = popped_count
            game_state["last_pop"] = now
        elif now - game_state["last_pop"] > 2.0:
            game_state["combo"] = 0

        game_state["score"]   += popped_count
        game_state["objects"]  = survived

        # Spawn particles for popped balloons
        for px, py, col in popped_pts:
            game_state["particles"] += spawn_pop_particles(px, py, col)

        # Powerup collision
        pu_survived = []
        for pu in game_state["powerups"]:
            pu["y"] += pu["speed"] * slow_factor
            pu["x"] += math.sin(wt + pu["wobble"]) * 0.5
            hit = False
            for fx, fy in finger_pts:
                if math.hypot(fx - pu["x"], fy - pu["y"]) < 36:
                    hit = True
                    kind = pu["kind"]
                    if kind == "shield":
                        game_state["shield_active"] = True
                        game_state["shield_end"] = now + 8
                    elif kind == "slow":
                        game_state["slow_until"] = now + 6
                    elif kind == "multi":
                        game_state["score"] += 3
                    game_state["events"].append(f"powerup_{kind}")
                    break
            if not hit and pu["y"] < FRAME_H + 50:
                pu_survived.append(pu)
        game_state["powerups"] = pu_survived

        # Draw objects
        for obj in game_state["objects"]:
            draw_bomb(frame, obj) if obj["is_bomb"] else draw_balloon(frame, obj)
        for pu in game_state["powerups"]:
            draw_powerup(frame, pu)

        # Draw + update particles
        game_state["particles"] = draw_particles(frame, game_state["particles"])

        for fx, fy in finger_pts:
            draw_cursor(frame, fx, fy, game_state["combo"])

        draw_hud(frame, game_state)
    return frame

# ── Camera thread ─────────────────────────────────────────────────────────────
def camera_loop():
    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_W)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_H)
    cap.set(cv2.CAP_PROP_FPS, 30)
    mode, detector = init_mediapipe()
    ts_ms = 0
    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                time.sleep(0.05)
                continue
            ts_ms += 33
            processed = process_frame(frame, mode, detector, ts_ms)
            _, buf = cv2.imencode(".jpg", processed, [cv2.IMWRITE_JPEG_QUALITY, 82])
            game_state["frame"] = buf.tobytes()
            time.sleep(0.01)
    finally:
        cap.release()
        if detector and hasattr(detector, "close"):
            detector.close()

threading.Thread(target=camera_loop, daemon=True).start()

def generate_frames():
    while True:
        data = game_state.get("frame")
        if data:
            yield b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + data + b"\r\n"
        time.sleep(0.033)

# ── Routes ────────────────────────────────────────────────────────────────────
@app.route("/", methods=["GET", "POST"])
def index():
    if request.method == "POST":
        name = request.form.get("name", "").strip()
        age  = request.form.get("age",  "").strip()
        if name and age:
            session["name"] = name
            session["age"]  = age
            return redirect(url_for("welcome"))
    return render_template("index.html")

@app.route("/welcome")
def welcome():
    if "name" not in session:
        return redirect(url_for("index"))
    board = load_leaderboard()
    return render_template("welcome.html", name=session["name"], leaderboard=board)

@app.route("/game")
def game():
    if "name" not in session:
        return redirect(url_for("index"))
    with game_state["lock"]:
        game_state["running"]      = True
        game_state["game_over"]    = False
        game_state["score"]        = 0
        game_state["objects"]      = []
        game_state["particles"]    = []
        game_state["powerups"]     = []
        game_state["last_spawn"]   = time.time()
        game_state["last_powerup"] = time.time()
        game_state["combo"]        = 0
        game_state["last_pop"]     = 0
        game_state["lives"]        = 3
        game_state["shield_active"]= False
        game_state["shield_end"]   = 0
        game_state["events"]       = []
    return render_template("game.html", name=session["name"])

@app.route("/video_feed")
def video_feed():
    return Response(generate_frames(), mimetype="multipart/x-mixed-replace; boundary=frame")

@app.route("/status")
def status():
    with game_state["lock"]:
        events = list(game_state["events"])
        game_state["events"] = []
        level_info = get_level_info(game_state["score"])
        return jsonify({
            "game_over": game_state["game_over"],
            "score":     game_state["score"],
            "lives":     game_state["lives"],
            "combo":     game_state["combo"],
            "level":     level_info["label"],
            "events":    events,
        })

@app.route("/gameover")
def gameover():
    if "name" not in session:
        return redirect(url_for("index"))
    score = game_state["score"]
    level_info = get_level_info(score)
    rank, board = add_to_leaderboard(session["name"], score, level_info["label"])
    session["last_score"] = score
    return render_template("gameover.html", name=session["name"], score=score,
                           level=level_info["label"], rank=rank, leaderboard=board)

@app.route("/leaderboard")
def leaderboard():
    return jsonify(load_leaderboard())

@app.route("/stop_game")
def stop_game():
    with game_state["lock"]:
        game_state["running"] = False
        game_state["objects"] = []
    return "", 204

if __name__ == "__main__":
    app.run()
