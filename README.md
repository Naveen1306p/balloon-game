# 🎈 Balloon Burst — AI Hand-Tracking Game

A real-time balloon popping game using your webcam and hand gestures.

## Requirements
- Python 3.8+
- Webcam
- Windows / macOS / Linux

## Setup

### 1. Create a virtual environment (recommended)
```bash
python -m venv venv
# Windows:
venv\Scripts\activate
# macOS/Linux:
source venv/bin/activate
```

### 2. Install dependencies
```bash
pip install -r requirements.txt
```

### 3. Run the app
```bash
python app.py
```

### 4. Open in browser
```
http://localhost:5000
```

## How to Play
1. Enter your name and age on the first page
2. Read the instructions on the Welcome page
3. Allow webcam access when prompted
4. Use your **index finger** to pop balloons
5. Avoid the **black BOMB** objects — touching one ends the game!
6. Score as high as you can — speed increases over time

## Project Structure
```
balloon_game/
├── app.py              # Flask server & routes
├── game_logic.py       # OpenCV + MediaPipe game engine
├── requirements.txt
├── templates/
│   ├── index.html      # Player input page
│   ├── welcome.html    # Welcome & rules page
│   ├── game.html       # Live game page
│   └── gameover.html   # Final score page
└── static/             # CSS/JS assets
```

## Troubleshooting
- **Camera not opening**: Ensure no other app is using the webcam
- **Lag**: Close other applications; reduce browser tabs
- **Hand not detected**: Ensure good lighting; keep hand visible in frame
- **mediapipe install fails**: Try `pip install mediapipe --upgrade`
