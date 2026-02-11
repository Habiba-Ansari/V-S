from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.responses import FileResponse
from fastapi.middleware.cors import CORSMiddleware
import os
import subprocess
import whisper

# -------------------- APP SETUP --------------------

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

UPLOAD_DIR = "uploads"
OUTPUT_DIR = "outputs"
ALLOWED_EXTENSIONS = {".mp4", ".mov", ".mkv"}
MAX_FILE_SIZE = 100 * 1024 * 1024  # 100MB

os.makedirs(UPLOAD_DIR, exist_ok=True)
os.makedirs(OUTPUT_DIR, exist_ok=True)

# -------------------- WHISPER MODEL --------------------

model = whisper.load_model("small")

# -------------------- HELPERS --------------------

def format_timestamp(seconds: float) -> str:
    hours = int(seconds // 3600)
    minutes = int((seconds % 3600) // 60)
    secs = int(seconds % 60)
    millis = int((seconds - int(seconds)) * 1000)
    return f"{hours:02}:{minutes:02}:{secs:02},{millis:03}"

def cleanup_files():
    for folder in [UPLOAD_DIR, OUTPUT_DIR]:
        for f in os.listdir(folder):
            try:
                os.remove(os.path.join(folder, f))
            except:
                pass

def check_video_duration(video_path, max_seconds=600):
    result = subprocess.run(
        [
            "ffprobe",
            "-v", "error",
            "-show_entries", "format=duration",
            "-of", "default=noprint_wrappers=1:nokey=1",
            video_path
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True
    )

    duration = float(result.stdout.strip())
    if duration > max_seconds:
        raise HTTPException(
            status_code=400,
            detail="Video too long (max 10 minutes)"
        )


def extract_audio(video_path: str, audio_path: str):
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-i", video_path,
            "-ac", "1",
            "-ar", "16000",
            audio_path
        ],
        check=True
    )


def transcribe_audio(audio_path: str, srt_path: str):
    result = model.transcribe(audio_path)
    with open(srt_path, "w", encoding="utf-8") as srt:
        for i, segment in enumerate(result["segments"], start=1):
            start = format_timestamp(segment["start"])
            end = format_timestamp(segment["end"])
            text = segment["text"].strip()

            srt.write(f"{i}\n")
            srt.write(f"{start} --> {end}\n")
            srt.write(f"{text}\n\n")


def get_latest_video():
    videos = [
        os.path.join(UPLOAD_DIR, f)
        for f in os.listdir(UPLOAD_DIR)
        if f.lower().endswith((".mp4", ".mov", ".mkv"))
    ]
    if not videos:
        return None
    return max(videos, key=os.path.getmtime)

# -------------------- ENDPOINTS --------------------

@app.post("/upload-video")
async def upload_video(file: UploadFile = File(...)):
    ext = os.path.splitext(file.filename)[1].lower()
    if ext not in ALLOWED_EXTENSIONS:
        raise HTTPException(status_code=400, detail="Invalid file type")

    video_path = os.path.join(UPLOAD_DIR, file.filename)

    size = 0
    with open(video_path, "wb") as buffer:
        while True:
            chunk = await file.read(1024 * 1024)
            if not chunk:
                break
            size += len(chunk)
            if size > MAX_FILE_SIZE:
                buffer.close()
                os.remove(video_path)
                raise HTTPException(status_code=400, detail="File too large")
            buffer.write(chunk)

    audio_path = os.path.join(OUTPUT_DIR, "audio.wav")
    srt_path = os.path.join(OUTPUT_DIR, "subtitles.srt")

    extract_audio(video_path, audio_path)
    transcribe_audio(audio_path, srt_path)
    check_video_duration(video_path)

    return {"message": "Subtitles generated"}


@app.get("/download-srt")
def download_srt():
    path = os.path.join(OUTPUT_DIR, "subtitles.srt")
    if not os.path.exists(path):
        raise HTTPException(status_code=404, detail="SRT not found")
    return FileResponse(path, media_type="text/plain", filename="subtitles.srt")


@app.post("/burn-subtitles")
def burn_subtitles():
    video_path = get_latest_video()
    if not video_path:
        raise HTTPException(status_code=404, detail="No video found")

    srt_path = os.path.join(OUTPUT_DIR, "subtitles.srt")
    output_video = os.path.join(OUTPUT_DIR, "final_video.mp4")

    if not os.path.exists(srt_path):
        raise HTTPException(status_code=404, detail="Subtitles not found")

    srt_ffmpeg = srt_path.replace("\\", "/")

    try:
        subprocess.run(
            [
                "ffmpeg",
                "-y",
                "-i", video_path,
                "-vf", f"subtitles='{srt_ffmpeg}':force_style='FontSize=16'",
                "-c:v", "libx264",
                "-c:a", "aac",
                output_video
            ],
            check=True
        )
    except subprocess.CalledProcessError:
        raise HTTPException(status_code=500, detail="FFmpeg failed")

    if not os.path.exists(output_video):
        raise HTTPException(status_code=500, detail="Final video not created")

    return {"message": "Video with subtitles created"}


@app.get("/download-video")
def download_video():
    path = os.path.join(OUTPUT_DIR, "final_video.mp4")
    if not os.path.exists(path):
        raise HTTPException(status_code=404, detail="Video not found")

    response = FileResponse(
        path,
        media_type="video/mp4",
        filename="video_with_subtitles.mp4"
    )

    cleanup_files()  # 🔥 auto cleanup
    return response
