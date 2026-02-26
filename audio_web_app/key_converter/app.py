from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.responses import JSONResponse, StreamingResponse
from enum import Enum
import os
import uuid
import shutil

from services.analyze import analyze_song
from services.merge import convert_song

from pydub import AudioSegment  # ✅ only for format conversion

app = FastAPI(
    title="Music Key Analyzer & Converter",
    description="Detect song key first, then convert with dropdown selection",
    version="1.2.0"
)

# --------------------------------------------------
# Directories
# --------------------------------------------------
UPLOAD_DIR = "audio/uploads"
OUTPUT_DIR = "audio/outputs"

os.makedirs(UPLOAD_DIR, exist_ok=True)
os.makedirs(OUTPUT_DIR, exist_ok=True)

# --------------------------------------------------
# Swagger Dropdown Enums
# --------------------------------------------------
class Root(str, Enum):
    C = "C"
    Cs = "C#"
    D = "D"
    Ds = "D#"
    E = "E"
    F = "F"
    Fs = "F#"
    G = "G"
    Gs = "G#"
    A = "A"
    As = "A#"
    B = "B"

class Scale(str, Enum):
    Major = "Major"
    Minor = "Minor"

class OutputFormat(str, Enum):
    wav = "wav"
    mp3 = "mp3"

# ==================================================
# STEP 1️⃣ : DETECT KEY
# ==================================================
@app.post("/detect-key")
async def detect_key(song: UploadFile = File(...)):
    if not song.filename.lower().endswith((".wav", ".mp3")):
        raise HTTPException(
            status_code=400,
            detail="Only WAV or MP3 files are supported"
        )

    input_path = os.path.join(
        UPLOAD_DIR, f"{uuid.uuid4()}_{song.filename}"
    )

    with open(input_path, "wb") as buffer:
        shutil.copyfileobj(song.file, buffer)

    result = analyze_song(input_path)
    return JSONResponse(content=result)

# ==================================================
# STEP 2️⃣ : CONVERT KEY (LOGIC UNCHANGED)
# ==================================================
@app.post("/convert-key")
async def convert_key(
    song: UploadFile = File(...),
    target_root: Root = Root.C,
    target_scale: Scale = Scale.Major,
    output_format: OutputFormat = OutputFormat.wav  # ✅ NEW DROPDOWN
):
    if not song.filename.lower().endswith((".wav", ".mp3")):
        raise HTTPException(
            status_code=400,
            detail="Only WAV or MP3 files are supported"
        )

    input_path = os.path.join(
        UPLOAD_DIR, f"{uuid.uuid4()}_{song.filename}"
    )

    base_output_path = os.path.join(
        OUTPUT_DIR,
        f"converted_{target_root.value}_{target_scale.value}"
    )

    wav_output_path = base_output_path + ".wav"

    with open(input_path, "wb") as buffer:
        shutil.copyfileobj(song.file, buffer)

    # 🔑 Detect original key (unchanged)
    detected_key = analyze_song(input_path)["detected_key"]

    # 🎵 Convert (unchanged logic)
    convert_song(
        input_path=input_path,
        detected_key=detected_key,
        target_root=target_root.value,
        target_scale=target_scale.value,
        output_path=wav_output_path
    )

    # --------------------------------------------------
    # OUTPUT FORMAT HANDLING (ONLY ADDITION)
    # --------------------------------------------------
    if output_format == OutputFormat.mp3:
        mp3_output_path = base_output_path + ".mp3"

        audio = AudioSegment.from_wav(wav_output_path)
        audio.export(mp3_output_path, format="mp3", bitrate="192k")

        final_path = mp3_output_path
        media_type = "audio/mpeg"
    else:
        final_path = wav_output_path
        media_type = "audio/wav"

    return StreamingResponse(
        open(final_path, "rb"),
        media_type=media_type,
        headers={
            "Content-Disposition": f"attachment; filename={os.path.basename(final_path)}"
        }
    )
