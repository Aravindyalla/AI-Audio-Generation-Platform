from fastapi import FastAPI
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
import threading
import queue
import time

from data.sfx_data import SFX_DATA
from generate_sfx import generate_sfx_audio

# -------------------------------------------------
# FASTAPI APP (THIS FIXES YOUR ERROR)
# -------------------------------------------------
app = FastAPI(title="AudioLDM SFX Generator")

print("🔥 app.py RUNNING 🔥")

# -------------------------------------------------
# STATIC FILES
# -------------------------------------------------
app.mount("/ui", StaticFiles(directory="ui"), name="ui")
app.mount("/outputs", StaticFiles(directory="outputs"), name="outputs")


# -------------------------------------------------
# ROOT → UI
# -------------------------------------------------
@app.get("/")
def serve_ui():
    return FileResponse("ui/index.html")


# -------------------------------------------------
# SFX DATA (FOR DROPDOWNS)
# -------------------------------------------------
@app.get("/sfx-data")
def get_sfx_data():
    print("🔥 /sfx-data CALLED 🔥")
    return SFX_DATA


# -------------------------------------------------
# QUEUE + STATUS
# -------------------------------------------------
task_queue = queue.Queue()
status = {
    "state": "Idle",
    "current": None
}


@app.get("/status")
def get_status():
    return {
        "state": status["state"],
        "queue_size": task_queue.qsize(),
        "current": status["current"]
    }


# -------------------------------------------------
# REQUEST MODEL
# -------------------------------------------------
class GenerateRequest(BaseModel):
    prompt_text: str
    duration: int
    format: str   # wav | mp3


# -------------------------------------------------
# BACKGROUND WORKER
# -------------------------------------------------
def worker():
    while True:
        task = task_queue.get()

        status["state"] = "Processing"
        status["current"] = task["prompt"]

        filename = generate_sfx_audio(
            prompt=task["prompt"],
            duration=task["duration"],
            fmt=task["format"]
        )

        task["result"]["audio_url"] = f"/outputs/sfx/{filename}"

        status["state"] = "Idle"
        status["current"] = None

        task_queue.task_done()


threading.Thread(target=worker, daemon=True).start()


# -------------------------------------------------
# GENERATE ENDPOINT
# -------------------------------------------------
@app.post("/generate")
def generate(req: GenerateRequest):
    result_holder = {}

    task_queue.put({
        "prompt": req.prompt_text,
        "duration": req.duration,
        "format": req.format,
        "result": result_holder
    })

    if status["state"] == "Idle":
        status["state"] = "Queued"

    while "audio_url" not in result_holder:
        time.sleep(0.25)

    return result_holder
