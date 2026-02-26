from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles
from fastapi.responses import HTMLResponse
from contextlib import asynccontextmanager
from src.api.routes import router
from src.musicgen.generate_music import get_model
import os

@asynccontextmanager
async def lifespan(app: FastAPI):
    # Load MusicGen model on startup
    # Trigger Reload 3
    print("[Startup] Pre-loading MusicGen model...")
    get_model()
    yield

app = FastAPI(
    title="AI Song Studio Backend",
    description="Task 1: Lyrics + Prompt → Song",
    version="1.0.0",
    lifespan=lifespan
)

app.include_router(router)

# Serve UI
os.makedirs("static", exist_ok=True)
app.mount("/static", StaticFiles(directory="static"), name="static")

# Serve Outputs (for playback links)
os.makedirs("outputs", exist_ok=True)
app.mount("/outputs", StaticFiles(directory="outputs"), name="outputs")

@app.get("/", response_class=HTMLResponse)
async def read_root():
    with open("static/index.html", "r", encoding="utf-8") as f:
        return f.read()
