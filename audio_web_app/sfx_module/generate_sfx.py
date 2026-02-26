import os
import uuid
import torch
import numpy as np
import soundfile as sf
from pydub import AudioSegment

from diffusers import AudioLDM2Pipeline

MODEL_ID = "cvssp/audioldm2"
SAMPLE_RATE = 16000
OUTPUT_DIR = "outputs/sfx"

os.makedirs(OUTPUT_DIR, exist_ok=True)

print("🔥 Loading AudioLDM2 (CPU)…")

pipe = AudioLDM2Pipeline.from_pretrained(
    MODEL_ID,
    torch_dtype=torch.float32
)
pipe = pipe.to("cpu")

print("✅ AudioLDM2 loaded successfully")


def generate_sfx_audio(prompt: str, duration: int, fmt: str = "wav"):
    print(f"🎧 Generating: {prompt} ({fmt.upper()})")

    with torch.no_grad():
        result = pipe(
            prompt=prompt,
            audio_length_in_s=duration,
            num_inference_steps=50,
            guidance_scale=2.5
        )

    audio = np.array(result.audios[0])

    # Normalize
    max_val = np.max(np.abs(audio))
    if max_val > 0:
        audio = audio / max_val

    audio = audio.astype(np.float32)

    base_name = uuid.uuid4().hex
    wav_path = os.path.join(OUTPUT_DIR, f"{base_name}.wav")

    # Always write WAV first
    sf.write(wav_path, audio, SAMPLE_RATE)

    if fmt == "wav":
        return f"{base_name}.wav"

    # Convert to MP3
    mp3_path = os.path.join(OUTPUT_DIR, f"{base_name}.mp3")
    AudioSegment.from_wav(wav_path).export(mp3_path, format="mp3")

    return f"{base_name}.mp3"
