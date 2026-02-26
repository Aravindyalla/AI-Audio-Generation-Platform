import os
import torch
import scipy.io.wavfile as wavfile
from transformers import AutoProcessor, MusicgenForConditionalGeneration

music_model = None
music_processor = None

def get_model():
    global music_model, music_processor
    if music_model is None:
        print("[MusicGen] Loading model: facebook/musicgen-medium (Balanced Fidelity) ...")
        # Medium is required for "Proper" sounding music. Small is too lo-fi for final songs.
        try:
            music_processor = AutoProcessor.from_pretrained("facebook/musicgen-medium")
            music_model = MusicgenForConditionalGeneration.from_pretrained("facebook/musicgen-medium")
        except Exception as e:
            print(f"[MusicGen] Failed to load Medium model: {e}. Fallback to facebook/musicgen-medium.")
            music_processor = AutoProcessor.from_pretrained("facebook/musicgen-medium")
            music_model = MusicgenForConditionalGeneration.from_pretrained("facebook/musicgen-medium")
    return music_processor, music_model

def unload_musicgen():
    global music_model, music_processor
    if music_model is not None:
        del music_model
        music_model = None
    if music_processor is not None:
        del music_processor
        music_processor = None
    import gc
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    print("[MusicGen] Model unloaded to free RAM.")

def generate_music(prompt, duration=5, output_path="outputs/music/music"):
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    
    # 🔒 Safety clamp
    duration = max(5, int(duration))
    
    processor, model = get_model()
    print(f"[MusicGen] Generating {duration}s for prompt: {prompt}")

    inputs = processor(
        text=[prompt],
        padding=True,
        return_tensors="pt",
    )
    
    # MusicGen is roughly 50Hz frame rate. 
    # [STABILITY FIX]: Standard MusicGen models have an internal limit of 30 seconds (1500 tokens).
    # Generating more than 30s in one pass causes an "index out of range" positional embedding crash.
    max_tokens = min(int(duration * 50), 1500) 
    
    if int(duration * 50) > 1500:
        print(f"[MusicGen] WARNING: Duration {duration}s exceeds 30s limit. Capping at 30s for stability.")

    # Added parameters for diversity and quality
    # We use guidance_scale=6.5 for strict adherence to genre/mood tags
    # and do_sample=True with top_k to ensure every generation is UNIQUE.
    audio_values = model.generate(
        **inputs, 
        max_new_tokens=max_tokens, 
        guidance_scale=6.5, 
        do_sample=True, 
        top_k=250, 
        temperature=1.05
    )
    
    audio_data = audio_values[0, 0].numpy()
    sr = model.config.audio_encoder.sampling_rate

    # Normalize to prevent static/clipping
    import numpy as np
    
    # Peak Normalization to -0.3dB (approx)
    max_val = np.max(np.abs(audio_data))
    if max_val > 0:
        audio_data = audio_data / max_val * 0.95
    
    # Convert to Int16 with Dithering-like scaling
    audio_int16 = (audio_data * 32767).astype(np.int16)
    wavfile.write(f"{output_path}.wav", sr, audio_int16)
    
    print(f"[MusicGen] Saved to {output_path}.wav")


