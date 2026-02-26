from typing import Optional
import uuid
from fastapi import APIRouter, HTTPException, Form, File, UploadFile
from fastapi.responses import FileResponse
import shutil
import os

from src.musicgen.generate_music import generate_music, unload_musicgen
from src.tts.sing_tts import lyrics_to_voice, convert_voice
from src.voice_clone.style_voice import apply_singer_style
from src.mixer.mix_audio import mix_audio
from src.utils.separation import separate_vocals

router = APIRouter()

@router.post(
    "/task1/generate-song",
    summary="Generate a complete song",
    description="Generates music, vocals (TTS/Cloning/Conversion), and mixes them. Returns a WAV file.",
    responses={
        200: {"content": {"audio/wav": {}}},
        400: {"description": "Invalid input"},
        500: {"description": "Internal server error"}
    }
)
def generate_song_task1(
    lyrics: Optional[str] = Form(None, description="The lyrics for the song (optional if audio uploaded)"),
    audio_file: Optional[UploadFile] = File(None, description="Upload vocal track for music or conversion (WAV/MP3)"),
    reference_file: Optional[UploadFile] = File(None, description="TARGET VOICE: Upload 3-5s of target voice for cloning"),
    prompt: str = Form(..., description="Style, mood, and singer keys", min_length=1),
    duration: int = Form(15, description="Duration in seconds (5-60)", ge=5, le=120),
    is_clean_vocal: Optional[str] = Form(None, description="Flag if input is already clean vocal (skip separation)"),
    output_mode: str = Form("song", description="Mode: 'song' (Music+Vocal) or 'speech' (Vocal Only)"),
    sovits_model: Optional[UploadFile] = File(None, description="Advanced: Upload .pth model for So-VITS-SVC"),
    sovits_config: Optional[UploadFile] = File(None, description="Advanced: Upload config.json for So-VITS-SVC"),
    pitch_shift: int = Form(0, description="Semitones to shift input pitch (-12 to +12)")
):
    import time
    job_id = f"{uuid.uuid4()}_{int(time.time())}"

    music_path = f"outputs/music/{job_id}_music"
    raw_vocal = f"outputs/vocals/{job_id}_raw.wav"
    styled_vocal = f"outputs/vocals/{job_id}_styled.wav"
    final_song = f"outputs/final_songs/{job_id}_final.wav"
    
    # Parse boolean
    skip_separation = (is_clean_vocal == "true")

    # Handle So-VITS Files (Advance Setup)
    sovits_model_path = None
    sovits_config_path = None
    
    if sovits_model and sovits_config:
        print("[API] Saving So-VITS Model files...")
        sovits_model_path = f"outputs/models/temp_{job_id}_{sovits_model.filename}"
        sovits_config_path = f"outputs/models/temp_{job_id}_{sovits_config.filename}"
        os.makedirs("outputs/models", exist_ok=True)
        
        with open(sovits_model_path, "wb") as b:
            shutil.copyfileobj(sovits_model.file, b)
        with open(sovits_config_path, "wb") as b:
            shutil.copyfileobj(sovits_config.file, b)
        print(f"[API] So-VITS files saved: {sovits_model_path}")

    # Temp path for reference
    ref_path = None
    if reference_file:
         raw_ref_path = f"outputs/vocals/{job_id}_ref_raw.wav"
         with open(raw_ref_path, "wb") as b:
             shutil.copyfileobj(reference_file.file, b)
         
         # 🔧 NEW: Separate Vocals from Reference
         # If the user uploads a song clip as "Target Voice", we MUST extract just the voice.
         # Otherwise, the model learns the background music + voice as the "Voice", leading to mixing.
         print(f"[API] Processing Reference Audio...")
         if skip_separation:
             print("[API] Skipping Reference Separation (User said clean).")
             ref_path = raw_ref_path
         else:
             try:
                 print("[API] Separating Vocals from Reference Audio...")
                 sep_ref_dir = f"outputs/vocals/sep_ref_{job_id}"
                 ref_path, _ = separate_vocals(raw_ref_path, sep_ref_dir)
                 
                 # Verify it's not silent
                 import soundfile as sf
                 import numpy as np
                 y_ref, _ = sf.read(ref_path)
                 if len(y_ref) < 1000 or np.max(np.abs(y_ref)) < 0.01:
                      print("[API] Separated reference is silent/empty. Using raw.")
                      ref_path = raw_ref_path
                 else:
                      print(f"[API] Reference Separation Complete: {ref_path}")
                      
             except Exception as e:
                 print(f"[API] Reference Separation failed: {e}. Using raw.")
                 ref_path = raw_ref_path

    try:
        # 1. Handle Vocals
        instrumental_path = None # Initialize instrumental_path
        if audio_file:
             # Common Audio Setup
             print(f"[API] Mode: Audio Input Processing")
             input_temp = f"outputs/vocals/{job_id}_input.wav"
             with open(input_temp, "wb") as b:
                 shutil.copyfileobj(audio_file.file, b)
             
             # 1. Separation (Unless Skipped)
             if skip_separation:
                 print("[API] Skipping Separation (Clean Vocal).")
                 clean_vocals_path = input_temp
             else:
                 try:
                     print("[API] Separation (Demucs)...")
                     sep_out_dir = f"outputs/vocals/sep_{job_id}"
                     clean_vocals_path, instrumental_path = separate_vocals(input_temp, sep_out_dir)
                 except Exception as se:
                     print(f"[API] Separation failed: {se}. Using original.")
                     clean_vocals_path = input_temp

             # 2. Conversion Strategy
             # Priority 1: So-VITS (High Quality)
             if sovits_model_path and sovits_config_path:
                 print(f"[API] Converting with So-VITS (Shift={pitch_shift})...")
                 from src.voice_clone.sovits import convert_sovits
                 
                 # Prepare target path
                 target_path = raw_vocal
                 
                 success = convert_sovits(
                     source_wav_path=clean_vocals_path,
                     target_wav_path=target_path,
                     model_path=sovits_model_path,
                     config_path=sovits_config_path,
                     pitch_shift=pitch_shift
                 )
                 
                 if success:
                     print("[API] So-VITS Conversion Successful.")
                     is_cloned = True
                 else:
                     raise HTTPException(status_code=500, detail="So-VITS Conversion Failed.")

             # Priority 2: FreeVC (Zero Shot) - Only if Ref File exists
             elif reference_file:
                 print(f"[API] Converting with FreeVC (Ref File Detected: {reference_file.filename})...")
                 
                 # Resample for FreeVC (Critical)
                 import librosa
                 import soundfile as sf
                 y, _ = librosa.load(clean_vocals_path, sr=24000)
                 clean_vocals_resampled = clean_vocals_path.replace(".wav", "_24k.wav")
                 sf.write(clean_vocals_resampled, y, 24000)
                 clean_vocals_path = clean_vocals_resampled
                 
                 # Load Ref
                 raw_ref_path = f"outputs/start_ref_raw_{job_id}" + os.path.splitext(reference_file.filename)[1]
                 with open(raw_ref_path, "wb") as b:
                     shutil.copyfileobj(reference_file.file, b)
                 
                 # Convert to Standard PCM WAV (Fixes 'Format not recognised' for MP3/WebM/etc)
                 ref_path = f"outputs/start_ref_{job_id}.wav"
                 try:
                     print(f"[API] Converting Reference {raw_ref_path} to Standard WAV...")
                     # Use librosa which handles mp3/ffmpeg automatically if installed
                     y_ref, _ = librosa.load(raw_ref_path, sr=None)
                     sf.write(ref_path, y_ref, 24000) # Write as 24k WAV
                 except Exception as e:
                     print(f"[API] Failed to convert reference: {e}")
                     # Fallback: Just try to rename/copy if librosa fails (unlikely)
                     shutil.copy(raw_ref_path, ref_path)
                 
                 from src.tts.sing_tts import convert_voice
                 success, error_msg = convert_voice(clean_vocals_path, ref_path, raw_vocal)
                 if success:
                     is_cloned = True
                 else:
                     raise HTTPException(status_code=500, detail=f"FreeVC Failed: {error_msg}")
             
             # Priority 3: Raw (Use Input as is)
             else:
                 print("[API] No Reference or Model. Using Input as Raw Vocal.")
                 shutil.copy(clean_vocals_path, raw_vocal)
                 is_cloned = False
        
        # Case C: Lyrics Input (Handles So-VITS, Ref Cloning, or Default TTS)
        elif lyrics:
             print(f"[API] Mode: TTS Generation (Text -> Audio)")
             try:
                print("[API] Unloading MusicGen for TTS...")
                unload_musicgen()
                
                is_cloned = lyrics_to_voice(
                    lyrics, 
                    raw_vocal, 
                    prompt=prompt, 
                    reference_wav=ref_path, 
                    output_mode=output_mode,
                    sovits_model_path=sovits_model_path,
                    sovits_config_path=sovits_config_path,
                    pitch_shift=pitch_shift
                )
             except Exception as e:
                print(f"[API] TTS Cloning failed: {e}")
                is_cloned = False
        
        else:
             raise ValueError("Provide 'lyrics' OR 'audio_file'. Add 'reference_file' for cloning.")

        # --- FLOW CONTROL BASED ON MODE ---
        print(f"[API] Output Mode: {output_mode}")
        
        # 3. Apply Style (Always apply basic cleanup, but vary effects)
        apply_singer_style(raw_vocal, prompt, styled_vocal, is_cloned=is_cloned, output_mode=output_mode)

        if output_mode == "speech":
             print("[API] Speech Mode: Skipping Music Generation & Mixing.")
             final_song = styled_vocal 
             # Return just the vocal
             return FileResponse(
                final_song,
                media_type="audio/wav",
                filename="generated_speech.wav"
            )

        # ELSE: SONG MODE
        # 2. Generate Music (Blocking) OR Use Instrumental
        if 'instrumental_path' in locals() and instrumental_path and os.path.exists(instrumental_path):
             print(f"[API] Using Original Instrumental: {instrumental_path}")
             music_path_wav = instrumental_path
        else:
             generate_music(prompt, duration, music_path)
             music_path_wav = f"{music_path}.wav"
        
        # 3. Mix
        mix_audio(music_path_wav, styled_vocal, final_song)

        return FileResponse(
            final_song,
            media_type="audio/wav",
            filename=f"generated_song_{job_id}.wav"
        )
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        print(f"Error: {e}")
        raise HTTPException(status_code=500, detail="Internal processing error")
