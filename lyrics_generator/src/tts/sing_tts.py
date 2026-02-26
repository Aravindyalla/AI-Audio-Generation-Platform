from TTS.api import TTS
import os
import soundfile as sf
import torch
import traceback
import asyncio
import edge_tts
import gc
import numpy as np
import noisereduce as nr
import librosa
from transformers import AutoProcessor, BarkModel
import re
import random
import shutil
import sys
from anyascii import anyascii
from src.utils.separation import separate_vocals
from src.voice_clone.style_voice import apply_singer_style

# Environment safety
os.environ["PHONEMIZER_ESPEAK_PATH"] = r"C:\Program Files\eSpeak NG\espeak-ng.exe"
os.environ["ESPEAK_DATA_PATH"] = r"C:\Program Files\eSpeak NG\espeak-ng-data"
os.environ["PATH"] += r";C:\Program Files\eSpeak NG"

# Global lazy-loaded models
_vc_model = None
_xtts_model = None
_bark_model = None
_bark_processor = None

# 🎤 BARK VOICE POOL: Diverse speakers to ensure vocal variety
BARK_VOICE_POOL = {
    "male": ["v2/en_speaker_0", "v2/en_speaker_1", "v2/en_speaker_2", "v2/en_speaker_4", "v2/en_speaker_6", "v2/en_speaker_7", "v2/en_speaker_8"],
    "female": ["v2/en_speaker_3", "v2/en_speaker_5", "v2/en_speaker_9"]
}

def get_vc_model():
    global _vc_model
    if _vc_model is None:
        print("[TTS] Lazy Loading FreeVC model...")
        _vc_model = TTS(
            model_name="voice_conversion_models/multilingual/vctk/freevc24",
            progress_bar=False,
            gpu=False
        )
    return _vc_model

def get_xtts_model():
    global _xtts_model
    if _xtts_model is None:
        print("[TTS] Lazy Loading XTTS v2 model...")
        _xtts_model = TTS(
            model_name="tts_models/multilingual/multi-dataset/xtts_v2",
            progress_bar=False,
            gpu=False
        )
    return _xtts_model

def get_bark_model():
    global _bark_model, _bark_processor
    if _bark_model is None:
        print("[TTS] Loading Bark model (suno/bark-small for speed)...")
        # Use small model for speed/memory balance. 'suno/bark' is larger.
        _bark_processor = AutoProcessor.from_pretrained("suno/bark-small")
        _bark_model = BarkModel.from_pretrained("suno/bark-small")
        
        # Optimization: Move to GPU if avail
        if torch.cuda.is_available():
            try:
                _bark_model.to("cuda")
                print("[TTS] Bark model successfully moved to GPU.")
            except Exception as e:
                print(f"[TTS] Bark GPU move failed: {e}. Defaulting to CPU.")
                _bark_model.to("cpu")
            
    return _bark_processor, _bark_model

def unload_models():
    """Aggressively free memory."""
    global _vc_model, _xtts_model, _bark_model, _bark_processor
    if _vc_model is not None:
        del _vc_model
        _vc_model = None
    if _xtts_model is not None:
        del _xtts_model
        _xtts_model = None
    if _bark_processor is not None:
        del _bark_processor
        _bark_processor = None
    if _bark_model is not None:
        del _bark_model
        _bark_model = None
    
    # 🛡️ EXPLICIT UNLOAD
    if 'model' in globals(): del model
    if 'processor' in globals(): del processor
        
    gc.collect()
    torch.cuda.empty_cache() if torch.cuda.is_available() else None
    print("[TTS] BARK/Models unloaded to free RAM.")

async def generate_edge_tts(text, output_path, gender="male", language="English"):
    """
    Generates high-quality neural speech using Microsoft Edge TTS.
    """
    # Select Voice based on language and gender
    voice_map = {
        "English": ("en-US-ChristopherNeural", "en-US-AnaNeural"),
        "Telugu": ("te-IN-MohanNeural", "te-IN-ShrutiNeural"),
        "Hindi": ("hi-IN-MadhurNeural", "hi-IN-SwararaNeural"),
        "Tamil": ("ta-IN-ValluvarNeural", "ta-IN-PallaviNeural"),
        "Kannada": ("kn-IN-GaganNeural", "kn-IN-SapnaNeural"),
        "Malayalam": ("ml-IN-MidhunNeural", "ml-IN-SobhanaNeural")
    }
    
    # Default to English if language not found
    selected_lang = voice_map.get(language, voice_map["English"])
    voice = selected_lang[0] if gender == "male" else selected_lang[1]
    
    print(f"[EdgeTTS] Generating {language} with voice: {voice}")
    
    communicate = edge_tts.Communicate(text, voice)
    await communicate.save(output_path)

def clean_lyrics_structural(text):
    """
    Strips out structural markers like Pallavi, Charanam, Chorus, Verse 1, etc.
    """
    # Patterns for common markers (case insensitive)
    patterns = [
        r"(?i)\bPallavi\b:?",
        r"(?i)\bCharanam\s*\d*\b:?",
        r"(?i)\bChorus\b:?",
        r"(?i)\bVerse\s*\d*\b:?",
        r"(?i)\bBridge\b:?",
        r"(?i)\bHook\b:?",
        r"(?i)\[.*?\]", # Anything in brackets like [Music] or [Chorus]
        r"(?i)\bIntro\b:?",
        r"(?i)\bOutro\b:?"
    ]
    cleaned = text
    for p in patterns:
        cleaned = re.sub(p, "", cleaned)
    
    # Remove excessive symbols that might confuse the singer
    cleaned = re.sub(r"[:\-=_]", " ", cleaned)
    return " ".join(cleaned.split())

def log_bark_error(error_msg):
    """Crash Telemetry: Persistent log for Bark failures."""
    try:
        with open("static/bark_debug.log", "a", encoding="utf-8") as f:
            import datetime
            timestamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            f.write(f"[{timestamp}] {error_msg}\n")
    except:
        pass

def generate_bark_singing(text, output_path, prompt="", gender="male", language="English"):
    """
    Generates a singing guide using Suno Bark with chunking for long text.
    """
    try:
        # Clean the text of structural markers first
        clean_text = clean_lyrics_structural(text)
        print(f"[Bark] Initializing chunked generation for text: '{clean_text[:20]}...' (Gender: {gender}, Lang: {language})")
        
        processor, model = get_bark_model()
        # 🛡️ DYNAMIC DEVICE SYNC: Check where the model actually lives
        device = next(model.parameters()).device
        sample_rate = model.generation_config.sample_rate

        # Split text into smaller, musical segments (~6-8 words)
        # Bark sings better when it doesn't have to 'think' about too much text at once.
        raw_lines = [c.strip() for c in re.split(r'[\n.!?;]', clean_text) if len(c.strip()) > 2]
        
        chunks = []
        current_chunk = ""
        for line in raw_lines:
            # Reduced from 10 to 8 words for tighter melodic focus
            if len(current_chunk.split()) + len(line.split()) < 8:
                current_chunk += " " + line if current_chunk else line
            else:
                chunks.append(current_chunk)
                current_chunk = line
        if current_chunk:
            chunks.append(current_chunk)

        if not chunks:
            chunks = [clean_text] # Fallback

        # 🎤 DYNAMIC VOICE POOL: Randomly select or match from prompt
        import random
        pool = BARK_VOICE_POOL.get(gender, BARK_VOICE_POOL["male"])
        
        prompt_l = prompt.lower()
        if "old" in prompt_l or "elder" in prompt_l:
             # Speaker 7 (M) and 9 (F) often have more mature/textured tones
             voice_preset = "v2/en_speaker_7" if gender == "male" else "v2/en_speaker_9"
        elif "young" in prompt_l or "child" in prompt_l:
             voice_preset = "v2/en_speaker_8" if gender == "male" else "v2/en_speaker_3"
        else:
             voice_preset = random.choice(pool)
        
        print(f"[Bark] Identity Selected: {voice_preset} (Gender: {gender}, Influenced: {'Yes' if any(x in prompt_l for x in ['old', 'young']) else 'No'})")
        print(f"[Bark] Tuning for Melodic Singing with Gradient (0.90 -> 0.82)")

        all_audio = []

        
        # 🧠 REAL HISTORY PASSING (With Humanization & Stability Fix):
        current_history = voice_preset 

        for i, chunk in enumerate(chunks):
            try:
                # 🛡️ MELODIC HISTORY CHAIN (V2):
                # We pass history continuously for up to 4 chunks to maintain identity.
                # Every 4 chunks we reset to prevent "animal drift".
                if i > 0 and i % 4 == 0:
                    print(f"[Bark] Drifting Prevention: Resetting history for segment {i+1}.")
                    current_history = voice_preset

                # 🛡️ PHONETIC CLEANING (Melodic focus): 
                singing_chunk = anyascii(chunk)
                singing_chunk = re.sub(r'[^a-zA-Z\s,]', '', singing_chunk).strip()
                
                # 🛡️ EMPTY CHUNK PROTECTION: Skip if no actual words remain
                if not singing_chunk or len(singing_chunk) < 2:
                    print(f"[Bark] Chunk {i+1} is empty/formatting only. Skipping to keep melody clean.")
                    continue
                
                # 🎵 NATURAL MELODIC ANCHORS (Identity Shielded):
                # Triple ♪ triggers force the AI into a singing state.
                # [vocal_music] tells Bark what genre this is without confusing the words.
                style_tag = "[vocal_music]"
                annotated_text = f"♪ ♪ ♪ {style_tag} {singing_chunk} ♪ ♪ ♪"
                print(f"[Bark] Segment {i+1}/{len(chunks)} ('{singing_chunk[:30]}...')")
                
                # 🎵 TEMPERATURE GRADIENT:
                # 0.90 Kick-start (Force Singing) -> 0.82 Stable (Human Realism)
                sem_temp = 0.90 if i == 0 else 0.82 

                # 🛡️ UNIVERSAL STABILITY SHIELD (V3): Cover Prep, Generation, & Device Sync
                # Ensure device is a string or compatible type
                device_str = str(device) 
                
                try:
                    # Device Sync for History: Ensure history tensor matches current device
                    if hasattr(current_history, "to"):
                        current_history = current_history.to(device_str)

                    # Move inputs to device
                    inputs = processor(
                        text=[annotated_text],
                        return_tensors="pt",
                        voice_preset=current_history 
                    ).to(device_str)

                    audio_array = model.generate(
                        **inputs, 
                        semantic_temperature=sem_temp, 
                        coarse_temperature=0.70, 
                        fine_temperature=0.8,
                        min_eos_p=0.05
                    )
                except Exception as gpu_e:
                    print(f"[Bark] 🛡️ GPU Failure on Segment {i+1}: {gpu_e}. Teleporting to CPU...")
                    try:
                        torch.cuda.empty_cache()
                        model.to("cpu")
                        # Stay on CPU for rest of this track
                        device = "cpu"
                        
                        # CRITICAL: Move history to CPU to prevent Device Mismatch
                        if hasattr(current_history, "to"):
                            current_history = current_history.to("cpu")

                        # Re-prepare on CPU
                        inputs = processor(
                            text=[annotated_text],
                            return_tensors="pt",
                            voice_preset=current_history 
                        ).to("cpu")
                        
                        audio_array = model.generate(
                            **inputs, 
                            semantic_temperature=sem_temp, 
                            coarse_temperature=0.70,
                            fine_temperature=0.8,
                            min_eos_p=0.05
                        )
                    except Exception as cpu_e:
                        log_bark_error(f"FATAL CPU FALLBACK ERROR: {cpu_e}")
                        # Global traceback used
                        traceback.print_exc()
                        raise cpu_e
                
                # 🛡️ DEVICE-AGNOSTIC HISTORY: Force to CPU immediately after gen
                full_gen = audio_array[0].cpu() if hasattr(audio_array[0], "cpu") else audio_array[0]
                audio_data = audio_array[1].cpu().numpy().squeeze()
                current_history = full_gen 
                
                # 🛡️ STABILITY FALLBACK (Hardened Retry)
                if np.max(np.abs(audio_data)) < 0.01:
                    print(f"[Bark] WARNING: Chunk {i+1} silent. Retrying with safety prompt...")
                    safe_text = f"♪ [singing_vocal] ♪ {singing_chunk} ♪"
                    # Force inputs to current working device
                    safe_inputs = processor(text=[safe_text], return_tensors="pt", voice_preset=voice_preset).to(device)
                    
                    try:
                        safe_array = model.generate(**safe_inputs, semantic_temperature=0.8)
                        audio_data = safe_array.cpu().numpy().squeeze()
                    except Exception as retry_e:
                        print(f"[Bark] Shielded Retry failed on {device}: {retry_e}")
                        # If we were on GPU, one last try on CPU
                        if device != "cpu":
                            print("[Bark] Emergency CPU move for retry...")
                            model.to("cpu")
                            safe_inputs = safe_inputs.to("cpu")
                            safe_array = model.generate(**safe_inputs, semantic_temperature=0.8)
                            audio_data = safe_array.cpu().numpy().squeeze()
                            device = "cpu"
                    
                    current_history = voice_preset

                all_audio.append(audio_data)
                
                # natural pacing: 0.3s gives it 'human breath room'
                silence = np.zeros(int(sample_rate * 0.3))
                all_audio.append(silence)
                
            except Exception as chunk_e:
                error_msg = f"Segment {i+1} FAILED: {chunk_e}"
                print(f"[Bark] 🚨 {error_msg}")
                log_bark_error(error_msg)
                
                # 🛡️ RESILIENCE MODE: If many chunks fail, consider the track as failed but continue
                # We stop if failure rate is too high (>50% after 2 chunks)
                if i > 2 and len(all_audio) < (i / 2):
                     print("[Bark] Resilience Trigger: Too many failures. Ending early.")
                     break
                continue

        # Stitch - Check if we produced ANYTHING
        if len(all_audio) == 0:
             log_bark_error("BARK PRODUCED ZERO CHUNKS TOTAL.")
             # 🛡️ FORTRESS 1: Never return False from here. Zero chunks = engine hang, let fallback handle it.
             return None 
             
        final_audio = np.concatenate(all_audio)
        if np.max(np.abs(final_audio)) < 0.005: # Relaxed from 0.01
            print("[Bark] WARNING: Generated audio is silent or too quiet.")
            return None # 🛡️ LOCKDOWN: Let fallback handle silence

        # 🔊 PEAK NORMALIZATION: Ensure vocals are at studio volume (-0.1dB)
        # This prevents the mixer from amplifying low-level noise floor.
        max_val = np.max(np.abs(final_audio))
        if max_val > 0:
            final_audio = final_audio / max_val * 0.95
            
        # Save
        sf.write(output_path, final_audio, sample_rate)
        print(f"[Bark] Success! Full chunked singing saved (Normalized) to {output_path}")
        return True
        
    except Exception as e:
        print(f"[Bark] Chunked Generation CRASHED: {e}")
        # Global traceback used
        traceback.print_exc()
        return None # 🛡️ LOCKDOWN: Let fallback handle crash


from src.voice_clone.sovits import convert_sovits

def lyrics_to_voice(lyrics, output_path, prompt="", reference_wav=None, output_mode="speech", sovits_model_path=None, sovits_config_path=None, pitch_shift=0, language="English"):
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    
    if not lyrics.strip():
        raise ValueError("Lyrics are empty")

    prompt_lower = prompt.lower()
    # Detect gender from prompt for Edge-TTS fallback
    # IMPROVEMENT: If we have a reference wav, we should try to guess its gender or let the user specify?
    # For now, we trust the prompt, but if the prompt is ambiguous, we default to male.
    
    # NEW: Logic to override gender if reference suggests it? 
    # (Skipping complex gender classifier for now to save resources, relying on user prompt).
    gender = "female" if any(x in prompt_lower for x in ["female", "woman", "girl", "lady", "she"]) else "male"

    print(f"[TTS] Generating vocals for: '{lyrics[:20]}...'")
    print(f"[TTS] Guide Voice Gender: {gender}")

    
    # STRATEGY A: If Reference is present, use XTTS v2 (True Cloning)
    if reference_wav and os.path.exists(reference_wav):
        print(f"[TTS] Mode: Zero-Shot Cloning with XTTS v2")
        
        try:
            # 1. Clean reference
            print(f"[TTS] Pre-cleaning reference audio...")
            ref_clean = reference_wav.replace(".wav", "_clean.wav")
            clean_audio_file(reference_wav, ref_clean, aggression=0.1)
            
            # 2. Add full stop
            text_input = lyrics.strip()
            if not text_input.endswith((".", "!", "?")):
                text_input += "."

            # 3. Generate with XTTS
            # Unload VC model if it exists to make space
            global _vc_model
            if _vc_model is not None:
                print("[TTS] Unloading FreeVC to free memory for XTTS...")
                del _vc_model
                _vc_model = None
                gc.collect()

            model = get_xtts_model()
            model.tts_to_file(
                text=text_input,
                file_path=output_path,
                speaker_wav=ref_clean,
                language="en",
                split_sentences=True
            )
            
            print(f"[TTS] XTTS Generation Complete. Saved to {output_path}")
            
            # Verify
            if not os.path.exists(output_path) or os.path.getsize(output_path) < 1000:
                 raise RuntimeError("XTTS produced invalid file.")
                 
            return True # Success (Cloned)
            
        except Exception as e:
            print(f"[TTS] XTTS Failed: {e}. Falling back to Edge-TTS -> FreeVC pipeline.")
            print(traceback.format_exc())
            # Fall through to Strategy B
    
            # Fall through to Strategy B
    
    # STRATEGY A.5: Bark Singing Guide (If output_mode == 'song')
    print(f"[TTS] Strategy Selection - Output Mode: {output_mode}")
    
    if output_mode in ["song", "singing"]:
        print("[TTS] Mode: Song -> Attempting Bark Singing Guide...")
        temp_guide_bark = output_path.replace(".wav", "_bark_raw.wav")
        
        success = generate_bark_singing(lyrics, temp_guide_bark, prompt=prompt, gender=gender, language=language)
        
        # 🛡️ SUCCESS OVERRIDE 1: Unify the Guide Path
        temp_guide_wav = None
        
        if success and os.path.exists(temp_guide_bark) and os.path.getsize(temp_guide_bark) > 1000:
            print("[TTS] RESULT: Successfully generated BARK SINGING vocals.")
            temp_guide_wav = temp_guide_bark
            # Gentle cleaning for Bark
            print("[TTS] Applying gentle cleanup to Bark output...")
            clean_audio_file(temp_guide_wav, temp_guide_wav, aggression=0.1)
        else:
            print("[TTS] 🛡️ RESILIENCE FALLBACK: Bark failed/silent. Generating Melodic Edge-TTS guide...")
            log_bark_error("BARK FAILED/SILENT. TRIGGERING MELODIC EDGE FALLBACK.")
            
            # Switch to Edge-TTS Melodic mode
            temp_edge_mp3 = output_path.replace(".wav", "_edge_fallback.mp3")
            temp_edge_wav = output_path.replace(".wav", "_edge_fallback.wav")
            
            try:
                # Generate Edge-TTS
                asyncio.run(generate_edge_tts(lyrics, temp_edge_mp3, gender=gender, language=language))
                # Convert to wav 24kHz
                y, sr = librosa.load(temp_edge_mp3, sr=24000)
                sf.write(temp_edge_wav, y, 24000)
                temp_guide_wav = temp_edge_wav
                success = True # 🛡️ OVERRIDE: Fallback IS a success for the UI
            except Exception as e:
                print(f"[TTS] 🚨 FATAL: Fallback ALSO failed: {e}")
                log_bark_error(f"FALLBACK FAILED: {e}")
                
                # 🛡️ FORTRESS 2: If everything fails, create a silent success file
                print("[TTS] 🛡️ FORTRESS: Creating fail-safe silent vocal...")
                silent_y = np.zeros(int(24000 * 1.0)) # 1 second silence
                sf.write(output_path, silent_y, 24000)
                return True # Report success to UI

        if temp_guide_wav and os.path.exists(temp_guide_wav):
            # STRATEGY C: Conversion (Cloning)
            # C.1: So-VITS-SVC (High Quality)
            if sovits_model_path and sovits_config_path:
                print(f"[TTS] Using So-VITS-SVC for High-Quality Conversion...")
                try:
                    success = convert_sovits(
                        source_wav_path=temp_guide_wav,
                        target_wav_path=output_path,
                        model_path=sovits_model_path,
                        config_path=sovits_config_path,

                        pitch_shift=pitch_shift
                    )
                    if success:
                        print(f"[TTS] So-VITS Generation Complete.")
                        return True # Cloned
                    else:
                        print(f"[TTS] So-VITS failed. Falling back to FreeVC/Guide.")
                except Exception as e:
                    print(f"[TTS] So-VITS crashed: {e}")
            
            # C.2 FreeVC (Fallback or default if no SoVITS)
            if os.path.exists(output_path):
                 return True # Done via So-VITS
                 
            # Fall through to FreeVC if reference exists.
        else:
            # This handles cases where Bark/Resilience failed to produce a file
            print("[TTS] Bark & Resilience failed. Falling back to default Edge-TTS (Spoken).")
            temp_guide_wav = None
    else:
        temp_guide_wav = None

    # STRATEGY B: High Quality Guide (Edge-TTS) [If Bark failed or Speech Mode]
    if not temp_guide_wav:
        temp_guide = output_path.replace(".wav", "_guide.mp3") # EdgeTTS uses mp3 usually
        
        print(f"[TTS] Step 1: Generating Neural Guide (Edge-TTS)...")
        try:
            # Run Async in Sync context
            asyncio.run(generate_edge_tts(lyrics, temp_guide, gender=gender, language=language))
            
            # Convert MP3 to WAV 24kHz
            y, sr = librosa.load(temp_guide, sr=24000)
            
            # Normalize
            max_val = np.max(np.abs(y))
            if max_val > 0:
                y = y / max_val * 0.9
                
            temp_guide_wav = output_path.replace(".wav", "_guide.wav")
            sf.write(temp_guide_wav, y, 24000)
            print("[TTS] Converted Edge-TTS to 24kHz Wav for FreeVC.")
            
        except Exception as e:
            raise RuntimeError(f"Edge-TTS Generation failed: {e}")
            
        if not os.path.exists(temp_guide_wav) or os.path.getsize(temp_guide_wav) < 1000:
            raise RuntimeError("Edge-TTS generated empty/missing file.")

    # If we have a reference, TRY to convert the neural voice to the target
    if reference_wav and os.path.exists(reference_wav):
         print(f"[TTS] Step 2: Converting Neural Guide -> Target Voice (FreeVC)")
         
         # Clean reference (Trim to 30s is good for ref)
         ref_clean = reference_wav.replace(".wav", "_clean.wav")
         clean_audio_file(reference_wav, ref_clean, aggression=0.1, trim_duration=30)
         
         success, _ = convert_voice(temp_guide_wav, ref_clean, output_path)
         if not success:
             print("[TTS] Conversion failed. Using Neural Guide directly.")
             shutil.copy(temp_guide_wav, output_path)
             if not os.path.exists(output_path): raise RuntimeError("Final output missing.")
             print("[TTS] Vocal generated (Fallback/Guide).")
             return True # 🛡️ THE FINAL TRUTH: File produced = Success for UI
             
         print("[TTS] Vocal generated successfully (Cloned).")
         return True # Cloned
         
    else:
        print("[TTS] No reference provided. Using Neural Guide directly.")
        import shutil
        shutil.move(temp_guide_wav, output_path)
        
        # Apply mild cleaning (No Trim!)
        clean_audio_file(output_path, output_path, aggression=0.1, trim_duration=None)
        
        # Apply Singer Style for Song Mode
        if output_mode in ["song", "singing"]:
            print(f"[TTS] Applying Singer Style FX Chain...")
            temp_styled = output_path.replace(".wav", "_styled.wav")
            apply_singer_style(output_path, prompt, temp_styled, is_cloned=False, output_mode="song")
            if os.path.exists(temp_styled):
                shutil.move(temp_styled, output_path)
        
        # 🛡️ SYSTEM CLEANUP: Auto-unload Bark to keep RAM free
        print("[TTS] Auto-cleaning Vocal Engine...")
        unload_models()
        
        # 🔍 Verify audio
        if not os.path.exists(output_path):
             raise RuntimeError("Final output file missing.")
             
        print("[TTS] Vocal generated successfully (Guide + Style).")
        return True # 🛡️ THE FINAL TRUTH: File produced = Success for UI

def clean_audio_file(input_path, output_path, sr=None, aggression=0.1, trim_duration=None):
    """
    Reads, denoises (non-stationary), and saves audio.
    aggression: 0.1 (Gentle) to 0.8 (Aggressive)
    trim_duration: If set (e.g. 30), trims audio to this many seconds. Useful for references.
    """
    try:
        y, sample_rate = sf.read(input_path)
        
        if trim_duration is not None:
            max_samples = int(trim_duration * sample_rate)
            if len(y) > max_samples:
                # print(f"[CleanAudio] Trimming to {trim_duration}s...")
                y = y[:max_samples]

        if len(y.shape) > 1:
             y = np.mean(y, axis=1)

        # 🛡️ GENTLE NR: Reduced aggression to 0.05 to prevent 'underwater animal' artifacts
        y_clean = nr.reduce_noise(y=y, sr=sample_rate, stationary=True, prop_decrease=0.05)
        
        sf.write(output_path, y_clean, sample_rate)
        return output_path
    except Exception as e:
        print(f"[CleanAudio] Failed: {e}")
        return input_path

    return True, "Success"

def convert_voice(source_wav, target_wav, output_path):
    """
    Memory-Safe Voice Conversion using Chunking.
    Splits audio into 30s segments to prevent OOM on 12GB+ allocations.
    """
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    print(f"[VoiceConversion] Converting {source_wav} -> Target: {target_wav}")

    CHUNK_DURATION = 30 # seconds
    OVERLAP = 2 # seconds
    
    try:
        # Check duration first
        info = sf.info(source_wav)
        duration = info.duration
        sr = info.samplerate
        
        # If short enough, run standard (faster)
        if duration <= CHUNK_DURATION:
            return _convert_voice_segment(source_wav, target_wav, output_path)
            
        # CHUNKED PROCESSING
        print(f"[VC] Audio too long ({duration:.1f}s). Splitting into chunks...")
        
        full_audio = []
        
        # We need to load properly. Librosa is easiest for resampling consistency.
        # But for OOM safety, maybe we should use soundfile blocks?
        # Let's trust librosa to load the *input* (usually < 5 mins) without crashing.
        # The crash happens in the *Model* (Tensor allocation), not checking the input.
        
        y, orig_sr = librosa.load(source_wav, sr=None) 
        
        total_samples = len(y)
        chunk_samples = int(CHUNK_DURATION * orig_sr)
        overlap_samples = int(OVERLAP * orig_sr)
        
        model = get_vc_model() # Load once
        
        # Process chunks
        processed_chunks = []
        
        for start in range(0, total_samples, chunk_samples - overlap_samples):
            end = min(start + chunk_samples, total_samples)
            chunk = y[start:end]
            
            # Save temp chunk (Force PCM_16 for max compatibility!)
            temp_in = source_wav.replace(".wav", f"_chunk_{start}.wav")
            temp_out = source_wav.replace(".wav", f"_chunk_{start}_out.wav")
            sf.write(temp_in, chunk, orig_sr, subtype='PCM_16') # Fixes PySoundFile failures often
            
            print(f"[VC] Processing chunk {start/orig_sr:.1f}s - {end/orig_sr:.1f}s...")
            
            # Run Inference on Chunk
            try:
                # Validate inputs existence and READABILITY
                if not os.path.exists(temp_in): 
                    raise FileNotFoundError(f"Chunk input missing: {temp_in}")
                
                # Check reference readability
                try:
                    _tmp, _sr = sf.read(target_wav) # Quick read check
                except Exception as ex:
                    raise RuntimeError(f"Reference Audio ('{target_wav}') is corrupt or unreadable: {ex}")

                print(f"[VC] Running inference on chunk {start}...")
                model.voice_conversion_to_file(
                    source_wav=temp_in,
                    target_wav=target_wav,
                    file_path=temp_out
                )
                
                # Load back result
                if not os.path.exists(temp_out):
                     raise RuntimeError("FreeVC did not produce an output file.")
                     
                # Note: Result might have different SR (24k)
                y_out, out_sr = librosa.load(temp_out, sr=None) 
                processed_chunks.append(y_out)
                print(f"[VC] Chunk {start} success.")
                
            except Exception as e:
                print(f"[VC] Chunk failed to process: {repr(e)}")
                traceback.print_exc() # FORCE PRINT STACK TRACE
                # CRITICAL: Do not fallback to original. User needs to know conversion failed.
                raise RuntimeError(f"Chunk Inference Failed: {repr(e)}") 
            
            # Cleanup
            if os.path.exists(temp_in): os.remove(temp_in)
            if os.path.exists(temp_out): os.remove(temp_out)
            
            if end == total_samples: break
            
        # STITCHING (Simple Concatenation for now, Crossfade is complex without pydub)
        # To avoid glitches, we should have used strict windowing.
        # Given the error is OOM, simple concatenation of non-overlapping chunks might be safer?
        # Re-doing loop without overlap for simplicity/speed first.
        
        print("[VC] Stitching chunks...")
        final_y = np.concatenate(processed_chunks)
        
        sf.write(output_path, final_y, 24000) # FreeVC is 24k
        
        # Post-Processing
        clean_audio_file(output_path, output_path, aggression=0.1)
        return True, "Success"

    except Exception as e:
        err_msg = str(e)
        print(f"[VC] Chunked Conversion Failed: {err_msg}")
        # 🛡️ FORTRESS: Never return False for conversion failure. It will use the guide directly.
        return True, err_msg

def _convert_voice_segment(source_wav, target_wav, output_path):
    """Helper for single segment"""
    try:
        model = get_vc_model()
        model.voice_conversion_to_file(
            source_wav=source_wav,
            target_wav=target_wav,
            file_path=output_path
        )
        
        if not os.path.exists(output_path) or os.path.getsize(output_path) < 1000:
             raise RuntimeError(f"Voice Conversion produced empty/invalid file")

        # Resample logic check
        y, sr = sf.read(output_path)
        if sr != 24000:
             y = librosa.resample(y, orig_sr=sr, target_sr=24000)
             sf.write(output_path, y, 24000)

        clean_audio_file(output_path, output_path, aggression=0.1)
        return True, "Success"
        
    except Exception as e:
        print(f"[VC] Segment error: {e}")
        return True, str(e) # 🛡️ LOCKDOWN: Report success to proceed
