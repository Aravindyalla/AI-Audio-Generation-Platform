import os
import soundfile as sf
from pedalboard import Pedalboard, Reverb, Compressor, Gain, Chorus, HighpassFilter, LowpassFilter, Distortion, Delay, PitchShift
from pedalboard.io import AudioFile

def apply_singer_style(input_vocal, prompt, output_vocal, is_cloned=False, output_mode="song"):
    os.makedirs(os.path.dirname(output_vocal), exist_ok=True)
    
    print(f"[Style] Applying effects for prompt: {prompt} (Cloned={is_cloned}, Mode={output_mode})")
    
    # 1. Define effects based on keywords
    board = Pedalboard()
    prompt_lower = prompt.lower()
    
    # --- SPEECH MODE LOGIC ---
    if output_mode == "speech":
        print("[Style] Speech Mode: Applying Podcast/Studio clean style.")
        board.append(HighpassFilter(cutoff_frequency_hz=80)) # Remove rumble
        board.append(Compressor(threshold_db=-20, ratio=3.0)) # Even out levels
        board.append(Gain(gain_db=2))
        
        # Only apply FX if explicitly requested
        if "reverb" in prompt_lower:
             board.append(Reverb(room_size=0.1, wet_level=0.1))
        
        # Pitch shifting still valid for speech (e.g. demon voice)
        # Fall through to pitch shift check logic below? 
        # Actually, let's copy the pitch logic because it's shared.
    
    # --- SONG MODE LOGIC (Default) ---
    else:
        # Base chain: Clean up the TTS/Upload
        board.append(HighpassFilter(cutoff_frequency_hz=60)) # Remove rumble
        
        # --- PROFESSIONAL STYLE MAPPINGS ---
        
        # Custom Style: Mass Beat (Hero Intro)
        if "mass" in prompt_lower or "hero" in prompt_lower or "dappu" in prompt_lower:
            print("[Style] Mass Style: Aggressive & Punchy.")
            board.append(Compressor(threshold_db=-22, ratio=5.0))
            board.append(Reverb(room_size=0.4, wet_level=0.15)) # Tighter space
            board.append(Gain(gain_db=5))

        # Custom Style: Soulful Melody
        elif "soulful" in prompt_lower or "melody" in prompt_lower:
            print("[Style] Soulful Style: Lush & Wide.")
            board.append(Chorus(rate_hz=0.8, depth=0.4, mix=0.4))
            board.append(Reverb(room_size=0.8, damping=0.3, wet_level=0.4))
            board.append(Delay(delay_seconds=0.4, feedback=0.4, mix=0.2))
            board.append(Compressor(threshold_db=-18, ratio=3.0))

        # Custom Style: Modern Pop / EDM / Urban
        elif any(x in prompt_lower for x in ["pop", "urban", "edm", "electronic"]):
            print("[Style] Modern Pop/EDM Style: Bright & Produced.")
            board.append(HighpassFilter(cutoff_frequency_hz=150))
            board.append(Compressor(threshold_db=-15, ratio=4.0))
            board.append(Chorus(rate_hz=1.2, depth=0.3, mix=0.3))
            board.append(Reverb(room_size=0.3, wet_level=0.25))

        # Custom Style: Rap / Hip-Hop
        elif "rap" in prompt_lower or "hip-hop" in prompt_lower:
            print("[Style] Rap Style: Tight & Clear.")
            # Rap needs a very 'present' and dry vocal
            board.append(Compressor(threshold_db=-24, ratio=6.0)) # Heavy squeeze
            board.append(Gain(gain_db=4))
            board.append(Reverb(room_size=0.1, wet_level=0.05)) # Minimal room only

        # Custom Style: Folk / Traditional / Classical
        elif any(x in prompt_lower for x in ["folk", "traditional", "carnatic", "classical"]):
            print("[Style] Traditional/Classical Style: Natural & Resonant.")
            board.append(Compressor(threshold_db=-20, ratio=3.0))
            board.append(Reverb(room_size=0.5, damping=0.6, wet_level=0.2))
            board.append(Gain(gain_db=2))
        
        # Custom Style: Retro 90s
        elif "retro" in prompt_lower or "90s" in prompt_lower:
            print("[Style] Retro Style: Large Space & Classic Chorus.")
            board.append(Chorus(rate_hz=1.0, depth=0.5, mix=0.4))
            board.append(Reverb(room_size=0.7, damping=0.4, wet_level=0.35))
            board.append(Gain(gain_db=3))

        # Style: Lofi
        elif "lofi" in prompt_lower or "lo-fi" in prompt_lower:
            board.append(HighpassFilter(cutoff_frequency_hz=300))
            board.append(LowpassFilter(cutoff_frequency_hz=3000))
            board.append(Gain(gain_db=2))
            
        # Style: Cinematic / Ethereal
        elif "cinematic" in prompt_lower or "ethereal" in prompt_lower or "dream" in prompt_lower:
            board.append(Reverb(room_size=0.7, damping=0.5, wet_level=0.3))
            board.append(Delay(delay_seconds=0.5, feedback=0.3, mix=0.2))
            board.append(Chorus(rate_hz=1.0, depth=0.3, mix=0.2))
            
        # Style: Pop / Studio
        elif "pop" in prompt_lower or "studio" in prompt_lower:
            board.append(Reverb(room_size=0.3, wet_level=0.20)) 
            board.append(Compressor(threshold_db=-15, ratio=4.0))
            board.append(Gain(gain_db=2))
            
        # Default / "Singer" / "Rap": Enhancing Prosody masking
        # If user just says "Male Singer", we need to make it sound produced.
        # Default / "Singer" / "Rap": Enhancing Prosody masking
        # If user just says "Male Singer", we need to make it sound produced.
        else:
            if "clean" in prompt_lower or "clear" in prompt_lower or "dry" in prompt_lower:
                print("[Style] Clean Mode Requested: Skipped Reverb/Delay.")
                board.append(Compressor(threshold_db=-15, ratio=3.0))
                board.append(Gain(gain_db=1))
            else:
                print("[Style] Default Singing Style: Professional Studio Polish.")
                # Base Polish: Gentler compression to avoid noise floor amplification
                board.append(Compressor(threshold_db=-20, ratio=3.5)) 
                
                # 🛡️ NOISE REDUCTION: Surgical cut of high-frequency AI 'hiss'
                board.append(LowpassFilter(cutoff_frequency_hz=7500))
                
                # Musicality: Moderate Chorus for widening
                board.append(Chorus(rate_hz=1.0, depth=0.5, mix=0.4))
                
                # Space: Balanced Studio Reverb
                # Reduced wetness to keep the vocal 'dryer' and clearer
                board.append(Reverb(room_size=0.6, damping=0.5, wet_level=0.3))
                
                # Echo: Light slapback
                board.append(Delay(delay_seconds=0.2, feedback=0.3, mix=0.15))
                
                board.append(Gain(gain_db=4))

    # --- SHARED PITCH SHIFTING (Applies to both unless Cloned) ---
    # ONLY applies if NOT cloning. If cloning, trust the reference.
    semitones = 0
    if not is_cloned:
        if "female" in prompt_lower or "woman" in prompt_lower or "girl" in prompt_lower or "high" in prompt_lower or "samantha" in prompt_lower or "pooja" in prompt_lower or "deepika" in prompt_lower or "alia" in prompt_lower or "rashmika" in prompt_lower or "heroine" in prompt_lower or "lady" in prompt_lower or "gal" in prompt_lower or "she" in prompt_lower or "her" in prompt_lower or "queen" in prompt_lower or "diva" in prompt_lower:
            semitones = 4.0  # Shift up
        elif "male" in prompt_lower or "man" in prompt_lower or "boy" in prompt_lower or "deep" in prompt_lower or "prabhas" in prompt_lower or "allu" in prompt_lower or "arjun" in prompt_lower or "ram" in prompt_lower or "charan" in prompt_lower or "ntr" in prompt_lower or "dhanush" in prompt_lower or "yajamana" in prompt_lower or "sir" in prompt_lower or "hero" in prompt_lower or "guy" in prompt_lower or "he" in prompt_lower or "him" in prompt_lower or "king" in prompt_lower or "mass" in prompt_lower or "rap" in prompt_lower:
            semitones = -4.0 # Shift down (Slightly less than -5 to avoid demonic sound for rap)
        elif "chipmunk" in prompt_lower or "kid" in prompt_lower or "child" in prompt_lower:
            semitones = 8.0
        elif "demon" in prompt_lower or "monster" in prompt_lower:
            semitones = -8.0
        # Check against the inner if/elif chain
        else:
             if output_mode == "song" and "song" in prompt_lower:
                 # Logic already handled in main else block? No, this was just for "song" keyword
                 pass

    if semitones != 0:
        print(f"[Style] Applying PitchShift: {semitones} semitones (Cloned={is_cloned})")
        board.append(PitchShift(semitones=semitones))

    # 2. Process
    try:
        # Read with pedalboard (it handles many formats, but we assume wav from TTS)
        with AudioFile(input_vocal) as f:
            audio = f.read(f.frames)
            samplerate = f.samplerate
        
        # Run effects
        effected = board(audio, samplerate)
        
        # Write
        with AudioFile(output_vocal, 'w', samplerate, effected.shape[0]) as f:
            f.write(effected)
            
        print(f"[Style] Saved styled vocals to {output_vocal}")
        
    except Exception as e:
        print(f"[Style] Error applying effects: {e}")
        # Fallback: Just copy
        import shutil
        shutil.copy(input_vocal, output_vocal)
        print("[Style] Fallback to raw copy due to error.")