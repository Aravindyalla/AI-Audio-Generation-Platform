from pydub import AudioSegment
import os
import numpy as np
from pedalboard import Pedalboard, HighpassFilter, Compressor, Limiter

def mix_audio(music_path, vocal_path, output_path):
    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    # 🔒 Load with validation
    music = AudioSegment.from_wav(music_path)
    vocal = AudioSegment.from_wav(vocal_path)

    if len(music) == 0:
        raise RuntimeError("Music audio is empty")

    if len(vocal) == 0:
        raise RuntimeError("Vocal audio is empty")

    print(f"[Mixer] Input - Music: {len(music)}ms, {music.dBFS:.2f}dB | Vocal: {len(vocal)}ms, {vocal.dBFS:.2f}dB")

    # Normalize volume
    target_vocal_db = -6.0  # Clear vocals
    target_music_db = -8.0  # Louder music for better song integration

    def match_target(seg, target):
        if seg.dBFS == -float('inf'):
             return seg
        change = target - seg.dBFS
        return seg.apply_gain(change)

    music = match_target(music, target_music_db)
    vocal = match_target(vocal, target_vocal_db)
    
    print(f"[Mixer] Norm  - Music: {music.dBFS:.2f}dB | Vocal: {vocal.dBFS:.2f}dB")
    
    # Ensure formats match
    # Ensure formats match (Stereo, 44.1kHz)
    music = music.set_frame_rate(44100).set_channels(2)
    vocal = vocal.set_frame_rate(44100).set_channels(2)

    # Strategy: Output length should be at least length of music (requested duration)
    # If vocals are longer, loop music.
    target_duration = max(len(music), len(vocal))
    
    if len(music) < target_duration:
        loops = (target_duration // len(music)) + 1
        music = music * loops
        music = music[:target_duration]
        
    # --- PROFESSIONAL MIXING CHAIN ---
    # 1. Subtle High-Pass on Music to clear room for Vocal presence
    
    music_board = Pedalboard([HighpassFilter(cutoff_frequency_hz=100)])
    
    # [ROBUST CONVERSION]
    def pydub_to_np(seg):
        # Always convert to mono first if we want to channel-count safely, 
        # but here we preserve stereo if exists
        sr = seg.frame_rate
        channels = seg.channels
        samples = np.array(seg.get_array_of_samples()).astype(np.float32) / 32767.0
        
        if channels == 2:
            data = samples.reshape((-1, 2)).T
        else:
            # Mono to Stereo (Duplicate channels)
            data = np.stack([samples, samples])
        return data, sr

    m_data, m_sr = pydub_to_np(music)
    v_data, v_sr = pydub_to_np(vocal)
    
    # Process music to make room
    m_processed = music_board(m_data, m_sr)
    
    # Re-convert to pydub (Internal always stereo for mixing)
    def np_to_pydub(data, sr):
        # Clamp to prevent overflow
        data = np.clip(data, -1.0, 1.0)
        # Reshape for pydub (Interleaved)
        if len(data.shape) == 2:
             data = data.T.flatten()
        
        data_int16 = (data * 32767.0).astype(np.int16)
        return AudioSegment(data_int16.tobytes(), frame_rate=sr, sample_width=2, channels=2)

    music_processed_seg = np_to_pydub(m_processed, m_sr)
    vocal_stereo_seg = np_to_pydub(v_data, v_sr)

    # 2. Sidechain-style volume ducking
    # Duck music by -5dB to ensure vocals cut through clearly
    music_ducked = music_processed_seg.apply_gain(-5.0)
    mixed = music_ducked.overlay(vocal_stereo_seg, position=0)
    
    # 3. FINAL MASTERING LIMITER
    final_data, final_sr = pydub_to_np(mixed)
    master_board = Pedalboard([
        Compressor(threshold_db=-15, ratio=2.0), # Gentler glue
        Limiter(threshold_db=-0.5) # Standard ceiling
    ])
    mastered_data = master_board(final_data, final_sr)
    
    final_song = np_to_pydub(mastered_data, final_sr)
    final_song.export(output_path, format="wav")
    print(f"[Mixer] Success: {output_path} (Mastered)")
