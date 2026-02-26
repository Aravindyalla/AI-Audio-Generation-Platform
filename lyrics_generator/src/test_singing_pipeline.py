import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.tts.sing_tts import lyrics_to_voice
import shutil

def test_singing_generation():
    print("Testing Singing Generation (Bark)...")
    output_path = "outputs/tests/test_singing.wav"
    if os.path.exists(output_path): os.remove(output_path)
    
    lyrics = "Oh baby, I love you so much, yeah!"
    
    try:
        # Mode: Song -> Bark
        lyrics_to_voice(lyrics, output_path, prompt="Male Singer", output_mode="song")
        
        if os.path.exists(output_path) and os.path.getsize(output_path) > 1000:
            print(f"SUCCESS: Singing generated at {output_path}")
        else:
            print("FAILURE: Singing file missing or empty.")
            
    except Exception as e:
        print(f"FAILURE: Exception during singing generation: {e}")

def test_speech_generation():
    print("\nTesting Speech Generation (Edge-TTS)...")
    output_path = "outputs/tests/test_speech.wav"
    if os.path.exists(output_path): os.remove(output_path)
    
    lyrics = "This is a spoken test message."
    
    try:
        # Mode: Speech -> Edge-TTS
        lyrics_to_voice(lyrics, output_path, prompt="Narrator", output_mode="speech")
        
        if os.path.exists(output_path) and os.path.getsize(output_path) > 1000:
            print(f"SUCCESS: Speech generated at {output_path}")
        else:
            print("FAILURE: Speech file missing or empty.")
            
    except Exception as e:
        print(f"FAILURE: Exception during speech generation: {e}")

if __name__ == "__main__":
    os.makedirs("outputs/tests", exist_ok=True)
    test_singing_generation()
    test_speech_generation()
