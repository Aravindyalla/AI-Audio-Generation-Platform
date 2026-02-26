
import os
import sys

# Add src to path
sys.path.append(os.path.join(os.path.dirname(__file__), '../../'))

from src.tts.sing_tts import lyrics_to_voice

def test_generation():
    print("Testing TTS generation...")
    lyrics = "Hello world, this is a test of the emergency broadcast system."
    output_path = os.path.abspath("test_output.wav")
    
    # Use a dummy reference if you have one, or None
    # If we have a reference, use it.
    reference = r"C:\Users\Admin\Downloads\ai_song_studio\resources\reference_vocal.wav" 
    if not os.path.exists(reference):
        reference = None
        print("No reference found, using generic guide.")
    else:
        print(f"Using reference: {reference}")

    try:
        lyrics_to_voice(lyrics, output_path, reference_wav=reference)
        print(f"Success! Output at {output_path}")
        import soundfile as sf
        d, sr = sf.read(output_path)
        print(f"Output shape: {d.shape}, SR: {sr}")
    except Exception as e:
        print(f"Error: {e}")
        import traceback
        with open("error_log.txt", "w") as f:
            f.write(f"Error: {e}\n")
            traceback.print_exc(file=f)
        traceback.print_exc()

if __name__ == "__main__":
    test_generation()
