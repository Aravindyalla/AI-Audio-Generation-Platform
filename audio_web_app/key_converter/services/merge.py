import librosa
import soundfile as sf

# 12 pitch classes (fixed reference)
NOTE_TO_INDEX = {
    "C": 0, "C#": 1, "D": 2, "D#": 3,
    "E": 4, "F": 5, "F#": 6, "G": 7,
    "G#": 8, "A": 9, "A#": 10, "B": 11
}

def parse_key(key_str: str):
    """
    Example inputs:
    'A# Minor'
    'F Major'
    """
    parts = key_str.split()
    root = parts[0]
    scale = parts[1]
    return root, scale

def convert_song(
    input_path: str,
    detected_key: str,
    target_root: str,
    target_scale: str,
    output_path: str
):
    # Load audio
    y, sr = librosa.load(input_path, sr=44100, mono=True)

    # -----------------------------
    # Parse keys
    # -----------------------------
    detected_root, detected_scale = parse_key(detected_key)

    detected_index = NOTE_TO_INDEX[detected_root]
    target_index = NOTE_TO_INDEX[target_root]

    # -----------------------------
    # Calculate EXACT semitone shift
    # -----------------------------
    n_steps = target_index - detected_index

    # -----------------------------
    # Apply pitch shift
    # -----------------------------
    y_shifted = librosa.effects.pitch_shift(
        y,
        sr=sr,
        n_steps=n_steps
    )

    # Normalize output
    y_shifted = librosa.util.normalize(y_shifted)

    # Save
    sf.write(output_path, y_shifted, sr)
