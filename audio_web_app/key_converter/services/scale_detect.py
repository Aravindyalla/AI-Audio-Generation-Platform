import librosa
import numpy as np

# -----------------------------
# ROOT NAMES (12 pitch classes)
# -----------------------------
ROOTS = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]

# -----------------------------
# SCALE TEMPLATES (C-based)
# 1 = note present, 0 = absent
# -----------------------------
SCALE_TEMPLATES = {
    "Major (Ionian)":        [1,0,1,0,1,1,0,1,0,1,0,1],
    "Natural Minor":         [1,0,1,1,0,1,0,1,1,0,1,0],
    "Harmonic Minor":        [1,0,1,1,0,1,0,1,1,0,0,1],
    "Melodic Minor":         [1,0,1,1,0,1,0,1,0,1,0,1],
    "Dorian":                [1,0,1,1,0,1,0,1,0,1,1,0],
    "Phrygian":              [1,1,0,1,0,1,0,1,1,0,1,0],
    "Lydian":                [1,0,1,0,1,0,1,1,0,1,0,1],
    "Mixolydian":            [1,0,1,0,1,1,0,1,0,1,1,0],
    "Locrian":               [1,1,0,1,0,1,1,0,1,0,1,0]
}

# -----------------------------
# ROTATE TEMPLATE FOR ROOT
# -----------------------------
def rotate(template, n):
    return np.roll(template, n)

# -----------------------------
# MAIN DETECTION FUNCTION
# -----------------------------
def detect_scale(audio_path):
    y, sr = librosa.load(audio_path, sr=44100, mono=True)

    # Chroma feature
    chroma = librosa.feature.chroma_stft(y=y, sr=sr)
    chroma_mean = np.mean(chroma, axis=1)

    # Normalize
    if np.max(chroma_mean) > 0:
        chroma_mean /= np.max(chroma_mean)

    best_score = -1
    best_root = None
    best_scale = None

    for scale_name, template in SCALE_TEMPLATES.items():
        base_template = np.array(template)

        for i, root in enumerate(ROOTS):
            rotated_template = rotate(base_template, i)

            score = np.dot(chroma_mean, rotated_template)

            if score > best_score:
                best_score = score
                best_root = root
                best_scale = scale_name

    confidence = round(float(best_score) / np.sum(chroma_mean), 3)

    return {
        "root": best_root,
        "scale": best_scale,
        "confidence": confidence
    }
