import librosa
import numpy as np

# 12 roots
ROOTS = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]

# C-based templates
C_MAJOR = np.array([1, 0, 1, 0, 1, 1, 0, 1, 0, 1, 0, 1])
C_MINOR = np.array([1, 0, 1, 1, 0, 1, 0, 1, 1, 0, 1, 0])

def analyze_song(audio_path: str):
    y, sr = librosa.load(audio_path, sr=44100, mono=True)

    chroma = librosa.feature.chroma_stft(y=y, sr=sr)
    chroma_mean = chroma.mean(axis=1)

    if chroma_mean.max() > 0:
        chroma_mean /= chroma_mean.max()

    best_score = -1
    best_key = None

    for i, root in enumerate(ROOTS):
        major_score = np.dot(chroma_mean, np.roll(C_MAJOR, i))
        minor_score = np.dot(chroma_mean, np.roll(C_MINOR, i))

        if major_score > best_score:
            best_score = major_score
            best_key = f"{root} Major"

        if minor_score > best_score:
            best_score = minor_score
            best_key = f"{root} Minor"

    confidence = round(float(best_score / chroma_mean.sum()), 3)

    return {
        "detected_key": best_key,
        "confidence": confidence
    }
