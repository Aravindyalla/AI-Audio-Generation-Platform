import librosa
import numpy as np

# Very simple genre mapping based on audio features
# (Lightweight & CPU-friendly)

def detect_genre(audio_path):
    y, sr = librosa.load(audio_path, sr=22050, mono=True)

    # Feature extraction
    spectral_centroid = np.mean(librosa.feature.spectral_centroid(y=y, sr=sr))
    tempo, _ = librosa.beat.beat_track(y=y, sr=sr)
    chroma = np.mean(librosa.feature.chroma_stft(y=y, sr=sr), axis=1)

    # Heuristic genre classification (practical approach)
    if spectral_centroid < 1500 and tempo < 90:
        return "Classical / Devotional"
    elif spectral_centroid < 2000 and tempo < 110:
        return "Instrumental"
    elif tempo > 130 and spectral_centroid > 2500:
        return "EDM"
    elif tempo > 110:
        return "Pop"
    else:
        return "Cinematic / Background"
