import librosa
import soundfile as sf

def convert_major_minor(input_path, target_key, output_path):
    y, sr = librosa.load(input_path, sr=44100, mono=True)

    harmonic, percussive = librosa.effects.hpss(y)

    # Approximate but stable
    n_steps = -3 if target_key == "C_MINOR" else 3

    shifted = librosa.effects.pitch_shift(
        harmonic,
        sr=sr,
        n_steps=n_steps
    )

    final_audio = shifted + percussive
    final_audio = librosa.util.normalize(final_audio)

    sf.write(output_path, final_audio, sr)
    return output_path
