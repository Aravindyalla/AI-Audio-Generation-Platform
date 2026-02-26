
import os
import subprocess
import shutil
from pathlib import Path

def separate_vocals(input_audio_path, output_dir):
    """
    Separates vocals from the input audio using Demucs.
    Returns the path to the separated vocals file.
    """
    input_path = Path(input_audio_path)
    output_dir = Path(output_dir)
    os.makedirs(output_dir, exist_ok=True)

    print(f"[Separation] Running Demucs on {input_audio_path}...")
    
    # We use the demucs command line interface
    # -n htdemucs: High performance model
    # --two-stems=vocals: Only separate vocals and "other" (faster)
    try:
        import sys
        # Use the current python interpreter to run demucs as a module
        # This ensures we use the venv's dependencies (including torchcodec)
        command = [
            sys.executable,
            "-m",
            "demucs",
            "--two-stems=vocals",
            "-n", "htdemucs", 
            "--shifts=2",
            "--out", str(output_dir),
            str(input_path)
        ]
        
        # Run process
        process = subprocess.run(command, capture_output=True, text=True)
        
        if process.returncode != 0:
            print(f"[Separation] Demucs failed: {process.stderr}")
            raise RuntimeError(f"Demucs failed with exit code {process.returncode}")
            
        print("[Separation] Demucs finished successfully.")
        
        # Locate the output file
        # Demucs structure: output_dir/htdemucs/{track_name}/vocals.wav
        track_name = input_path.stem
        vocals_path = output_dir / "htdemucs" / track_name / "vocals.wav"
        
        if not vocals_path.exists():
             # Fallback if track name mangling occurred
             # Sometimes spaces or special chars change folder name
             potential_dirs = list((output_dir / "htdemucs").glob("*"))
             if potential_dirs:
                 # Guess the most recent or matching one? 
                 # Let's hope for exact match or check single result
                 vocals_path = potential_dirs[0] / "vocals.wav"

        if not vocals_path.exists():
            raise FileNotFoundError(f"Could not find separated vocals at {vocals_path}")
            
        no_vocals_path = vocals_path.parent / "no_vocals.wav"
        return str(vocals_path), str(no_vocals_path)

    except Exception as e:
        print(f"[Separation] Error: {e}")
        # Return none or raise? Raising ensures we don't proceed with bad audio.
        raise e
