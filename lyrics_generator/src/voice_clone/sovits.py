import os
import torch
import logging
from so_vits_svc_fork.inference.core import Svc

# Global cache for the loaded So-VITS model to avoid reloading on every request
_loaded_svc_model = None
_loaded_model_path = None

def get_sovits_model(model_path, config_path, device=None):
    """
    Lazy loads the So-VITS-SVC model. 
    If the requested model_path is already loaded, returns the cached instance.
    """
    global _loaded_svc_model, _loaded_model_path
    
    if device is None:
        # User explicitly requested CPU-only mode for stability
        # device = "cuda" if torch.cuda.is_available() else "cpu"
        device = "cpu"
        print(f"[SoVITS] Using Device: {device} (Forced for Stability)")

    # Check if we need to load/reload
    if _loaded_svc_model is not None and _loaded_model_path == model_path:
        return _loaded_svc_model

    print(f"[SoVITS] Loading model from {model_path}...")
    
    try:
        svc_model = Svc(
            net_g_path=model_path,
            config_path=config_path,
            device=device,
            cluster_model_path=None # Optional: we can add cluster support later
        )
        
        _loaded_svc_model = svc_model
        _loaded_model_path = model_path
        print(f"[SoVITS] Model loaded successfully on {device}")
        return svc_model
        
    except Exception as e:
        print(f"[SoVITS] Failed to load model: {e}")
        raise e

def convert_sovits(
    source_wav_path, 
    target_wav_path, 
    model_path, 
    config_path, 
    pitch_shift=0,
    auto_predict_f0=False,
    cluster_infer_ratio=0,
    noise_scale=0.4
):
    """
    Performs Voice Conversion using So-VITS-SVC.
    
    Args:
        source_wav_path (str): Input audio (Singing Guide).
        target_wav_path (str): Output path.
        model_path (str): Path to .pth model file.
        config_path (str): Path to .json config file.
        pitch_shift (int): Semitones to shift (0 for no shift).
        auto_predict_f0 (bool): If True, ignores pitch_shift and predicts pitch (good for speech, bad for singing).
    """
    try:
        svc = get_sovits_model(model_path, config_path)
        
        print(f"[SoVITS] Converting {source_wav_path} -> {target_wav_path} (Shift={pitch_shift})")
        
        # Inference
        # allow_no_san is deprecated/removed in some versions, but let's check basic usage
        svc.infer(
            speaker=0, # Single speaker models usually have ID 0
            transpose=pitch_shift,
            auto_predict_f0=auto_predict_f0,
            cluster_infer_ratio=cluster_infer_ratio,
            noise_scale=noise_scale,
            f0_method="crepe", # Best for singing
            source_path=source_wav_path,
            output_path=target_wav_path
        )
        
        if os.path.exists(target_wav_path):
            print(f"[SoVITS] Success! Saved to {target_wav_path}")
            return True
        else:
            print("[SoVITS] Output file not found after inference.")
            return False

    except Exception as e:
        print(f"[SoVITS] Inference Failed: {e}")
        import traceback
        traceback.print_exc()
        return False
