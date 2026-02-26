import torch
from transformers import AutoModel, AutoTokenizer, pipeline

try:
    print("Testing SongGen load via pipeline...")
    # SVS models usually need remote code execution enabled.
    pipe = pipeline("text-to-audio", model="LiuZH-19/SongGen_mixed_pro", trust_remote_code=True, device="cpu")
    print("SUCCESS: Model loaded natively via pipeline!")
except Exception as e:
    import traceback
    print("FAILED TO LOAD:")
    traceback.print_exc()
