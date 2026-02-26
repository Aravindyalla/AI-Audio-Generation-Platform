#!/usr/bin/env python3
"""
Test script to verify the environment and dependencies.
Run this before starting the app to ensure everything is set up correctly.
"""

import sys
print(f"Python version: {sys.version}")

try:
    import torch
    print(f"PyTorch version: {torch.__version__}")
    print(f"CUDA available: {torch.cuda.is_available()}")
except ImportError as e:
    print(f"Error importing torch: {e}")
    sys.exit(1)

try:
    import numpy as np
    print(f"NumPy version: {np.__version__}")
except ImportError as e:
    print(f"Error importing numpy: {e}")
    sys.exit(1)

try:
    import soundfile as sf
    print(f"Soundfile version: {sf.__version__}")
except ImportError as e:
    print(f"Error importing soundfile: {e}")
    sys.exit(1)

try:
    from diffusers import AudioLDM2Pipeline
    print("Diffusers AudioLDM2Pipeline imported successfully")
except ImportError as e:
    print(f"Error importing AudioLDM2Pipeline: {e}")
    sys.exit(1)

try:
    import fastapi
    print(f"FastAPI version: {fastapi.__version__}")
except ImportError as e:
    print(f"Error importing fastapi: {e}")
    sys.exit(1)

try:
    import uvicorn
    print(f"Uvicorn version: {uvicorn.__version__}")
except ImportError as e:
    print(f"Error importing uvicorn: {e}")
    sys.exit(1)

print("\nAll dependencies are installed correctly!")
print("You can now run the app with: python -m uvicorn app:app --reload --port 8001")