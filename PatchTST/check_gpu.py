"""
Run this first to verify your GPU / CUDA setup before training.

    python check_gpu.py

If CUDA is not found it will print the exact pip command to re-install
PyTorch with CUDA support for your platform.
"""

import sys

print(f"Python : {sys.version}")

try:
    import torch
    print(f"PyTorch: {torch.__version__}")
    print(f"CUDA available : {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"CUDA version   : {torch.version.cuda}")
        print(f"GPU count      : {torch.cuda.device_count()}")
        for i in range(torch.cuda.device_count()):
            props = torch.cuda.get_device_properties(i)
            print(f"  GPU {i}: {props.name}  "
                  f"({props.total_memory / 1024**3:.1f} GB VRAM)")
        # Quick tensor round-trip
        t = torch.ones(4, 4).cuda()
        print(f"\nTest tensor on GPU: {t.device}  OK")
        print("\n✓ GPU is ready. You can run: python run_experiment.py")
    else:
        print("\n✗ CUDA not available with the current PyTorch build.")
        print("\nRe-install PyTorch WITH CUDA support:")
        print("  # For CUDA 12.1 (most common on modern NVIDIA GPUs):")
        print("  pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121")
        print()
        print("  # For CUDA 11.8:")
        print("  pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118")
        print()
        print("Check your CUDA version with:  nvidia-smi")
        print("Then pick the matching whl URL from: https://pytorch.org/get-started/locally/")
except ImportError:
    print("PyTorch not installed.")
    print("Install with CUDA support:")
    print("  pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121")
