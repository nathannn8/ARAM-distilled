"""
Environment bootstrap for ARAM-Distilled.
Run: python setup_env.py
Then: python setup_env.py --verify
"""
import subprocess
import sys
import argparse

# cu128 for driver 591.86 (CUDA 12.8 capable)
# If cu128 fails, fall back to cu124 (more broadly available)
CUDA_TORCH_INDEXES = [
    "https://download.pytorch.org/whl/cu128",
    "https://download.pytorch.org/whl/cu124",
    "https://download.pytorch.org/whl/cu121",
]

# Packages installed AFTER torch — use --extra-index-url so torch isn't
# overwritten by a CPU build from PyPI when resolving transitive deps.
POST_TORCH_PACKAGES = [
    "unsloth",
    "bitsandbytes",
    "peft",
    "trl",
    "datasets",
    "sec-edgar-downloader",
    "google-genai",
    "python-dotenv",
    "requests",
    "beautifulsoup4",
    "lxml",
]


def run(cmd: list) -> int:
    print(f"\n>>> {' '.join(cmd)}")
    return subprocess.run(cmd).returncode


def install_torch_cuda() -> bool:
    """Try each CUDA index until one installs a CUDA-enabled torch."""
    for index_url in CUDA_TORCH_INDEXES:
        print(f"\n[Trying CUDA torch from {index_url}]")
        rc = run([
            sys.executable, "-m", "pip", "install", "--upgrade",
            "torch", "torchvision", "torchaudio",
            "--index-url", index_url,
        ])
        if rc != 0:
            print(f"  Install failed, trying next index...")
            continue

        # Verify CUDA is actually available in the installed build
        result = subprocess.run(
            [sys.executable, "-c",
             "import torch; print(torch.__version__); exit(0 if torch.cuda.is_available() else 1)"],
            capture_output=True, text=True,
        )
        version = result.stdout.strip()
        if result.returncode == 0:
            print(f"  [OK] torch {version} with CUDA installed successfully")
            return True
        else:
            print(f"  [WARN] torch {version} installed but CUDA=False — trying next index")

    return False


def install():
    print("=" * 60)
    print("ARAM-Distilled Environment Setup")
    print("=" * 60)

    # Step 1: CUDA torch (critical — must succeed before anything else)
    print("\n--- Step 1: Install CUDA-enabled PyTorch ---")
    if not install_torch_cuda():
        print("\n[FAIL] Could not install a CUDA-enabled PyTorch.")
        print("  Manual fix: pip install torch --index-url https://download.pytorch.org/whl/cu124")
        return False

    # Step 2: All other packages — use --extra-index-url so torch isn't overwritten
    print("\n--- Step 2: Install ML stack (preserving CUDA torch) ---")
    failures = []
    for pkg in POST_TORCH_PACKAGES:
        rc = run([
            sys.executable, "-m", "pip", "install", "--upgrade", pkg,
            "--extra-index-url", "https://download.pytorch.org/whl/cu124",
        ])
        if rc != 0:
            print(f"[WARN] Failed: {pkg}")
            failures.append(pkg)

    if failures:
        print(f"\n[!] Some packages failed: {failures}")
        print("    Try installing them manually.")
    else:
        print("\n[OK] All packages installed.")

    # Final CUDA check in case a transitive dep downgraded torch
    result = subprocess.run(
        [sys.executable, "-c",
         "import torch; print('torch:', torch.__version__, '| CUDA:', torch.cuda.is_available())"],
        capture_output=True, text=True,
    )
    print(f"\nFinal torch check: {result.stdout.strip()}")
    if "CUDA: False" in result.stdout:
        print("[!] torch was downgraded to CPU build by a dependency.")
        print("    Re-running: pip install torch --index-url ...")
        install_torch_cuda()

    print("\nNow run: python setup_env.py --verify")
    return len(failures) == 0


def verify():
    print("=" * 60)
    print("Verifying Environment")
    print("=" * 60)
    ok = True

    # Torch + CUDA
    try:
        import torch
        cuda = torch.cuda.is_available()
        print(f"PyTorch : {torch.__version__}")
        print(f"CUDA    : {cuda}")
        if cuda:
            print(f"GPU     : {torch.cuda.get_device_name(0)}")
            vram = torch.cuda.get_device_properties(0).total_memory / 1e9
            print(f"VRAM    : {vram:.1f} GB")
        else:
            print("[FAIL] CUDA not available — run: python setup_env.py (not --verify)")
            ok = False
    except ImportError:
        print("[FAIL] torch not installed")
        ok = False

    # Other packages — catch all exceptions so verify never crashes mid-list
    for pkg, import_name in [
        ("unsloth", "unsloth"),
        ("bitsandbytes", "bitsandbytes"),
        ("peft", "peft"),
        ("trl", "trl"),
        ("datasets", "datasets"),
        ("sec_edgar_downloader", "sec_edgar_downloader"),
        ("google-genai", "google.genai"),
        ("dotenv", "dotenv"),
        ("groq", "groq"),
        ("openai", "openai"),
    ]:
        try:
            __import__(import_name)
            print(f"[OK] {pkg}")
        except ImportError:
            print(f"[FAIL] {pkg} — not installed")
            ok = False
        except Exception as e:
            # Packages like unsloth raise RuntimeError/NotImplementedError when
            # CUDA is absent — treat as present but note the warning
            print(f"[WARN] {pkg} installed but raised on import (expected without CUDA): {type(e).__name__}")

    print("\n" + ("All checks passed." if ok else "[!] Some checks failed — see above."))
    return ok


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--verify", action="store_true", help="Only verify, do not install")
    args = parser.parse_args()

    if args.verify:
        sys.exit(0 if verify() else 1)
    else:
        install()
