"""
setup_repo.py
Run once by the team lead to initialize the locked repository folder structure,
__init__.py files, and placeholder directories so all 3 teammates can work in parallel.
"""

from pathlib import Path

DIRS = [
    "track1_visual",
    "track2_audio_train",
    "track3_demo_ui/templates",
    "track3_demo_ui/static",
    "demo_samples",
    "checkpoints",
    "cached_features",
]

INIT_FILES = [
    "track1_visual/__init__.py",
    "track2_audio_train/__init__.py",
    "track3_demo_ui/__init__.py",
]

GITIGNORE_CONTENT = """# Python & Virtual Environments
__pycache__/
*.py[cod]
venv/
.venv/
env/

# Large Datasets, Cached Features & Model Weights
cached_features/
*.npy
*.mp4
*.wav
checkpoints/*.pth

# OS / IDE
.DS_Store
.vscode/
.idea/
"""


def main() -> None:
    root = Path(".")
    for d in DIRS:
        path = root / d
        path.mkdir(parents=True, exist_ok=True)
        print(f"[OK] Created directory: {d}/")

    for init_file in INIT_FILES:
        path = root / init_file
        if not path.exists():
            path.write_text("# Package initializer\n", encoding="utf-8")
            print(f"[OK] Created file:      {init_file}")

    gitignore = root / ".gitignore"
    if not gitignore.exists():
        gitignore.write_text(GITIGNORE_CONTENT, encoding="utf-8")
        print("[OK] Created file:      .gitignore")

    print("\nSetup complete! Next steps:")
    print("1. Ensure AGENTS_GUIDELINES.md, contracts.py, and requirements.txt are in this root folder.")
    print("2. Install GPU PyTorch: pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121")
    print("3. Install remaining packages: pip install -r requirements.txt")
    print("4. Ensure 'ffmpeg' is installed on your system PATH.")


if __name__ == "__main__":
    main()