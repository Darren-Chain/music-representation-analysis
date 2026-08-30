from pathlib import Path
import pandas as pd
from mutagen.mp3 import MP3

ROOT = Path(__file__).resolve().parents[1]
AUDIO_DIR = ROOT / "music"
METADATA_PATH = ROOT / "data" / "metadata.csv"


def main():
    """Validate filenames in metadata.csv and refresh clip durations from local MP3 files."""
    df = pd.read_csv(METADATA_PATH)
    durations = []
    missing = []

    for filename in df["filename"]:
        path = AUDIO_DIR / filename
        if not path.exists():
            durations.append(float("nan"))
            missing.append(filename)
            continue
        try:
            durations.append(round(MP3(path).info.length, 2))
        except Exception as exc:
            print(f"Could not read {filename}: {exc}")
            durations.append(float("nan"))

    df["clip_duration"] = durations
    df.to_csv(METADATA_PATH, index=False, encoding="utf-8-sig")

    print(f"Updated: {METADATA_PATH}")
    if missing:
        print(f"Missing {len(missing)} audio file(s):")
        for name in missing:
            print(f"  - {name}")


if __name__ == "__main__":
    main()
