from pathlib import Path

import librosa
import numpy as np
import pandas as pd
from tqdm import tqdm


# ------------------------------------------------------------
# Project paths
# ------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent
METADATA_PATH = PROJECT_ROOT / "data" / "metadata.csv"
AUDIO_DIR = PROJECT_ROOT / "music"
OUTPUT_PATH = PROJECT_ROOT / "data" / "metadata_with_baseline.csv"

# Original baseline preprocessing setting
TARGET_SR = 22050


def extract_features(audio_path: Path) -> dict:
    """
    Extract the traditional audio features used in the original baseline.

    Important:
    - Each MP3 is assumed to have already been manually clipped.
    - The entire clipped MP3 is analyzed.
    - Audio is resampled to 22,050 Hz and converted to mono.
    """

    # 1. Load the manually clipped audio
    y, sr = librosa.load(
        audio_path,
        sr=TARGET_SR,
        mono=True,
    )

    # 2. BPM / tempo
    onset_env = librosa.onset.onset_strength(y=y, sr=sr)
    tempo = librosa.beat.tempo(
        onset_envelope=onset_env,
        sr=sr,
    )

    # librosa versions may return either a scalar or a one-element array
    bpm = float(np.asarray(tempo).reshape(-1)[0])

    # 3. RMS Energy
    rms = librosa.feature.rms(y=y)
    mean_rms = float(np.mean(rms))

    # 4. Spectral Centroid
    centroid = librosa.feature.spectral_centroid(y=y, sr=sr)
    mean_centroid = float(np.mean(centroid))

    # 5. Spectral Contrast
    contrast = librosa.feature.spectral_contrast(y=y, sr=sr)
    mean_contrast = float(np.mean(contrast))

    # 6. Zero Crossing Rate
    zcr = librosa.feature.zero_crossing_rate(y=y)
    mean_zcr = float(np.mean(zcr))

    # 7. MFCC: 13 coefficients, averaged over time
    mfccs = librosa.feature.mfcc(
        y=y,
        sr=sr,
        n_mfcc=13,
    )
    mean_mfccs = np.mean(mfccs, axis=1)

    features = {
        "bpm": round(bpm, 2),
        "rms_energy": round(mean_rms, 4),
        "spectral_centroid": round(mean_centroid, 2),
        "spectral_contrast": round(mean_contrast, 2),
        "zero_crossing_rate": round(mean_zcr, 4),
    }

    for i, value in enumerate(mean_mfccs, start=1):
        features[f"mfcc_{i}"] = round(float(value), 4)

    return features


def main() -> None:
    # --------------------------------------------------------
    # Load canonical metadata
    # --------------------------------------------------------
    if not METADATA_PATH.exists():
        raise FileNotFoundError(
            f"Metadata file not found:\n{METADATA_PATH}"
        )

    if not AUDIO_DIR.exists():
        raise FileNotFoundError(
            f"Audio directory not found:\n{AUDIO_DIR}"
        )

    df = pd.read_csv(METADATA_PATH)

    if "filename" not in df.columns:
        raise ValueError(
            "metadata.csv must contain a 'filename' column."
        )

    print(f"Loaded {len(df)} songs from: {METADATA_PATH}")
    print(f"Audio directory: {AUDIO_DIR}")
    print("Extracting traditional baseline features...\n")

    feature_rows = []

    for _, row in tqdm(df.iterrows(), total=len(df)):
        filename = str(row["filename"])
        audio_path = AUDIO_DIR / filename

        if not audio_path.exists():
            print(f"\nWarning: audio file not found: {filename}")

            missing = {
                "bpm": np.nan,
                "rms_energy": np.nan,
                "spectral_centroid": np.nan,
                "spectral_contrast": np.nan,
                "zero_crossing_rate": np.nan,
            }

            for i in range(1, 14):
                missing[f"mfcc_{i}"] = np.nan

            feature_rows.append(missing)
            continue

        try:
            features = extract_features(audio_path)
            feature_rows.append(features)

        except Exception as exc:
            print(f"\nError processing {filename}: {exc}")

            failed = {
                "bpm": np.nan,
                "rms_energy": np.nan,
                "spectral_centroid": np.nan,
                "spectral_contrast": np.nan,
                "zero_crossing_rate": np.nan,
            }

            for i in range(1, 14):
                failed[f"mfcc_{i}"] = np.nan

            feature_rows.append(failed)

    # --------------------------------------------------------
    # Append features to metadata and save
    # --------------------------------------------------------
    feature_df = pd.DataFrame(feature_rows)
    result = pd.concat(
        [df.reset_index(drop=True), feature_df],
        axis=1,
    )

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(
        OUTPUT_PATH,
        index=False,
        encoding="utf-8-sig",
    )

    print("\nBaseline feature extraction complete.")
    print(f"Saved to: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()