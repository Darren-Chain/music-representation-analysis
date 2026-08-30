from pathlib import Path
import gc
import numpy as np
import pandas as pd
import soundfile as sf
import torch
from tqdm import tqdm
from transformers import AutoModel

ROOT = Path(__file__).resolve().parents[1]
AUDIO_DIR = ROOT / "music"
METADATA_PATH = ROOT / "data" / "metadata.csv"
OUTPUT_PATH = ROOT / "outputs" / "mert_embeddings.npz"

MODEL_NAME = "m-a-p/MERT-v1-95M"
TARGET_SR = 24000
WINDOW_SEC = 10
MIN_CHUNK_SEC = 1


def resample_linear(y: torch.Tensor, original_sr: int, target_sr: int) -> torch.Tensor:
    if original_sr == target_sr:
        return y
    target_len = round(y.numel() * target_sr / original_sr)
    y = y.view(1, 1, -1)
    y = torch.nn.functional.interpolate(y, size=target_len, mode="linear", align_corners=False)
    return y.view(-1)


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    df = pd.read_csv(METADATA_PATH)
    model = AutoModel.from_pretrained(MODEL_NAME, trust_remote_code=True).to(device)
    model.eval()

    window_samples = WINDOW_SEC * TARGET_SR
    min_samples = MIN_CHUNK_SEC * TARGET_SR
    embeddings = {}

    for _, row in tqdm(df.iterrows(), total=len(df), desc="MERT embeddings"):
        filename = row["filename"]
        path = AUDIO_DIR / filename
        if not path.exists():
            print(f"Missing: {filename}")
            continue

        try:
            data, sr = sf.read(path)
            if data.ndim > 1:
                data = data.mean(axis=1)
            y = torch.tensor(data, dtype=torch.float32, device=device)
            y = resample_linear(y, sr, TARGET_SR)

            chunk_embeddings = []
            for start in range(0, y.numel(), window_samples):
                chunk = y[start:start + window_samples]
                if chunk.numel() < min_samples:
                    continue

                with torch.no_grad():
                    outputs = model(chunk.unsqueeze(0))
                    # Average the time axis so each chunk becomes one 768-D vector.
                    chunk_emb = outputs.last_hidden_state.mean(dim=1).squeeze(0)
                    chunk_embeddings.append(chunk_emb.cpu().numpy())

                del outputs
                if device.type == "cuda":
                    torch.cuda.empty_cache()

            if chunk_embeddings:
                # Average chunks so each song is represented by one 768-D vector.
                embeddings[filename] = np.mean(chunk_embeddings, axis=0)
            else:
                print(f"No valid chunk: {filename}")

            del y, chunk_embeddings
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()

        except Exception as exc:
            print(f"Failed: {filename}: {exc}")

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    np.savez(OUTPUT_PATH, **embeddings)
    print(f"Saved {len(embeddings)} song embeddings: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
