import argparse
import json
from pathlib import Path

import numpy as np
import torch


class EEGCNN1D(torch.nn.Module):
    def __init__(self, in_ch: int, n_cls: int):
        super().__init__()
        self.features = torch.nn.Sequential(
            torch.nn.Conv1d(in_ch, 64, kernel_size=7, padding=3),
            torch.nn.BatchNorm1d(64),
            torch.nn.ReLU(),
            torch.nn.MaxPool1d(2),
            torch.nn.Conv1d(64, 128, kernel_size=5, padding=2),
            torch.nn.BatchNorm1d(128),
            torch.nn.ReLU(),
            torch.nn.MaxPool1d(2),
            torch.nn.Conv1d(128, 128, kernel_size=3, padding=1),
            torch.nn.ReLU(),
            torch.nn.AdaptiveAvgPool1d(1),
        )
        self.classifier = torch.nn.Sequential(
            torch.nn.Flatten(),
            torch.nn.Dropout(0.3),
            torch.nn.Linear(128, n_cls),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        return self.classifier(x)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Predict spoken word labels from EEG windows using a trained CNN model."
    )
    parser.add_argument("--model-path", type=str, default="eeg_speech_cnn1d_c.pt")
    parser.add_argument("--x-path", type=str, default=None, help="Path to X windows .npy")
    parser.add_argument("--label-map-path", type=str, default="label_map.json")
    parser.add_argument("--sample-index", type=int, default=0, help="Start sample index")
    parser.add_argument("--num-samples", type=int, default=5, help="How many samples to predict")
    parser.add_argument("--top-k", type=int, default=3, help="Top-k predictions per sample")
    parser.add_argument("--out-json", type=str, default="predictions.json")
    return parser.parse_args()


def resolve_x_path(x_arg: str | None) -> Path:
    if x_arg:
        x_path = Path(x_arg)
        if not x_path.exists():
            raise FileNotFoundError(f"X file not found: {x_path}")
        return x_path

    candidates = [
        Path("X_windows.npy"),
        Path("X.npy"),
        Path(r"D:\_arrays_windows_minor\_arrays_windows_minor\X_windows.npy"),
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate

    raise FileNotFoundError(
        "Could not find X file. Pass --x-path or place X_windows.npy in project folder."
    )


def ensure_time_channel(X: np.ndarray) -> np.ndarray:
    if X.ndim != 3:
        raise ValueError("Expected X with shape (samples, time, channels) or (samples, channels, time).")
    if X.shape[1] < X.shape[2]:
        return np.transpose(X, (0, 2, 1)).astype(np.float32, copy=False)
    return X.astype(np.float32, copy=False)


def load_id_to_name(label_map_path: Path) -> dict[int, str]:
    if not label_map_path.exists():
        return {}
    with open(label_map_path, "r", encoding="utf-8") as f:
        name_to_id = json.load(f)
    return {int(v): str(k) for k, v in name_to_id.items()}


def main() -> None:
    args = parse_args()

    model_path = Path(args.model_path)
    if not model_path.exists():
        raise FileNotFoundError(f"Model file not found: {model_path}")

    x_path = resolve_x_path(args.x_path)
    X = np.load(x_path, allow_pickle=True)
    X = ensure_time_channel(X)

    ckpt = torch.load(model_path, map_location="cpu")
    class_ids = np.array(ckpt["class_ids"], dtype=np.int64)
    n_classes = len(class_ids)

    n_channels = int(X.shape[2])
    model = EEGCNN1D(in_ch=n_channels, n_cls=n_classes)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()

    id_to_name = load_id_to_name(Path(args.label_map_path))

    start = max(0, args.sample_index)
    end = min(X.shape[0], start + max(1, args.num_samples))
    if start >= end:
        raise ValueError("Invalid sample range. Check --sample-index and --num-samples.")

    batch = torch.from_numpy(np.transpose(X[start:end], (0, 2, 1)))
    with torch.no_grad():
        logits = model(batch)
        probs = torch.softmax(logits, dim=1).numpy()

    results = []
    top_k = min(max(1, args.top_k), n_classes)
    for i in range(probs.shape[0]):
        sample_probs = probs[i]
        top_idx = np.argsort(sample_probs)[::-1][:top_k]
        top_preds = []
        for idx in top_idx:
            class_id = int(class_ids[idx])
            top_preds.append(
                {
                    "class_id": class_id,
                    "label": id_to_name.get(class_id, str(class_id)),
                    "probability": float(sample_probs[idx]),
                }
            )

        pred_class_id = int(class_ids[int(np.argmax(sample_probs))])
        result = {
            "sample_index": int(start + i),
            "predicted_class_id": pred_class_id,
            "predicted_label": id_to_name.get(pred_class_id, str(pred_class_id)),
            "top_k": top_preds,
        }
        results.append(result)

    out_path = Path(args.out_json)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    print("Prediction complete.")
    print(f"Model: {model_path.resolve()}")
    print(f"Input X: {x_path.resolve()}")
    print(f"Predictions saved: {out_path.resolve()}")
    print("Preview:")
    for r in results[: min(3, len(results))]:
        print(
            f"  sample {r['sample_index']} -> {r['predicted_label']} "
            f"(class_id={r['predicted_class_id']})"
        )


if __name__ == "__main__":
    main()
