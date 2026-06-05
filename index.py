import argparse
import json
from pathlib import Path

import joblib
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
	ConfusionMatrixDisplay,
	accuracy_score,
	classification_report,
	confusion_matrix,
	matthews_corrcoef,
	precision_recall_fscore_support,
	roc_auc_score,
	roc_curve,
)
from sklearn.model_selection import GroupShuffleSplit, train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, label_binarize

matplotlib.use("Agg")

def parse_args() -> argparse.Namespace:
	parser = argparse.ArgumentParser(
		description="Train an EEG speech-intent classifier and report metrics."
	)
	parser.add_argument("--x-path", type=str, default=None, help="Path to X numpy file")
	parser.add_argument("--y-path", type=str, default=None, help="Path to y numpy file")
	parser.add_argument(
		"--metadata-path",
		type=str,
		default="metadata.csv",
		help="Optional metadata CSV for grouped split by participant+trial",
	)
	parser.add_argument(
		"--label-map-path",
		type=str,
		default="label_map.json",
		help="Path to label map JSON",
	)
	parser.add_argument("--test-size", type=float, default=0.2)
	parser.add_argument("--random-state", type=int, default=42)
	parser.add_argument(
		"--model-type",
		type=str,
		default="mlp",
		choices=["mlp", "cnn1d"],
		help="Model to train: classic MLP or 1D CNN (PyTorch).",
	)
	parser.add_argument("--epochs", type=int, default=20, help="CNN training epochs")
	parser.add_argument("--batch-size", type=int, default=128, help="CNN batch size")
	parser.add_argument("--learning-rate", type=float, default=1e-3, help="CNN learning rate")
	parser.add_argument("--model-out", type=str, default="eeg_speech_model.joblib")
	parser.add_argument("--metrics-out", type=str, default="metrics.json")
	parser.add_argument("--cm-plot", type=str, default="confusion_matrix.png")
	parser.add_argument("--roc-plot", type=str, default="roc_curves.png")
	parser.add_argument("--loss-plot", type=str, default="training_loss_curve.png")
	return parser.parse_args()


def resolve_default_data_paths(x_arg: str | None, y_arg: str | None) -> tuple[Path, Path]:
	if x_arg and y_arg:
		return Path(x_arg), Path(y_arg)

	candidates = [
		(Path("X_windows.npy"), Path("y.npy")),
		(Path("X.npy"), Path("y.npy")),
		(
			Path(r"D:\_arrays_windows_minor\_arrays_windows_minor\X_windows.npy"),
			Path(r"D:\_arrays_windows_minor\_arrays_windows_minor\y.npy"),
		),
	]

	for x_path, y_path in candidates:
		if x_path.exists() and y_path.exists():
			return x_path, y_path

	raise FileNotFoundError(
		"Could not find X/y files. Pass --x-path and --y-path, or place "
		"X_windows.npy and y.npy in the project folder."
	)


def to_1d_labels(y: np.ndarray) -> np.ndarray:
	if y.ndim == 2 and y.shape[1] > 1:
		return np.argmax(y, axis=1)
	if y.ndim == 2 and y.shape[1] == 1:
		return y[:, 0]
	return y.reshape(-1)


def extract_eeg_features(X: np.ndarray) -> np.ndarray:
	"""Build compact features for the tabular MLP path."""
	if X.ndim == 2:
		return X.astype(np.float32, copy=False)

	if X.ndim == 3:
		# Handles (samples, time, channels) or (samples, channels, time) robustly.
		if X.shape[1] < X.shape[2]:
			time_axis = 2
		else:
			time_axis = 1

		means = np.mean(X, axis=time_axis)
		stds = np.std(X, axis=time_axis)
		mins = np.min(X, axis=time_axis)
		maxs = np.max(X, axis=time_axis)
		ptp = np.ptp(X, axis=time_axis)
		feat = np.concatenate([means, stds, mins, maxs, ptp], axis=1)
		return feat.astype(np.float32, copy=False)

	# Fallback for uncommon shapes.
	return X.reshape(X.shape[0], -1).astype(np.float32, copy=False)


def ensure_time_channel(X: np.ndarray) -> np.ndarray:
	"""Return windows in (samples, time, channels) for CNN input."""
	if X.ndim != 3:
		raise ValueError("CNN1D expects X with shape (samples, time, channels) or (samples, channels, time).")
	if X.shape[1] < X.shape[2]:
		return np.transpose(X, (0, 2, 1)).astype(np.float32, copy=False)
	return X.astype(np.float32, copy=False)


def train_mlp(X_train: np.ndarray, y_train: np.ndarray, random_state: int) -> Pipeline:
	model = Pipeline(
		steps=[
			("scaler", StandardScaler()),
			(
				"mlp",
				MLPClassifier(
					hidden_layer_sizes=(256, 128),
					activation="relu",
					alpha=1e-4,
					batch_size=64,
					learning_rate_init=1e-3,
					max_iter=250,
					early_stopping=True,
					validation_fraction=0.1,
					n_iter_no_change=15,
					random_state=random_state,
				),
			),
		],
	)
	model.fit(X_train, y_train)
	return model


def train_cnn1d(
	X_train: np.ndarray,
	y_train: np.ndarray,
	X_test: np.ndarray,
	y_test: np.ndarray,
	class_ids: np.ndarray,
	epochs: int,
	batch_size: int,
	learning_rate: float,
	random_state: int,
) -> tuple[dict, np.ndarray, np.ndarray, list[float]]:
	try:
		import torch
	except ImportError as exc:
		raise ImportError(
			"PyTorch is required for --model-type cnn1d. Install torch first."
		) from exc

	torch.manual_seed(random_state)
	np.random.seed(random_state)

	class_to_idx = {int(c): i for i, c in enumerate(class_ids)}
	y_train_idx = np.array([class_to_idx[int(y)] for y in y_train], dtype=np.int64)
	y_test_idx = np.array([class_to_idx[int(y)] for y in y_test], dtype=np.int64)

	X_train_t = torch.from_numpy(np.transpose(X_train, (0, 2, 1)))
	X_test_t = torch.from_numpy(np.transpose(X_test, (0, 2, 1)))
	y_train_t = torch.from_numpy(y_train_idx)

	train_ds = torch.utils.data.TensorDataset(X_train_t, y_train_t)
	train_loader = torch.utils.data.DataLoader(train_ds, batch_size=batch_size, shuffle=True)

	device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
	n_channels = X_train_t.shape[1]
	n_classes = len(class_ids)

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

		def forward(self, x):
			x = self.features(x)
			return self.classifier(x)

	model = EEGCNN1D(n_channels, n_classes).to(device)
	criterion = torch.nn.CrossEntropyLoss()
	optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
	epoch_losses: list[float] = []

	for epoch in range(epochs):
		model.train()
		running_loss = 0.0
		for xb, yb in train_loader:
			xb = xb.to(device)
			yb = yb.to(device)
			optimizer.zero_grad()
			logits = model(xb)
			loss = criterion(logits, yb)
			loss.backward()
			optimizer.step()
			running_loss += loss.item() * xb.size(0)

		avg_loss = running_loss / len(train_ds)
		epoch_losses.append(float(avg_loss))
		print(f"Epoch {epoch + 1}/{epochs} - loss: {avg_loss:.4f}")

	model.eval()
	with torch.no_grad():
		logits = model(X_test_t.to(device)).cpu()
		proba_idx = torch.softmax(logits, dim=1).numpy()
		pred_idx = np.argmax(proba_idx, axis=1)

	idx_to_class = {v: k for k, v in class_to_idx.items()}
	y_pred = np.array([idx_to_class[int(i)] for i in pred_idx], dtype=np.int64)
	y_proba = np.zeros((len(y_test), len(class_ids)), dtype=np.float32)
	for i, class_id in enumerate(class_ids):
		class_idx = class_to_idx[int(class_id)]
		y_proba[:, i] = proba_idx[:, class_idx]

	artifact = {
		"state_dict": model.state_dict(),
		"class_ids": class_ids.tolist(),
		"input_shape": [int(X_train.shape[1]), int(X_train.shape[2])],
		"model_type": "cnn1d",
		"y_test_idx": y_test_idx.tolist(),
	}
	return artifact, y_pred, y_proba, epoch_losses


def load_label_map(path: Path) -> dict[int, str]:
	if not path.exists():
		return {}
	with open(path, "r", encoding="utf-8") as f:
		name_to_id = json.load(f)
	return {int(v): str(k) for k, v in name_to_id.items()}


def build_groups(metadata_path: Path, n_samples: int) -> np.ndarray | None:
	if not metadata_path.exists():
		return None

	metadata = pd.read_csv(metadata_path)
	if len(metadata) != n_samples:
		print(
			"Warning: metadata rows do not match samples. "
			"Grouped split will be skipped."
		)
		return None

	if not {"participant", "trial"}.issubset(metadata.columns):
		return None

	groups = metadata["participant"].astype(str) + "_T" + metadata["trial"].astype(str)
	return groups.to_numpy()


def plot_confusion_matrix(cm: np.ndarray, labels: list[str], out_path: Path) -> None:
	fig, ax = plt.subplots(figsize=(10, 8))
	disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=labels)
	disp.plot(ax=ax, cmap="Blues", colorbar=False, xticks_rotation=45)
	plt.title("Confusion Matrix")
	plt.tight_layout()
	plt.savefig(out_path, dpi=600)
	plt.close(fig)


def plot_multiclass_roc(
	y_test: np.ndarray,
	y_proba: np.ndarray,
	class_ids: np.ndarray,
	id_to_name: dict[int, str],
	out_path: Path,
) -> None:
	if y_proba.ndim != 2 or y_proba.shape[1] < 2:
		return

	y_bin = label_binarize(y_test, classes=class_ids)
	if y_bin.shape[1] != y_proba.shape[1]:
		return

	fig, ax = plt.subplots(figsize=(10, 8))
	for i, class_id in enumerate(class_ids):
		fpr, tpr, _ = roc_curve(y_bin[:, i], y_proba[:, i])
		auc_val = roc_auc_score(y_bin[:, i], y_proba[:, i])
		label = f"{id_to_name.get(int(class_id), str(class_id))} (AUC={auc_val:.3f})"
		ax.plot(fpr, tpr, label=label)

	ax.plot([0, 1], [0, 1], "k--", linewidth=1)
	ax.set_title("One-vs-Rest ROC Curves")
	ax.set_xlabel("False Positive Rate")
	ax.set_ylabel("True Positive Rate")
	ax.legend(loc="lower right", fontsize=8)
	plt.tight_layout()
	plt.savefig(out_path, dpi=150)
	plt.close(fig)


def plot_training_loss(epoch_losses: list[float], out_path: Path) -> None:
	if not epoch_losses:
		return

	epochs = np.arange(1, len(epoch_losses) + 1)
	fig, ax = plt.subplots(figsize=(10, 6))
	ax.plot(epochs, epoch_losses, marker="o", linewidth=2)
	ax.set_title("Training Loss vs Epoch")
	ax.set_xlabel("Epoch")
	ax.set_ylabel("Cross-Entropy Loss")
	ax.grid(alpha=0.3)
	plt.tight_layout()
	plt.savefig(out_path, dpi=300)
	plt.close(fig)


def main() -> None:
	args = parse_args()

	x_path, y_path = resolve_default_data_paths(args.x_path, args.y_path)
	label_map_path = Path(args.label_map_path)
	metadata_path = Path(args.metadata_path)

	X = np.load(x_path, allow_pickle=True)
	y = np.load(y_path, allow_pickle=True)
	y_labels = to_1d_labels(y).astype(int)

	if X.shape[0] != y_labels.shape[0]:
		raise ValueError(f"X samples ({X.shape[0]}) != y samples ({y_labels.shape[0]})")

	id_to_name = load_label_map(label_map_path)
	groups = build_groups(metadata_path, len(y_labels))
	all_idx = np.arange(len(y_labels))

	if groups is not None:
		splitter = GroupShuffleSplit(
			n_splits=1, test_size=args.test_size, random_state=args.random_state
		)
		train_idx, test_idx = next(splitter.split(all_idx, y_labels, groups=groups))
		y_train, y_test = y_labels[train_idx], y_labels[test_idx]
		print("Using grouped split by participant+trial.")
	else:
		train_idx, test_idx, y_train, y_test = train_test_split(
			all_idx,
			y_labels,
			test_size=args.test_size,
			random_state=args.random_state,
			stratify=y_labels,
		)
		print("Using stratified random split.")

	class_ids = np.unique(y_labels)
	epoch_losses: list[float] = []

	if args.model_type == "mlp":
		X_features = extract_eeg_features(X)
		X_train, X_test = X_features[train_idx], X_features[test_idx]
		model = train_mlp(X_train, y_train, args.random_state)
		y_pred = model.predict(X_test)
		y_proba = model.predict_proba(X_test)
		model_artifact = {
			"pipeline": model,
			"class_ids": model.named_steps["mlp"].classes_.tolist(),
			"label_names": {str(k): v for k, v in id_to_name.items()},
			"model_type": "mlp",
		}
		n_features = int(X_features.shape[1])
	else:
		X_raw = ensure_time_channel(X)
		X_train, X_test = X_raw[train_idx], X_raw[test_idx]
		model_artifact, y_pred, y_proba, epoch_losses = train_cnn1d(
			X_train=X_train,
			y_train=y_train,
			X_test=X_test,
			y_test=y_test,
			class_ids=class_ids,
			epochs=args.epochs,
			batch_size=args.batch_size,
			learning_rate=args.learning_rate,
			random_state=args.random_state,
		)
		model_artifact["label_names"] = {str(k): v for k, v in id_to_name.items()}
		n_features = int(X_raw.shape[1] * X_raw.shape[2])

	class_ids = np.array(model_artifact["class_ids"])

	precision_w, recall_w, f1_w, _ = precision_recall_fscore_support(
		y_test, y_pred, average="weighted", zero_division=0
	)
	precision_m, recall_m, f1_m, _ = precision_recall_fscore_support(
		y_test, y_pred, average="macro", zero_division=0
	)

	cm = confusion_matrix(y_test, y_pred, labels=class_ids)

	roc_auc_ovr_macro = None
	roc_auc_ovr_weighted = None
	try:
		y_bin = label_binarize(y_test, classes=class_ids)
		roc_auc_ovr_macro = roc_auc_score(
			y_bin, y_proba, multi_class="ovr", average="macro"
		)
		roc_auc_ovr_weighted = roc_auc_score(
			y_bin, y_proba, multi_class="ovr", average="weighted"
		)
	except ValueError:
		print("Warning: ROC-AUC could not be computed for this split.")

	metrics = {
		"model_type": args.model_type,
		"n_samples": int(len(y_labels)),
		"n_features": n_features,
		"n_classes": int(len(np.unique(y_labels))),
		"accuracy": float(accuracy_score(y_test, y_pred)),
		"precision_weighted": float(precision_w),
		"recall_weighted": float(recall_w),
		"f1_weighted": float(f1_w),
		"precision_macro": float(precision_m),
		"recall_macro": float(recall_m),
		"f1_macro": float(f1_m),
		"mcc": float(matthews_corrcoef(y_test, y_pred)),
		"roc_auc_ovr_macro": None if roc_auc_ovr_macro is None else float(roc_auc_ovr_macro),
		"roc_auc_ovr_weighted": (
			None if roc_auc_ovr_weighted is None else float(roc_auc_ovr_weighted)
		),
		"confusion_matrix": cm.tolist(),
		"classification_report": classification_report(
			y_test, y_pred, output_dict=True, zero_division=0
		),
	}

	model_out = Path(args.model_out)
	metrics_out = Path(args.metrics_out)
	cm_plot = Path(args.cm_plot)
	roc_plot = Path(args.roc_plot)
	loss_plot = Path(args.loss_plot)

	if args.model_type == "mlp":
		joblib.dump(model_artifact, model_out)
	else:
		try:
			import torch
		except ImportError as exc:
			raise ImportError("PyTorch is required to save CNN model artifacts.") from exc
		torch.save(model_artifact, model_out)

	with open(metrics_out, "w", encoding="utf-8") as f:
		json.dump(metrics, f, indent=2)

	cm_labels = [id_to_name.get(int(i), str(i)) for i in class_ids]
	plot_confusion_matrix(cm, cm_labels, cm_plot)
	plot_multiclass_roc(y_test, y_proba, class_ids, id_to_name, roc_plot)
	if args.model_type == "cnn1d":
		plot_training_loss(epoch_losses, loss_plot)

	print("Training complete.")
	print(f"X path: {x_path}")
	print(f"y path: {y_path}")
	print(f"Model saved: {model_out.resolve()}")
	print(f"Metrics saved: {metrics_out.resolve()}")
	print(f"Confusion matrix plot: {cm_plot.resolve()}")
	print(f"ROC plot: {roc_plot.resolve()}")
	if args.model_type == "cnn1d":
		print(f"Training loss plot: {loss_plot.resolve()}")
	print("Key metrics:")
	print(f"  Accuracy: {metrics['accuracy']:.4f}")
	print(f"  Precision (weighted): {metrics['precision_weighted']:.4f}")
	print(f"  Recall (weighted): {metrics['recall_weighted']:.4f}")
	print(f"  MCC: {metrics['mcc']:.4f}")
	print(f"  AUC-ROC (OvR macro): {metrics['roc_auc_ovr_macro']}")


if __name__ == "__main__":
	main()