#!/usr/bin/env python3
"""Generate Grad-CAM and PCA/t-SNE figures from original trained benchmark runs.

Author: Hemish Radadiya.
Research status: provisional original image-level split.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import shlex
import sys
from collections import Counter
from importlib.metadata import version
from pathlib import Path, PurePosixPath
from tempfile import TemporaryDirectory

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from torch import nn
from torchvision import datasets, models, transforms

DISPLAY_NAMES = {
    "resnet50": "ResNet50",
    "inceptionv3": "InceptionV3",
    "efficientnetb0": "EfficientNetB0",
    "densenet121": "DenseNet121",
    "vgg16": "VGG16",
    "vgg19": "VGG19",
    "convnext_tiny": "ConvNeXt-Tiny",
    "swin_tiny": "Swin-Tiny",
}
MODERN_MODELS = {"convnext_tiny", "swin_tiny"}
CLASSES = ("glioma", "meningioma", "notumor", "pituitary")
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)
MAX_PROB_TOL = 1e-3
DISCLAIMER = "PROVISIONAL ORIGINAL-SPLIT RESULTS"


def build(name, cfg):
    """Recreate the four-class heads without downloading ImageNet weights."""
    def head(inputs):
        hidden = cfg["classifier_hidden"]
        return nn.Sequential(
            nn.Dropout(cfg["dropout1"]),
            nn.Linear(inputs, hidden),
            nn.ReLU(inplace=True),
            nn.Dropout(cfg["dropout2"]),
            nn.Linear(hidden, len(CLASSES)),
        )

    if name == "densenet121":
        model = models.densenet121(weights=None)
        model.classifier = head(model.classifier.in_features)
        return model, model.features.norm5, model.classifier[-1]
    if name == "efficientnetb0":
        model = models.efficientnet_b0(weights=None)
        model.classifier = head(model.classifier[1].in_features)
        return model, model.features[-1], model.classifier[-1]
    if name == "inceptionv3":
        # The original pretrained constructor enabled this forward transform.
        model = models.inception_v3(
            weights=None, aux_logits=True, init_weights=False, transform_input=True
        )
        model.fc = head(model.fc.in_features)
        model.AuxLogits.fc = nn.Linear(model.AuxLogits.fc.in_features, len(CLASSES))
        return model, model.Mixed_7c, model.fc[-1]
    if name == "resnet50":
        model = models.resnet50(weights=None)
        model.fc = head(model.fc.in_features)
        return model, model.layer4, model.fc[-1]
    if name in ("vgg16", "vgg19"):
        model = getattr(models, name)(weights=None)
        model.classifier[6] = nn.Linear(model.classifier[6].in_features, len(CLASSES))
        return model, model.features[28 if name == "vgg16" else 34], model.classifier[6]
    if name == "convnext_tiny":
        model = models.convnext_tiny(weights=None)
        model.classifier[2] = nn.Linear(model.classifier[2].in_features, len(CLASSES))
        return model, model.features[-1], model.classifier[2]
    if name == "swin_tiny":
        model = models.swin_t(weights=None)
        model.head = nn.Linear(model.head.in_features, len(CLASSES))
        return model, model.features[-1], model.head
    raise ValueError(f"Unsupported architecture: {name}")


def load_config(path, name, seed):
    cfg = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(cfg, dict):
        raise ValueError(f"{path}: expected a JSON run configuration object")
    required = {
        "name": f"benchmark_{name}",
        "model_name": name,
        "seed": seed,
        "class_names": list(CLASSES),
        "input_size": 299 if name == "inceptionv3" else 224,
        "use_clahe_median": False,
        "use_tta": False,
    }
    for key, value in required.items():
        actual = cfg.get(key)
        if type(actual) is not type(value) or actual != value:
            raise ValueError(f"{path}: expected {key}={value!r}, found {actual!r}")
    test_dir = cfg.get("test_dir")
    if not isinstance(test_dir, str) or not test_dir.strip():
        raise ValueError(f"{path}: missing original test directory")
    if name in {"densenet121", "efficientnetb0", "inceptionv3", "resnet50"}:
        hidden = cfg.get("classifier_hidden")
        if type(hidden) is not int or hidden <= 0:
            raise ValueError(f"{path}: expected a positive classifier_hidden")
        for key in ("dropout1", "dropout2"):
            value = cfg.get(key)
            if type(value) not in (int, float) or not 0 <= value <= 1:
                raise ValueError(f"{path}: invalid or missing {key}")
    return cfg


def load_checkpoint(path):
    with path.open("rb") as f:
        if f.read(80).startswith(b"version https://git-lfs.github.com/spec/v1"):
            raise ValueError(f"{path}: Git LFS pointer requires its original weight payload")
    state = torch.load(path, map_location="cpu", weights_only=True)
    if isinstance(state, dict):
        for key in ("model_state_dict", "state_dict", "model"):
            if isinstance(state.get(key), dict):
                state = state[key]
                break
    if not isinstance(state, dict) or not state or not all(
        isinstance(key, str) and isinstance(value, torch.Tensor) for key, value in state.items()
    ):
        raise ValueError(f"{path}: expected a nonempty state dictionary of named tensors")
    # Leave regular state dictionaries intact, including PyTorch module metadata.
    if all(key.startswith("module.") for key in state):
        torch.nn.modules.utils.consume_prefix_in_state_dict_if_present(state, "module.")
    return state


def csv_rows(path, columns):
    with path.open(newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        missing = set(columns).difference(reader.fieldnames or ())
        if missing:
            raise ValueError(f"{path}: missing CSV columns {', '.join(sorted(missing))}")
        return list(reader)


def verify_manifest(path, declared_test_dir, relative_paths, labels):
    rows = [
        row for row in csv_rows(path, ("split", "path", "class_index", "class_name"))
        if row["split"] == "test"
    ]
    if len(rows) != len(relative_paths):
        raise ValueError(f"{path}: expected {len(relative_paths)} ordered test rows, found {len(rows)}")

    declared = PurePosixPath(declared_test_dir.replace("\\", "/"))
    if not declared.parts or ".." in declared.parts:
        raise ValueError(f"{path}: ambiguous original test directory {declared_test_dir!r}")
    absolute = declared.is_absolute() or declared.parts[0].endswith(":")
    original_root = None
    for i, (row, relative, label) in enumerate(zip(rows, relative_paths, labels), 1):
        saved_path = PurePosixPath(row["path"].replace("\\", "/"))
        suffix = PurePosixPath(relative)
        if len(saved_path.parts) <= len(suffix.parts) or ".." in saved_path.parts:
            raise ValueError(f"{path}: invalid source path in test row {i}")
        root = saved_path.parents[len(suffix.parts) - 1]
        if original_root is None:
            original_root = root
            if (absolute and root != declared) or (
                not absolute and root.parts[-len(declared.parts):] != declared.parts
            ):
                raise ValueError(f"{path}: manifest test root {root} disagrees with config {declared}")
        if root != original_root or saved_path != root / suffix:
            raise ValueError(f"{path}: test row {i} must identify {relative}, found {saved_path}")
        if row["class_index"] != str(label) or row["class_name"] != CLASSES[label]:
            raise ValueError(f"{path}: label mismatch in test row {i} for {relative}")


def reference_predictions(path, labels):
    probability_columns = tuple(f"prob_{label}" for label in CLASSES)
    rows = csv_rows(path, ("true_index", "true_class", "pred_index", "pred_class", *probability_columns))
    if len(rows) != len(labels):
        raise ValueError(f"{path}: expected {len(labels)} prediction rows, found {len(rows)}")

    predicted = np.asarray([int(r["pred_index"]) for r in rows])
    probabilities = np.asarray([[float(r[k]) for k in probability_columns] for r in rows])
    if not np.isfinite(probabilities).all() or np.any((probabilities < 0) | (probabilities > 1)):
        raise ValueError(f"{path}: reference probabilities must be finite and within [0, 1]")
    if not np.allclose(probabilities.sum(axis=1), 1, rtol=0, atol=2e-6):
        raise ValueError(f"{path}: reference probabilities do not sum to one")
    if not np.array_equal(predicted, probabilities.argmax(axis=1)):
        raise ValueError(f"{path}: saved predicted indices disagree with probability argmax")
    for i, (row, label, pred) in enumerate(zip(rows, labels, predicted), 1):
        if (row["true_index"], row["true_class"], row["pred_class"]) != (
            str(label), CLASSES[label], CLASSES[pred]
        ):
            raise ValueError(f"{path}: label or class mapping mismatch in prediction row {i}")
    return predicted, probabilities


def primary_logits(model, inputs):
    logits = model(inputs)
    if hasattr(logits, "logits"):
        logits = logits.logits
    elif isinstance(logits, (tuple, list)) and logits:
        logits = logits[0]
    expected = (inputs.shape[0], len(CLASSES))
    if not isinstance(logits, torch.Tensor) or logits.shape != expected:
        raise ValueError(f"Expected primary logits with shape {expected}")
    if not torch.isfinite(logits).all():
        raise ValueError("Model produced nonfinite logits")
    return logits


def predict_and_extract(model, terminal, ds, batch_size):
    cache = {}

    def capture(_module, inputs):
        cache["features"] = inputs[0].detach()

    hook = terminal.register_forward_pre_hook(capture)
    probabilities, features = [], []
    loader = torch.utils.data.DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=0)
    try:
        with torch.inference_mode():
            for x, _ in loader:
                probabilities.append(torch.softmax(primary_logits(model, x), dim=1).numpy())
                batch = cache.pop("features", None)
                if batch is None or batch.shape != (len(x), terminal.in_features):
                    raise ValueError("Unexpected penultimate activation shape at the final classifier")
                if not torch.isfinite(batch).all():
                    raise ValueError("Nonfinite penultimate features")
                features.append(batch.numpy())
    finally:
        hook.remove()
    return np.vstack(probabilities), np.vstack(features)


def select_cases(relative_paths, labels, predictions, probabilities, shared_paths):
    indices = {path: i for i, path in enumerate(relative_paths)}
    missing = [path for path in shared_paths if path not in indices]
    if missing:
        raise ValueError(f"Shared MRI path is absent from the verified test manifest: {missing[0]}")
    selected = {indices[path]: "shared" for path in shared_paths}

    def add_representative(candidates):
        scores = probabilities[candidates, predictions[candidates]]
        index = candidates[np.argmin(np.abs(scores - np.median(scores)))]
        selected[int(index)] = "model-specific"

    correct = labels == predictions
    for c in range(len(CLASSES)):
        candidates = np.flatnonzero((labels == c) & correct)
        if candidates.size and not any(i in selected for i in candidates):
            add_representative(candidates)
    glioma_errors = np.flatnonzero((labels == CLASSES.index("glioma")) & ~correct)
    errors = glioma_errors if glioma_errors.size else np.flatnonzero(~correct)
    if errors.size and not any(i in selected for i in errors):
        add_representative(errors)
    return selected


def gradcam(model, target, target_layer, x, index, name, reference, tolerance, relative):
    activation, gradient = [], []

    def capture(_module, _inputs, output):
        if output.ndim != 4 or not output.requires_grad:
            raise ValueError(f"{name} {target_layer}: expected a 4D differentiable activation")
        # Tensor hooks registered here receive the pre-mutation gradient. Snapshot
        # the corresponding activation before VGG or DenseNet can overwrite it.
        activation.append(output.detach().clone())
        output.register_hook(lambda grad: gradient.append(grad.detach()))

    hook = target.register_forward_hook(capture)
    try:
        with torch.enable_grad():
            logits = primary_logits(model, x)
            case_probs = torch.softmax(logits.detach(), dim=1)[0].numpy()
            if case_probs.argmax() != reference.argmax() or np.max(np.abs(case_probs - reference)) > tolerance:
                raise ValueError(f"{name} {relative}: Grad-CAM forward disagrees with saved predictions")
            torch.autograd.grad(logits[0, index], x)
    finally:
        hook.remove()
    if len(activation) != 1 or len(gradient) != 1 or activation[0].shape != gradient[0].shape:
        raise ValueError(f"{name} {target_layer}: Grad-CAM activation and gradient shapes disagree")

    a, g = activation[0], gradient[0]
    if name == "swin_tiny":
        a, g = a.permute(0, 3, 1, 2), g.permute(0, 3, 1, 2)
    if a.shape[0] != 1 or min(a.shape[1:]) < 2:
        raise ValueError(f"{name} {target_layer}: unexpected spatial activation shape {tuple(a.shape)}")
    if not torch.isfinite(a).all() or not torch.isfinite(g).all():
        raise ValueError(f"{name} {relative}: nonfinite Grad-CAM activation or gradient")
    heat = torch.relu((g.mean(dim=(2, 3), keepdim=True) * a).sum(dim=1, keepdim=True))
    heat = nn.functional.interpolate(heat, size=x.shape[-2:], mode="bilinear", align_corners=False)[0, 0]
    if not torch.isfinite(heat).all():
        raise ValueError(f"{name} {relative}: nonfinite Grad-CAM map")
    lo, hi = float(heat.min()), float(heat.max())
    flat = hi - lo <= torch.finfo(heat.dtype).eps * hi
    metadata = {
        "target_class": CLASSES[index],
        "activation_shape_nchw": list(a.shape),
        "heatmap_range_before_normalization": [lo, hi],
        "status": "degenerate_no_overlay" if flat else "rendered",
    }
    return (None if flat else ((heat - lo) / (hi - lo)).numpy()), metadata


def save_fig4(model, target, target_layer, ds, relative_paths, reference, selected, out, name, seed, tolerance):
    fig, axes = plt.subplots(len(selected), 3, figsize=(10, 3.1 * len(selected)), squeeze=False)
    cases = []
    try:
        for row, (i, selection) in enumerate(selected.items()):
            x, true = ds[i]
            pred = int(reference[i].argmax())
            picture = (x * x.new_tensor(STD)[:, None, None] + x.new_tensor(MEAN)[:, None, None])
            picture = picture.clamp(0, 1).permute(1, 2, 0).numpy()
            x = x.unsqueeze(0).requires_grad_(True)
            maps = {
                c: gradcam(model, target, target_layer, x, c, name, reference[i], tolerance, relative_paths[i])
                for c in dict.fromkeys((pred, true))
            }
            axes[row, 0].imshow(picture)
            axes[row, 0].set_title(
                f"{selection.capitalize()} MRI\nTrue {CLASSES[true]} · predicted {CLASSES[pred]}\n"
                f"Confidence {reference[i, pred]:.3f}", fontsize=8,
            )
            for col, (role, c) in enumerate((("Predicted", pred), ("True", true)), 1):
                heat, _ = maps[c]
                ax = axes[row, col]
                ax.imshow(picture)
                if heat is not None:
                    ax.imshow(heat, cmap="turbo", alpha=0.45, vmin=0, vmax=1)
                title = f"{role} class attribution · {CLASSES[c]}"
                if heat is None:
                    title += "\nNo spatial variation in Grad-CAM"
                ax.set_title(title, fontsize=8)
            for ax in axes[row]:
                ax.axis("off")
            cases.append({
                "row": row, "file": Path(relative_paths[i]).name, "relative_path": relative_paths[i],
                "selection": selection, "kind": "correct" if pred == true else "error",
                "true_class": CLASSES[true], "predicted_class": CLASSES[pred],
                "confidence": float(reference[i, pred]), "target_layer": target_layer,
                "predicted_class_cam": maps[pred][1], "true_class_cam": maps[true][1],
            })
        fig.suptitle(
            f"{DISPLAY_NAMES[name]} Grad-CAM (seed {seed}) · qualitative attribution\n{DISCLAIMER}",
            fontsize=11,
        )
        fig.tight_layout(rect=[0, 0, 1, 0.95])
        fig.savefig(out, dpi=300, bbox_inches="tight")
    finally:
        plt.close(fig)
    return cases


def save_fig5(features, labels, predictions, out, name, seed):
    pca = PCA(n_components=min(50, len(features) - 1, features.shape[1]), random_state=seed)
    reduced = pca.fit_transform(features)
    if not np.isfinite(reduced).all() or not np.any(np.var(reduced, axis=0) > 0):
        raise ValueError(f"{name}: PCA produced nonfinite or constant features")
    tsne = TSNE(
        n_components=2, init="pca", learning_rate="auto", perplexity=30,
        random_state=seed, max_iter=1500, method="barnes_hut",
    )
    coords = tsne.fit_transform(reduced)
    if coords.shape != (len(labels), 2) or not np.isfinite(coords).all() or not np.any(np.ptp(coords, axis=0)):
        raise ValueError(f"{name}: t-SNE produced invalid or constant coordinates")

    fig, ax = plt.subplots(figsize=(7.2, 6.1))
    try:
        for i, (label, marker) in enumerate(zip(CLASSES, ("o", "s", "^", "D"))):
            mask = labels == i
            ax.scatter(coords[mask, 0], coords[mask, 1], label=label, marker=marker, s=14, alpha=0.65)
        mistakes = labels != predictions
        if mistakes.any():
            ax.scatter(
                coords[mistakes, 0], coords[mistakes, 1], s=42, facecolors="none",
                edgecolors="black", linewidths=0.75, label="misclassified",
            )
        ax.set(
            xlabel="t-SNE dimension 1", ylabel="t-SNE dimension 2",
            title=f"{DISPLAY_NAMES[name]} penultimate features (seed {seed})",
        )
        ax.legend(fontsize=8)
        fig.text(0.5, 0.012, DISCLAIMER, ha="center", fontsize=8)
        fig.tight_layout(rect=[0, 0.028, 1, 1])
        fig.savefig(out, dpi=300, bbox_inches="tight")
    finally:
        plt.close(fig)
    return coords, {"pca": pca.get_params(), "tsne": tsne.get_params()}


def sha256(path):
    with Path(path).open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def execute(name, root, test_dir, output, args, shared_paths):
    container = "publication_outputs_modern" if name in MODERN_MODELS else "publication_outputs"
    run = root / container / f"benchmark_{name}" / f"seed_{args.seed}"
    dest = output / name
    if dest.exists() or dest.is_symlink():
        raise FileExistsError(f"{dest}: select a fresh output directory for this model")
    sources = {
        "configuration": run / "config.json",
        "checkpoint": run / args.checkpoint_file,
        "reference_predictions": run / "test_predictions.csv",
        "split_manifest": run / "split_manifest.csv",
    }
    missing = [str(path) for path in sources.values() if not path.is_file()]
    if missing:
        raise FileNotFoundError("Missing original run artifacts: " + ", ".join(missing))

    cfg = load_config(sources["configuration"], name, args.seed)
    size = cfg["input_size"]
    transform = transforms.Compose([
        transforms.Resize((size, size)), transforms.ToTensor(), transforms.Normalize(MEAN, STD)
    ])
    ds = datasets.ImageFolder(str(test_dir), transform=transform)
    if tuple(ds.classes) != CLASSES or Counter(ds.targets) != dict.fromkeys(range(len(CLASSES)), 400):
        raise ValueError("Expected the original four ImageFolder classes with 400 test images each")
    labels = np.asarray(ds.targets)
    relative_paths = [Path(path).relative_to(test_dir).as_posix() for path, _ in ds.samples]
    verify_manifest(sources["split_manifest"], cfg["test_dir"], relative_paths, labels)
    ref_pred, ref_prob = reference_predictions(sources["reference_predictions"], labels)
    selected = select_cases(relative_paths, labels, ref_pred, ref_prob, shared_paths)

    artifact_hashes = {key: sha256(path) for key, path in sources.items()}
    image_set = hashlib.sha256()
    for relative, (path, _) in zip(relative_paths, ds.samples):
        image_set.update(json.dumps([relative, sha256(path)]).encode("utf-8") + b"\n")

    model, target, terminal = build(name, cfg)
    model.load_state_dict(load_checkpoint(sources["checkpoint"]), strict=True)
    # Grad-CAM differentiates the logits through the input without storing weight gradients.
    model.cpu().eval().requires_grad_(False)
    layer = next(key for key, module in model.named_modules() if module is target)
    terminal_name = next(key for key, module in model.named_modules() if module is terminal)
    prob, features = predict_and_extract(model, terminal, ds, args.batch_size)
    predicted = prob.argmax(axis=1)
    agreement = float(np.mean(predicted == ref_pred))
    max_diff = float(np.max(np.abs(prob - ref_prob)))
    if not np.isfinite(prob).all() or agreement != 1.0 or max_diff > args.prob_tolerance:
        raise ValueError(f"Prediction parity failed for {name}: agreement={agreement:.6f}, max |Δp|={max_diff:.6g}")

    missing_case_warnings = [
        f"No correctly classified {c} test image" for i, c in enumerate(CLASSES)
        if not np.any((labels == i) & (predicted == i))
    ]
    report = {
        "model": name, "seed": args.seed, "test_images": len(ds), "class_order": list(CLASSES),
        "input_size": size, "normalization": {"mean": MEAN, "std": STD},
        "inception_transform_input": name == "inceptionv3",
        "device": "cpu", "command": shlex.join([sys.executable, *sys.argv]),
        "python_version": sys.version.split()[0],
        "library_versions": {package: version(package) for package in
                             ("torch", "torchvision", "numpy", "Pillow", "matplotlib", "scikit-learn")},
        "test_dataset_ordered_sha256": image_set.hexdigest(),
        "artifacts": {key: {"path": str(path), "sha256": artifact_hashes[key]} for key, path in sources.items()},
        "generator_sha256": sha256(__file__),
        "prediction_agreement": agreement, "max_probability_difference": max_diff,
        "mean_probability_difference": float(np.mean(np.abs(prob - ref_prob))),
        "probability_tolerance": args.prob_tolerance,
        "feature_dimension": terminal.in_features, "feature_extraction": f"input to {terminal_name}",
        "gradcam_target_layer": layer, "status": "PROVISIONAL_ORIGINAL_SPLIT",
    }

    fig4, fig5 = f"fig4_gradcam_{name}.png", f"fig5_tsne_{name}.png"
    verification = "figure_verification.json"
    output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=f".{name}-", dir=output) as temporary:
        stage = Path(temporary)
        cases = save_fig4(
            model, target, layer, ds, relative_paths, ref_prob, selected, stage / fig4,
            name, args.seed, args.prob_tolerance,
        )
        coords, settings = save_fig5(features, labels, predicted, stage / fig5, name, args.seed)
        points = stage / f"fig5_tsne_points_{name}.csv"
        with points.open("x", newline="", encoding="utf-8") as file:
            writer = csv.writer(file)
            writer.writerow(["filename", "relative_path", "true_class", "pred_class", "tsne_1", "tsne_2"])
            for relative, label, pred, (x, y) in zip(relative_paths, labels, predicted, coords):
                writer.writerow([Path(relative).name, relative, CLASSES[label], CLASSES[pred], x, y])
        warnings = missing_case_warnings + [
            f"{case['relative_path']}: {cam['target_class']} attribution had no spatial variation"
            for case in cases
            for cam in (case["predicted_class_cam"], case["true_class_cam"])
            if cam["status"] != "rendered"
        ]
        report.update(selected_cases=cases, embedding=settings, warnings=list(dict.fromkeys(warnings)))
        with (stage / verification).open("x", encoding="utf-8") as file:
            json.dump(report, file, indent=2, allow_nan=False)
            file.write("\n")

        # Claim a new destination only after rendering. The verifier is published last.
        dest.mkdir(exist_ok=False)
        for filename in (fig4, fig5, points.name, verification):
            (stage / filename).rename(dest / filename)
    for warning in report["warnings"]:
        print(f"[WARNING] {name}: {warning}", file=sys.stderr)
    print(f"[GENERATED] {dest / fig4} and {dest / fig5}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=Path.cwd())
    parser.add_argument("--test-dir", type=Path)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--prob-tolerance", type=float, default=MAX_PROB_TOL)
    parser.add_argument("--model", choices=(*DISPLAY_NAMES, "all"), default="all")
    parser.add_argument("--checkpoint-file", choices=("final_model.pth", "best_phase2.pth"), default="final_model.pth")
    parser.add_argument("--shared-cases-file", type=Path, help="One agreed test-relative MRI path per line")
    args = parser.parse_args()
    if args.batch_size < 1 or args.seed < 0 or args.seed >= 2**32:
        parser.error("Use a positive batch size and a seed between 0 and 2**32-1")
    if not 0 <= args.prob_tolerance <= MAX_PROB_TOL:
        parser.error(f"Use a finite probability tolerance within [0, {MAX_PROB_TOL}]")
    if args.checkpoint_file != "final_model.pth" and args.model == "all":
        parser.error("Choose one model when explicitly using a recovered phase-two checkpoint")
    root = args.repo.resolve()
    test = (args.test_dir or root / "DatasetNew" / "Testing").resolve()
    output = (args.output or root / "figure_review_verified_PROVISIONAL").resolve()
    if not test.is_dir():
        parser.error(f"Missing test directory: {test}")
    artifact_dirs = (
        "DatasetNew", "DatasetNew_Clean_v2", "publication_outputs", "publication_outputs_modern",
        "publication_outputs_ipas", "figure_review_all_models_PROVISIONAL", "figures",
    )
    protected = (test, *(base / name for base in (root, Path(__file__).resolve().parent) for name in artifact_dirs))
    if any(output.is_relative_to(path.resolve()) for path in protected):
        parser.error("Choose an output directory outside datasets and existing experimental artifacts")
    shared_paths = ()
    if args.shared_cases_file is not None:
        try:
            shared_paths = tuple(
                line.strip() for line in args.shared_cases_file.read_text(encoding="utf-8").splitlines()
                if line.strip()
            )
        except OSError as exc:
            parser.error(f"Cannot read shared MRI paths: {exc}")
        if not shared_paths or len(shared_paths) != len(set(shared_paths)):
            parser.error("The shared-case file must contain unique test-relative MRI paths")

    names = tuple(DISPLAY_NAMES) if args.model == "all" else (args.model,)
    failed = False
    for name in names:
        try:
            execute(name, root, test, output, args, shared_paths)
        except Exception as exc:
            print(f"[FAILED] {name}: {type(exc).__name__}: {exc}", file=sys.stderr, flush=True)
            failed = True
    return int(failed)


if __name__ == "__main__":
    sys.exit(main())
