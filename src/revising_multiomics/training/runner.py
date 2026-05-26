import copy
import json
import random
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
)
from sklearn.model_selection import StratifiedKFold, StratifiedShuffleSplit
from sklearn.preprocessing import LabelEncoder, StandardScaler

from revising_multiomics.diablo import diablo_available, run_diablo_fold
from revising_multiomics.models import build_fusion_model


@dataclass
class FrameArtifacts:
    train_frames: dict[str, pd.DataFrame]
    val_frames: dict[str, pd.DataFrame]
    test_frames: dict[str, pd.DataFrame]


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _fit_modality_pipeline(train_df, train_labels, top_k, min_non_null_fraction):
    keep_mask = train_df.notna().sum(axis=0) >= max(1, int(len(train_df) * min_non_null_fraction))
    train_df = train_df.loc[:, keep_mask]

    imputer = SimpleImputer(strategy="median")
    train_array = imputer.fit_transform(train_df)

    variance_mask = train_array.var(axis=0) > 0
    train_array = train_array[:, variance_mask]

    scaler = StandardScaler()
    train_array = scaler.fit_transform(train_array)

    selector = SelectKBest(score_func=f_classif, k=min(top_k, train_array.shape[1]))
    train_array = selector.fit_transform(train_array, train_labels)
    selected_indices = selector.get_support(indices=True)
    selected_columns = train_df.columns[variance_mask][selected_indices].tolist()
    return {
        "keep_mask": keep_mask,
        "variance_mask": variance_mask,
        "imputer": imputer,
        "scaler": scaler,
        "selector": selector,
        "selected_columns": selected_columns,
        "train_array": train_array.astype(np.float32),
    }


def _transform_modality(eval_df, fitted):
    eval_df = eval_df.loc[:, fitted["keep_mask"]]
    eval_array = fitted["imputer"].transform(eval_df)
    eval_array = eval_array[:, fitted["variance_mask"]]
    eval_array = fitted["scaler"].transform(eval_array)
    eval_array = fitted["selector"].transform(eval_array)
    return eval_array.astype(np.float32)


def _prepare_frame_artifacts(
    modalities,
    labels,
    train_idx,
    val_idx,
    test_idx,
    feature_ks,
    min_non_null_fraction,
):
    train_frames = {}
    val_frames = {}
    test_frames = {}
    for modality_name, modality_df in modalities.items():
        fitted = _fit_modality_pipeline(
            modality_df.iloc[train_idx],
            labels[train_idx],
            feature_ks[modality_name],
            min_non_null_fraction,
        )
        columns = fitted["selected_columns"]
        train_frames[modality_name] = pd.DataFrame(
            fitted["train_array"],
            index=modality_df.iloc[train_idx].index,
            columns=columns,
        )
        val_frames[modality_name] = pd.DataFrame(
            _transform_modality(modality_df.iloc[val_idx], fitted),
            index=modality_df.iloc[val_idx].index,
            columns=columns,
        )
        test_frames[modality_name] = pd.DataFrame(
            _transform_modality(modality_df.iloc[test_idx], fitted),
            index=modality_df.iloc[test_idx].index,
            columns=columns,
        )
    return FrameArtifacts(train_frames=train_frames, val_frames=val_frames, test_frames=test_frames)


def _frames_to_arrays(frames: dict[str, pd.DataFrame]):
    arrays = {name: frame.to_numpy(dtype=np.float32, copy=True) for name, frame in frames.items()}
    input_dims = {name: array.shape[1] for name, array in arrays.items()}
    return arrays, input_dims


def _subset_frames(frames: dict[str, pd.DataFrame], selected_features: dict[str, list[str]]):
    filtered = {}
    for modality_name, frame in frames.items():
        requested = selected_features.get(modality_name, [])
        keep_columns = [column for column in frame.columns if column in requested]
        filtered[modality_name] = frame.loc[:, keep_columns] if keep_columns else frame
    return filtered


def _run_logistic_fold(modalities, labels, train_idx, test_idx, feature_ks, min_non_null_fraction):
    train_parts = []
    test_parts = []
    for modality_name, modality_df in modalities.items():
        fitted = _fit_modality_pipeline(
            modality_df.iloc[train_idx],
            labels[train_idx],
            feature_ks[modality_name],
            min_non_null_fraction,
        )
        train_parts.append(fitted["train_array"])
        test_parts.append(_transform_modality(modality_df.iloc[test_idx], fitted))

    x_train = np.hstack(train_parts)
    x_test = np.hstack(test_parts)
    model = LogisticRegression(
        max_iter=5000,
        multi_class="multinomial",
        class_weight="balanced",
        C=0.5,
    )
    model.fit(x_train, labels[train_idx])
    probabilities = model.predict_proba(x_test)
    predictions = probabilities.argmax(axis=1)
    return probabilities, predictions


def _run_diablo_model_fold(modalities, encoded_labels, raw_labels, train_idx, test_idx, config):
    frame_artifacts = _prepare_frame_artifacts(
        modalities=modalities,
        labels=encoded_labels,
        train_idx=train_idx,
        val_idx=test_idx,
        test_idx=test_idx,
        feature_ks=config["features"],
        min_non_null_fraction=config["data"]["min_non_null_fraction"],
    )
    predictions, selected = run_diablo_fold(
        train_blocks=frame_artifacts.train_frames,
        test_blocks=frame_artifacts.test_frames,
        train_labels=raw_labels[train_idx].tolist(),
        ncomp=config["diablo"]["ncomp"],
        keep_per_component=config["diablo"]["keep_per_component"],
        design_weight=config["diablo"]["design_weight"],
        distance=config["diablo"]["distance"],
    )
    return np.array(predictions, dtype=object), selected


def _run_diablo_feature_selection(train_frames, val_frames, raw_train_labels, config):
    _, selected = run_diablo_fold(
        train_blocks=train_frames,
        test_blocks=val_frames,
        train_labels=raw_train_labels,
        ncomp=config["diablo"]["ncomp"],
        keep_per_component=config["diablo"]["keep_per_component"],
        design_weight=config["diablo"]["design_weight"],
        distance=config["diablo"]["distance"],
    )
    return selected


def _batch_from_arrays(arrays, indices, device, modality_dropout=0.0, train_mode=False):
    batch = {}
    for name, array in arrays.items():
        tensor = torch.tensor(array[indices], dtype=torch.float32, device=device)
        if train_mode and modality_dropout > 0:
            drop_mask = torch.rand((tensor.shape[0], 1), device=device) < modality_dropout
            tensor = tensor.masked_fill(drop_mask, 0.0)
        batch[name] = tensor
    return batch


def _run_fusion_fold(modalities, labels, raw_labels, train_idx, test_idx, config, model_name):
    train_labels = labels[train_idx]
    inner = StratifiedShuffleSplit(
        n_splits=1,
        test_size=0.15,
        random_state=config["seed"],
    )
    inner_train, inner_val = next(inner.split(np.zeros(len(train_idx)), train_labels))
    actual_train_idx = train_idx[inner_train]
    actual_val_idx = train_idx[inner_val]

    frame_artifacts = _prepare_frame_artifacts(
        modalities=modalities,
        labels=labels,
        train_idx=actual_train_idx,
        val_idx=actual_val_idx,
        test_idx=test_idx,
        feature_ks=config["features"],
        min_non_null_fraction=config["data"]["min_non_null_fraction"],
    )

    diablo_selected_features = None
    if model_name == "diablo_guided_gated":
        diablo_selected_features = _run_diablo_feature_selection(
            train_frames=frame_artifacts.train_frames,
            val_frames=frame_artifacts.val_frames,
            raw_train_labels=raw_labels[actual_train_idx].tolist(),
            config=config,
        )
        train_frames = _subset_frames(frame_artifacts.train_frames, diablo_selected_features)
        val_frames = _subset_frames(frame_artifacts.val_frames, diablo_selected_features)
        test_frames = _subset_frames(frame_artifacts.test_frames, diablo_selected_features)
    else:
        train_frames = frame_artifacts.train_frames
        val_frames = frame_artifacts.val_frames
        test_frames = frame_artifacts.test_frames

    train_arrays, input_dims = _frames_to_arrays(train_frames)
    val_arrays, _ = _frames_to_arrays(val_frames)
    test_arrays, _ = _frames_to_arrays(test_frames)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = build_fusion_model(
        model_name=model_name,
        input_dims=input_dims,
        hidden_dim=config["training"]["hidden_dim"],
        latent_dim=config["training"]["latent_dim"],
        num_classes=len(np.unique(labels)),
        dropout=config["training"]["dropout"],
        attention_heads=config["model"].get("attention_heads", 4),
        attention_layers=config["model"].get("attention_layers", 1),
        enable_future_mri=config["model"].get("enable_future_mri", True),
    ).to(device)

    class_counts = np.bincount(labels[actual_train_idx])
    class_weights = class_counts.sum() / (len(class_counts) * class_counts)
    criterion = nn.CrossEntropyLoss(
        weight=torch.tensor(class_weights, dtype=torch.float32, device=device),
        label_smoothing=0.03,
    )
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config["training"]["learning_rate"],
        weight_decay=config["training"]["weight_decay"],
    )

    y_train = torch.tensor(labels[actual_train_idx], dtype=torch.long)
    y_val = labels[actual_val_idx]
    batch_size = config["training"]["batch_size"]
    best_state = None
    best_val = -1.0
    bad_epochs = 0

    for _ in range(config["training"]["epochs"]):
        model.train()
        permutation = torch.randperm(len(y_train))
        for start in range(0, len(permutation), batch_size):
            batch_indices = permutation[start : start + batch_size]
            batch = _batch_from_arrays(
                train_arrays,
                batch_indices.numpy(),
                device,
                modality_dropout=config["training"]["modality_dropout"],
                train_mode=True,
            )
            target = y_train[batch_indices].to(device)
            optimizer.zero_grad()
            logits, _ = model(batch)
            loss = criterion(logits, target)
            loss.backward()
            optimizer.step()

        model.eval()
        with torch.no_grad():
            val_batch = {
                name: torch.tensor(array, dtype=torch.float32, device=device)
                for name, array in val_arrays.items()
            }
            val_logits, _ = model(val_batch)
            val_predictions = val_logits.argmax(dim=1).cpu().numpy()
            val_macro_f1 = f1_score(y_val, val_predictions, average="macro")

        if val_macro_f1 > best_val:
            best_val = val_macro_f1
            best_state = copy.deepcopy(model.state_dict())
            bad_epochs = 0
        else:
            bad_epochs += 1
            if bad_epochs >= config["training"]["patience"]:
                break

    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        test_batch = {
            name: torch.tensor(array, dtype=torch.float32, device=device)
            for name, array in test_arrays.items()
        }
        test_logits, gate_weights = model(test_batch)
        probabilities = torch.softmax(test_logits, dim=1).cpu().numpy()
        predictions = probabilities.argmax(axis=1)
        gate_means = gate_weights.mean(dim=0).cpu().numpy().tolist()

    return probabilities, predictions, gate_means, diablo_selected_features


def _collect_metric_rows(true_labels, predicted_labels, encoder, repeat_index, fold_index, model_name):
    precision, recall, f1, support = precision_recall_fscore_support(
        true_labels,
        predicted_labels,
        labels=np.arange(len(encoder.classes_)),
        zero_division=0,
    )
    metrics_row = {
        "repeat": repeat_index,
        "fold": fold_index,
        "model": model_name,
        "accuracy": accuracy_score(true_labels, predicted_labels),
        "balanced_accuracy": balanced_accuracy_score(true_labels, predicted_labels),
        "macro_f1": f1_score(true_labels, predicted_labels, average="macro"),
        "weighted_f1": f1_score(true_labels, predicted_labels, average="weighted"),
        "macro_precision": float(precision.mean()),
        "macro_recall": float(recall.mean()),
    }

    class_rows = []
    for class_index, class_name in enumerate(encoder.classes_):
        class_rows.append(
            {
                "repeat": repeat_index,
                "fold": fold_index,
                "model": model_name,
                "class": class_name,
                "precision": float(precision[class_index]),
                "recall": float(recall[class_index]),
                "f1": float(f1[class_index]),
                "support": int(support[class_index]),
            }
        )
    return metrics_row, class_rows


def _summary_with_uncertainty(folds_df):
    metric_columns = [
        "accuracy",
        "balanced_accuracy",
        "macro_f1",
        "weighted_f1",
        "macro_precision",
        "macro_recall",
    ]
    summary = folds_df.groupby("model")[metric_columns].agg(["mean", "std", "count"]).reset_index()
    summary.columns = [
        "model" if column[0] == "model" else f"{column[0]}_{column[1]}"
        for column in summary.columns.to_flat_index()
    ]
    for metric in metric_columns:
        summary[f"{metric}_std"] = summary[f"{metric}_std"].fillna(0.0)
        summary[f"{metric}_ci95"] = (
            1.96
            * summary[f"{metric}_std"]
            / np.sqrt(summary[f"{metric}_count"].clip(lower=1))
        )
    return summary.sort_values(["macro_f1_mean", "balanced_accuracy_mean"], ascending=False)


def run_revision_experiment(modalities, labels, config):
    output_dir = Path(config["paths"]["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)

    encoder = LabelEncoder()
    raw_y = labels.astype(str).to_numpy()
    y = encoder.fit_transform(labels.to_numpy())

    rows = []
    gate_rows = []
    diablo_rows = []
    class_rows = []
    prediction_rows = []
    use_diablo = config.get("diablo", {}).get("enabled", False) and diablo_available()
    repeats = int(config["training"].get("repeats", 1))
    requested_variants = config["training"].get(
        "model_variants",
        ["gated_fusion", "cross_attention_fusion", "diablo_guided_gated"],
    )
    deep_variants = [
        model_name
        for model_name in requested_variants
        if model_name != "diablo_guided_gated" or use_diablo
    ]

    for repeat_index in range(1, repeats + 1):
        splitter = StratifiedKFold(
            n_splits=config["training"]["folds"],
            shuffle=True,
            random_state=config["seed"] + repeat_index - 1,
        )
        for fold_index, (train_idx, test_idx) in enumerate(
            splitter.split(np.zeros(len(y)), y), start=1
        ):
            fold_seed = config["seed"] + (repeat_index - 1) * 100 + fold_index
            set_seed(fold_seed)

            logistic_probs, logistic_pred = _run_logistic_fold(
                modalities=modalities,
                labels=y,
                train_idx=train_idx,
                test_idx=test_idx,
                feature_ks=config["features"],
                min_non_null_fraction=config["data"]["min_non_null_fraction"],
            )

            model_predictions = {"logistic": logistic_pred}
            probability_predictions = {"logistic": logistic_probs}
            gate_weights_by_model = {}

            for model_name in deep_variants:
                deep_probs, deep_pred, gate_means, diablo_selected_features = _run_fusion_fold(
                    modalities=modalities,
                    labels=y,
                    raw_labels=raw_y,
                    train_idx=train_idx,
                    test_idx=test_idx,
                    config=config,
                    model_name=model_name,
                )
                model_predictions[model_name] = deep_pred
                probability_predictions[model_name] = deep_probs
                gate_weights_by_model[model_name] = gate_means

                if diablo_selected_features:
                    for block_name, features in diablo_selected_features.items():
                        for feature in features:
                            diablo_rows.append(
                                {
                                    "repeat": repeat_index,
                                    "fold": fold_index,
                                    "model": model_name,
                                    "block": block_name,
                                    "feature": feature,
                                }
                            )

                if config.get("ensemble", {}).get("enabled", True):
                    ensemble_name = f"ensemble_{model_name}"
                    ensemble_probs = (
                        config["ensemble"]["logistic_weight"] * logistic_probs
                        + config["ensemble"]["deep_weight"] * deep_probs
                    )
                    model_predictions[ensemble_name] = ensemble_probs.argmax(axis=1)
                    probability_predictions[ensemble_name] = ensemble_probs

            if use_diablo:
                diablo_pred, selected = _run_diablo_model_fold(
                    modalities=modalities,
                    encoded_labels=y,
                    raw_labels=raw_y,
                    train_idx=train_idx,
                    test_idx=test_idx,
                    config=config,
                )
                model_predictions["diablo"] = encoder.transform(diablo_pred)
                for block_name, features in selected.items():
                    for feature in features:
                        diablo_rows.append(
                            {
                                "repeat": repeat_index,
                                "fold": fold_index,
                                "model": "diablo",
                                "block": block_name,
                                "feature": feature,
                            }
                        )

            true_fold_labels = y[test_idx]
            true_fold_names = encoder.inverse_transform(true_fold_labels)
            for model_name, predicted_labels in model_predictions.items():
                metric_row, model_class_rows = _collect_metric_rows(
                    true_fold_labels,
                    predicted_labels,
                    encoder,
                    repeat_index,
                    fold_index,
                    model_name,
                )
                rows.append(metric_row)
                class_rows.extend(model_class_rows)
                predicted_names = encoder.inverse_transform(predicted_labels)
                for patient_id, true_name, predicted_name in zip(
                    labels.index[test_idx], true_fold_names, predicted_names
                ):
                    prediction_rows.append(
                        {
                            "repeat": repeat_index,
                            "fold": fold_index,
                            "model": model_name,
                            "patient": patient_id,
                            "true_label": true_name,
                            "predicted_label": predicted_name,
                        }
                    )

            for model_name, gate_means in gate_weights_by_model.items():
                gate_rows.append(
                    {
                        "repeat": repeat_index,
                        "fold": fold_index,
                        "model": model_name,
                        **{
                            name: weight
                            for name, weight in zip(modalities.keys(), gate_means)
                        },
                    }
                )

    folds_df = pd.DataFrame(rows)
    gate_df = pd.DataFrame(gate_rows)
    diablo_df = pd.DataFrame(diablo_rows)
    class_df = pd.DataFrame(class_rows)
    predictions_df = pd.DataFrame(prediction_rows)
    summary_df = _summary_with_uncertainty(folds_df)
    class_summary_df = (
        class_df.groupby(["model", "class"], as_index=False)[["precision", "recall", "f1", "support"]]
        .mean()
        .sort_values(["model", "class"])
    )

    confusion_rows = []
    for model_name, model_predictions_df in predictions_df.groupby("model"):
        matrix = confusion_matrix(
            model_predictions_df["true_label"],
            model_predictions_df["predicted_label"],
            labels=encoder.classes_,
        )
        for true_index, true_label in enumerate(encoder.classes_):
            for pred_index, pred_label in enumerate(encoder.classes_):
                confusion_rows.append(
                    {
                        "model": model_name,
                        "true_label": true_label,
                        "predicted_label": pred_label,
                        "count": int(matrix[true_index, pred_index]),
                    }
                )
    confusion_df = pd.DataFrame(confusion_rows)

    folds_df.to_csv(output_dir / "fold_metrics.csv", index=False)
    summary_df.to_csv(output_dir / "summary_metrics.csv", index=False)
    gate_df.to_csv(output_dir / "gate_weights.csv", index=False)
    class_df.to_csv(output_dir / "class_metrics_by_fold.csv", index=False)
    class_summary_df.to_csv(output_dir / "class_metrics_summary.csv", index=False)
    predictions_df.to_csv(output_dir / "fold_predictions.csv", index=False)
    confusion_df.to_csv(output_dir / "confusion_matrix_counts.csv", index=False)
    if not diablo_df.empty:
        diablo_df.to_csv(output_dir / "diablo_selected_features.csv", index=False)

    mean_gate_weights = {}
    if not gate_df.empty:
        for model_name, model_gate_df in gate_df.groupby("model"):
            mean_gate_weights[model_name] = (
                model_gate_df.drop(columns=["repeat", "fold", "model"]).mean().to_dict()
            )

    payload = {
        "label_classes": encoder.classes_.tolist(),
        "patients": int(len(labels)),
        "label_counts": labels.value_counts().to_dict(),
        "summary": summary_df.to_dict(orient="records"),
        "mean_gate_weights": mean_gate_weights,
        "diablo_enabled": use_diablo,
        "repeats": repeats,
        "folds": int(config["training"]["folds"]),
        "class_metric_summary": class_summary_df.to_dict(orient="records"),
        "evaluated_variants": list(summary_df["model"]),
    }
    with (output_dir / "summary.json").open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)

    return summary_df, gate_df, payload
