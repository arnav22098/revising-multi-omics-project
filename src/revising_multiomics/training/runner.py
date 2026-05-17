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
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import StratifiedKFold, StratifiedShuffleSplit
from sklearn.preprocessing import LabelEncoder, StandardScaler

from revising_multiomics.models import RevisingMultiOmicsNet


@dataclass
class FoldArtifacts:
    train_modalities: dict[str, np.ndarray]
    val_modalities: dict[str, np.ndarray]
    test_modalities: dict[str, np.ndarray]
    input_dims: dict[str, int]


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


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
    return {
        "keep_mask": keep_mask,
        "variance_mask": variance_mask,
        "imputer": imputer,
        "scaler": scaler,
        "selector": selector,
        "train_array": train_array.astype(np.float32),
    }


def _transform_modality(eval_df, fitted):
    eval_df = eval_df.loc[:, fitted["keep_mask"]]
    eval_array = fitted["imputer"].transform(eval_df)
    eval_array = eval_array[:, fitted["variance_mask"]]
    eval_array = fitted["scaler"].transform(eval_array)
    eval_array = fitted["selector"].transform(eval_array)
    return eval_array.astype(np.float32)


def _make_fold_artifacts(modalities, labels, train_idx, val_idx, test_idx, feature_ks, min_non_null_fraction):
    train_modalities = {}
    val_modalities = {}
    test_modalities = {}
    input_dims = {}

    for modality_name, modality_df in modalities.items():
        fitted = _fit_modality_pipeline(
            modality_df.iloc[train_idx],
            labels[train_idx],
            feature_ks[modality_name],
            min_non_null_fraction,
        )
        train_modalities[modality_name] = fitted["train_array"]
        val_modalities[modality_name] = _transform_modality(modality_df.iloc[val_idx], fitted)
        test_modalities[modality_name] = _transform_modality(modality_df.iloc[test_idx], fitted)
        input_dims[modality_name] = fitted["train_array"].shape[1]

    return FoldArtifacts(train_modalities, val_modalities, test_modalities, input_dims)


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


def _batch_from_arrays(arrays, indices, device, modality_dropout=0.0, train_mode=False):
    batch = {}
    for name, array in arrays.items():
        tensor = torch.tensor(array[indices], dtype=torch.float32, device=device)
        if train_mode and modality_dropout > 0:
            drop_mask = torch.rand((tensor.shape[0], 1), device=device) < modality_dropout
            tensor = tensor.masked_fill(drop_mask, 0.0)
        batch[name] = tensor
    return batch


def _run_deep_fold(modalities, labels, train_idx, test_idx, config):
    train_labels = labels[train_idx]
    inner = StratifiedShuffleSplit(
        n_splits=1,
        test_size=0.15,
        random_state=config["seed"],
    )
    inner_train, inner_val = next(inner.split(np.zeros(len(train_idx)), train_labels))
    actual_train_idx = train_idx[inner_train]
    actual_val_idx = train_idx[inner_val]

    artifacts = _make_fold_artifacts(
        modalities=modalities,
        labels=labels,
        train_idx=actual_train_idx,
        val_idx=actual_val_idx,
        test_idx=test_idx,
        feature_ks=config["features"],
        min_non_null_fraction=config["data"]["min_non_null_fraction"],
    )

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = RevisingMultiOmicsNet(
        input_dims=artifacts.input_dims,
        hidden_dim=config["training"]["hidden_dim"],
        latent_dim=config["training"]["latent_dim"],
        num_classes=len(np.unique(labels)),
        dropout=config["training"]["dropout"],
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
                artifacts.train_modalities,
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
                for name, array in artifacts.val_modalities.items()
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
            for name, array in artifacts.test_modalities.items()
        }
        test_logits, gate_weights = model(test_batch)
        probabilities = torch.softmax(test_logits, dim=1).cpu().numpy()
        predictions = probabilities.argmax(axis=1)
        gate_means = gate_weights.mean(dim=0).cpu().numpy().tolist()

    return probabilities, predictions, gate_means


def run_revision_experiment(modalities, labels, config):
    set_seed(config["seed"])
    output_dir = Path(config["paths"]["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)

    encoder = LabelEncoder()
    y = encoder.fit_transform(labels.to_numpy())
    splitter = StratifiedKFold(
        n_splits=config["training"]["folds"],
        shuffle=True,
        random_state=config["seed"],
    )

    rows = []
    gate_rows = []

    for fold, (train_idx, test_idx) in enumerate(splitter.split(np.zeros(len(y)), y), start=1):
        logistic_probs, logistic_pred = _run_logistic_fold(
            modalities=modalities,
            labels=y,
            train_idx=train_idx,
            test_idx=test_idx,
            feature_ks=config["features"],
            min_non_null_fraction=config["data"]["min_non_null_fraction"],
        )
        deep_probs, deep_pred, gate_means = _run_deep_fold(
            modalities=modalities,
            labels=y,
            train_idx=train_idx,
            test_idx=test_idx,
            config=config,
        )

        ensemble_probs = (
            config["ensemble"]["logistic_weight"] * logistic_probs
            + config["ensemble"]["deep_weight"] * deep_probs
        )
        ensemble_pred = ensemble_probs.argmax(axis=1)

        fold_labels = y[test_idx]
        rows.extend(
            [
                {
                    "fold": fold,
                    "model": "logistic",
                    "accuracy": accuracy_score(fold_labels, logistic_pred),
                    "macro_f1": f1_score(fold_labels, logistic_pred, average="macro"),
                    "weighted_f1": f1_score(fold_labels, logistic_pred, average="weighted"),
                },
                {
                    "fold": fold,
                    "model": "deep_hybrid",
                    "accuracy": accuracy_score(fold_labels, deep_pred),
                    "macro_f1": f1_score(fold_labels, deep_pred, average="macro"),
                    "weighted_f1": f1_score(fold_labels, deep_pred, average="weighted"),
                },
                {
                    "fold": fold,
                    "model": "ensemble",
                    "accuracy": accuracy_score(fold_labels, ensemble_pred),
                    "macro_f1": f1_score(fold_labels, ensemble_pred, average="macro"),
                    "weighted_f1": f1_score(fold_labels, ensemble_pred, average="weighted"),
                },
            ]
        )
        gate_rows.append({"fold": fold, **{name: weight for name, weight in zip(modalities.keys(), gate_means)}})

    folds_df = pd.DataFrame(rows)
    gate_df = pd.DataFrame(gate_rows)
    summary_df = (
        folds_df.groupby("model", as_index=False)[["accuracy", "macro_f1", "weighted_f1"]]
        .mean()
        .sort_values(["macro_f1", "accuracy"], ascending=False)
    )

    folds_df.to_csv(output_dir / "fold_metrics.csv", index=False)
    summary_df.to_csv(output_dir / "summary_metrics.csv", index=False)
    gate_df.to_csv(output_dir / "gate_weights.csv", index=False)

    payload = {
        "label_classes": encoder.classes_.tolist(),
        "patients": int(len(labels)),
        "label_counts": labels.value_counts().to_dict(),
        "summary": summary_df.to_dict(orient="records"),
        "mean_gate_weights": gate_df.drop(columns=["fold"]).mean().to_dict(),
    }
    with (output_dir / "summary.json").open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)

    return summary_df, gate_df, payload
