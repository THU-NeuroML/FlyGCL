from __future__ import annotations

import argparse
import hashlib
import json
import random
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from .anticipation_protocol import load_procedure_map, parse_anticipation_csv
from .data import AnticipationDataset, AnticipationRecord, ExoPools, SkillDataset, collate_records, read_pairs
from .datasets import SkillManifestDataset, action_dataset
from .manifest import verify_manifest
from .metrics import summarize_accuracy_matrix
from .models import FlyGCLActionModel, FlyGCLSkillModel
from .protocol import load_config


def build_model(benchmark, setting, input_dim, output_dim, sessions, config, seed, target=None):
    if benchmark == "skill":
        return FlyGCLSkillModel(input_dim, sessions, config, seed, setting)
    if benchmark == "anticipation" and target in {"verb", "noun"}:
        return FlyGCLActionModel(input_dim, output_dim, sessions, config, seed, setting, target)
    raise ValueError(f"invalid model request: {benchmark}/{target}")


def _seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _move(batch, device):
    return {key: value.to(device) if torch.is_tensor(value) else value for key, value in batch.items()}


def _loader(dataset, config, collate=None):
    return DataLoader(dataset, batch_size=int(config["training"]["batch_size"]), shuffle=False,
                      num_workers=int(config["runtime"].get("num_workers", 0)),
                      pin_memory=torch.cuda.is_available(), collate_fn=collate)


def _train(model, loader, optimizer, device, session, grad_clip):
    model.begin_task(session)
    model.train()
    losses, samples, sample_ids, duplicates = [], 0, set(), 0
    for raw in loader:
        for sample_id in raw.get("sample_id", []):
            duplicates += sample_id in sample_ids
            sample_ids.add(sample_id)
        batch = _move(raw, device)
        optimizer.zero_grad(set_to_none=True)
        loss = model.task_loss(batch, session)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        optimizer.step()
        model.update_ema()
        model.update_statistics(batch, session)
        losses.append(float(loss.detach()))
        samples += int(next(value for value in batch.values() if torch.is_tensor(value)).shape[0])
    model.finish_session(session)
    return {"steps": len(losses), "samples": samples,
            "mean_loss": float(np.mean(losses)) if losses else 0.0,
            "duplicate_samples": int(duplicates)}


def _manifest_rows(root):
    if not verify_manifest(root)["passed"]:
        raise ValueError(f"manifest verification failed: {root}")
    return [json.loads(line) for line in (root / "train_stream.jsonl").read_text().splitlines() if line]


def _manifest_hash(root):
    return hashlib.sha256((root / "checksums.sha256").read_bytes()).hexdigest()


@torch.no_grad()
def _skill_eval(model, dataset, config, device, session):
    model.eval()
    correct = total = 0
    for raw in _loader(dataset, config, collate_records):
        margin = model.forward_batch(_move(raw, device), session, False)
        correct += int((margin > 0).sum())
        total += int(margin.numel())
    return 100.0 * correct / max(total, 1), total


def _run_skill(config, setting, seed, manifest_root):
    rows = _manifest_rows(manifest_root)
    data = config["data"]
    pools = ExoPools(data["skill_exo_features"], seed=42, val_ratio=0.2)
    model = build_model("skill", setting, 1024, 1, 4, config["model"], seed)
    device = torch.device(config["runtime"]["device"] if torch.cuda.is_available() else "cpu")
    model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=float(config["training"]["lr"]),
                                  weight_decay=float(config["training"]["weight_decay"]))
    validation = read_pairs(data["skill_val_pairs"])
    matrix, counts, history = [], [], []
    for session in range(4):
        current = [row for row in rows if row["assigned_session"] == session]
        training = SkillManifestDataset(current, Path(data["skill_ego_features"]), pools, setting)
        history.append(_train(model, _loader(training, config, collate_records), optimizer, device,
                              session, float(config["training"]["grad_clip"])))
        values, current_counts = [], []
        view = "ego" if setting == "ego_only" else "ego_exo"
        for evaluation_session in range(session + 1):
            dataset = SkillDataset(validation, data["skill_ego_features"], pools, "val", evaluation_session, view)
            value, count = _skill_eval(model, dataset, config, device, session)
            values.append(value)
            current_counts.append(count)
        matrix.append(values)
        counts = current_counts if not counts else counts + current_counts[len(counts):]
        print(f"[FlyGCL/{setting}] skill session {session + 1}/4", flush=True)
    metrics = summarize_accuracy_matrix(matrix, counts)
    return {"accuracy_matrix": matrix, "evaluation_counts": counts, "training_history": history,
            "metrics": {"A_last": metrics["final_macro_accuracy"],
                        "F_T": metrics["average_forgetting"], "A_auc": metrics["cl_auc"]},
            "state_audit": model.state_audit()}


def _ids(path):
    return [int(line) for line in Path(path).read_text().splitlines() if line.strip()]


def _action_eval_records(config, target):
    root = Path(config["data"]["anticipation_annotations"])
    procedures = load_procedure_map(Path(config["data"]["anticipation_procedures"]))
    verbs, nouns = _ids(root / "valid_verbs.txt"), _ids(root / "valid_nouns.txt")
    records = []
    for view in ("ego", "exo"):
        events = parse_anticipation_csv(root / f"{view}_val_valid.csv", view, "val", procedures, verbs, nouns)
        for event in events:
            labels = event.verb_labels if target == "verb" else event.noun_labels
            if labels:
                records.append(AnticipationRecord(event.video_id, event.start_sec, event.end_sec, labels,
                                                  view, "val", event.home_session, min(labels)))
    return records, len(verbs if target == "verb" else nouns)


def _feature_dim(root):
    path = next(Path(root).glob("*.pt"))
    try:
        value = torch.load(path, map_location="cpu", weights_only=True)
    except TypeError:
        value = torch.load(path, map_location="cpu")
    if isinstance(value, dict):
        value = value.get("features", value.get("feature"))
    return int(torch.as_tensor(value).shape[-1])


def _top5(logits, labels):
    predicted = torch.zeros_like(labels)
    predicted.scatter_(1, logits.topk(min(5, logits.shape[1]), dim=1).indices, 1.0)
    positives = labels.sum(0)
    valid = positives > 0
    return 100.0 * float(((predicted * labels).sum(0)[valid] / positives[valid]).mean()) if valid.any() else 0.0


@torch.no_grad()
def _action_eval(model, records, root, classes, config, device, session):
    model.eval()
    logits, labels = [], []
    for raw in _loader(AnticipationDataset(records, root, classes, 10), config):
        batch = _move(raw, device)
        logits.append(model.forward_batch(batch, session, False).cpu())
        labels.append(batch["label"].cpu())
    return _top5(torch.cat(logits), torch.cat(labels)) if logits else 0.0


def _run_action_target(config, setting, seed, manifest_root, target):
    rows = _manifest_rows(manifest_root)
    records, classes = _action_eval_records(config, target)
    feature_root = Path(config["data"]["anticipation_features"])
    model = build_model("anticipation", setting, _feature_dim(feature_root), classes, 8,
                        config["model"], seed, target)
    device = torch.device(config["runtime"]["device"] if torch.cuda.is_available() else "cpu")
    model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=float(config["training"]["lr"]),
                                  weight_decay=float(config["training"]["weight_decay"]))
    curves, history = {"ego": [], "exo": []}, []
    for session in range(8):
        current = [row for row in rows if row["assigned_session"] == session and
                   (setting == "ego_exo" or row["payload"]["view"] == "ego")]
        history.append(_train(model, _loader(action_dataset(current, target, feature_root, classes), config),
                              optimizer, device, session, float(config["training"]["grad_clip"])))
        for view in ("ego", "exo"):
            seen = [record for record in records if record.view == view and record.home_session <= session]
            curves[view].append(_action_eval(model, seen, feature_root, classes, config, device, session))
        print(f"[FlyGCL/{setting}/{target}] action session {session + 1}/8", flush=True)
    return {"curves": curves, "training_history": history,
            "ego": {"A_last": curves["ego"][-1], "A_auc": float(np.mean(curves["ego"]))},
            "exo": {"A_last": curves["exo"][-1], "A_auc": float(np.mean(curves["exo"]))},
            "state_audit": model.state_audit()}


def run_job(args):
    config = load_config(
        args.config,
        device=args.device,
        num_workers=args.num_workers,
        annotation_root=args.annotation_root,
        feature_root=args.feature_root,
        procedure_metadata=args.procedure_metadata,
    )
    manifest_root = args.manifest_root / args.benchmark / f"seed-{args.seed}"
    fingerprint = _manifest_hash(manifest_root)
    config_hash = hashlib.sha256(
        json.dumps(config, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    output = args.output_root / args.benchmark / args.setting / "FlyGCL" / f"seed-{args.seed}"
    output.mkdir(parents=True, exist_ok=True)
    final_path = output / "final_results.json"
    if final_path.is_file() and not args.force:
        previous = json.loads(final_path.read_text())
        if previous.get("status") == "complete" and previous.get("manifest_sha256") == fingerprint and previous.get("config_sha256") == config_hash:
            print(f"[skip complete] {final_path}")
            return 0
        raise ValueError(f"existing run does not match current inputs: {final_path}")
    _seed(args.seed)
    if args.benchmark == "skill":
        result = _run_skill(config, args.setting, args.seed, manifest_root)
    else:
        targets = {target: _run_action_target(config, args.setting, args.seed, manifest_root, target)
                   for target in ("verb", "noun")}
        metrics = {}
        for metric in ("A_last", "A_auc"):
            cells = {"Ego-V": targets["verb"]["ego"][metric], "Ego-N": targets["noun"]["ego"][metric],
                     "Exo-V": targets["verb"]["exo"][metric], "Exo-N": targets["noun"]["exo"][metric]}
            metrics[metric] = {**cells, "Avg": float(np.mean(list(cells.values())))}
        result = {"targets": targets, "metrics": metrics}
    final = {"status": "complete", "benchmark": args.benchmark, "setting": args.setting,
             "method": "FlyGCL", "seed": args.seed, "manifest_sha256": fingerprint,
             "config_sha256": config_hash, **result}
    final_path.write_text(json.dumps(final, indent=2, sort_keys=True) + "\n")
    return 0


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--benchmark", choices=("skill", "anticipation"), required=True)
    parser.add_argument("--setting", required=True)
    parser.add_argument("--seed", type=int, choices=(42, 43, 44), required=True)
    parser.add_argument("--manifest-root", type=Path, default=Path("flygcl/runs/manifests"))
    parser.add_argument("--output-root", type=Path, default=Path("flygcl/runs"))
    parser.add_argument("--device")
    parser.add_argument("--num-workers", type=int)
    parser.add_argument("--annotation-root", type=Path)
    parser.add_argument("--feature-root", type=Path)
    parser.add_argument("--procedure-metadata", type=Path)
    parser.add_argument("--force", action="store_true")
    return run_job(parser.parse_args())


if __name__ == "__main__":
    raise SystemExit(main())
