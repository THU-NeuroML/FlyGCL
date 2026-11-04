"""Small CPU demonstration using the released olfactory model classes."""
from __future__ import annotations

import csv
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from scipy.spatial.distance import cdist
from torch.nn import functional as F

from flymodel.main.config import Config
from flymodel.main.data import balanced_prototype_groups
from flymodel.main.experiment import inherit_expert, online_route
from flymodel.main.model import ExpertBank, FixedEncoder


METHODS = {"Baseline": (False, False), "EL": (False, True),
           "MoE": (True, False), "MoE+EL": (True, True)}


def _rng(seed, stream):
    return np.random.default_rng(np.random.SeedSequence([2026, 8, 23, 4, seed, stream]))


def connectome_weights(seed: int, cfg: Config):
    """Empirically resample the bundled observed FlyWire histograms."""
    path = Path(__file__).parent / "demo_assets" / "flywire_counts.csv"
    with path.open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    observations = {}
    for connection in ("ORN-PN", "PN-KC"):
        selected = [r for r in rows if r["connection"] == connection and r["kind"] == "observed"]
        observations[connection] = np.repeat(
            [int(r["synapses"]) for r in selected], [int(r["count"]) for r in selected]
        ).astype(np.float64)
    orn_pn = _rng(seed, 5).choice(observations["ORN-PN"], size=(cfg.n_pn, cfg.orn_per_channel))
    orn_pn = (orn_pn / orn_pn.sum(1, keepdims=True)).astype(np.float32)
    sparsity = {r["kind"]: int(r["count"]) for r in rows if r["kind"] in ("zero", "nonzero")}
    density = sparsity["nonzero"] / (sparsity["zero"] + sparsity["nonzero"])
    rng = np.random.default_rng(seed)
    shape = (cfg.n_pn, cfg.n_kc)
    mask = rng.random(shape) < density
    empty = np.flatnonzero(~mask.any(axis=0))
    mask[rng.integers(cfg.n_pn, size=len(empty)), empty] = True
    source = observations["PN-KC"]
    weights = np.random.default_rng(seed + 20_000).choice(source, size=shape)
    pn_kc = np.where(mask, weights / np.sqrt(np.mean(source ** 2)), 0).astype(np.float32)
    return orn_pn, pn_kc


def make_dataset(seed: int, cfg: Config):
    """Uniform odors, nearest-prototype labels, and balanced home-stage quotas."""
    prototypes = _rng(seed, 0).random((cfg.n_classes, cfg.odor_dim), dtype=np.float32)
    groups = balanced_prototype_groups(prototypes, cfg.n_regions, seed)
    dataset = {"prototypes": prototypes, "class_groups": groups}
    for split, quota, stream in (("train", cfg.train_per_stage, 1), ("test", cfg.test_per_stage, 2)):
        rng = _rng(seed, stream)
        xs, ys = [[] for _ in range(cfg.n_regions)], [[] for _ in range(cfg.n_regions)]
        counts = np.zeros(cfg.n_regions, dtype=int)
        # Rejection sampling retains the uniform conditional distribution in each group.
        while np.any(counts < quota):
            x = rng.random((8192, cfg.odor_dim), dtype=np.float32)
            y = cdist(x, prototypes, metric="sqeuclidean").argmin(1)
            for stage in range(cfg.n_regions):
                indices = np.flatnonzero(groups[y] == stage)[:max(0, quota - counts[stage])]
                xs[stage].append(x[indices]); ys[stage].append(y[indices])
                counts[stage] += len(indices)
        dataset[f"{split}_samples"] = np.concatenate([np.concatenate(parts) for parts in xs])
        dataset[f"{split}_labels"] = np.concatenate([np.concatenate(parts) for parts in ys]).astype(np.int64)
        dataset[f"{split}_regions"] = np.repeat(np.arange(cfg.n_regions), quota)
    dataset["stream_indices"] = _blurry_order(dataset, seed, cfg)
    assert np.unique(dataset["train_labels"]).size == cfg.n_classes
    assert np.unique(dataset["test_labels"]).size == cfg.n_classes
    return dataset


def _blurry_order(dataset, seed, cfg):
    """The released n=50, m=10 redistribution rule, with a smaller sample budget."""
    labels, home = dataset["train_labels"], dataset["train_regions"]
    selection = np.random.default_rng(np.random.SeedSequence([2026, 8, 24, 510_000, seed, 50]))
    kept, pool, quotas = [], [], []
    for stage in range(cfg.n_regions):
        classes = selection.permutation(np.flatnonzero(dataset["class_groups"] == stage))
        blurry_classes = classes[len(classes) // 2:]
        indices = np.flatnonzero(home == stage)
        blurry = np.isin(labels[indices], blurry_classes)
        rng = np.random.default_rng(np.random.SeedSequence([2026, 8, 24, 520_000, seed, 50, stage]))
        candidates = rng.permutation(indices[blurry])
        quota = len(candidates) * 10 // 100
        pool.append(candidates[:quota]); quotas.append(quota)
        kept.append(np.concatenate((indices[~blurry], candidates[quota:])))
    rng = np.random.default_rng(np.random.SeedSequence([2026, 8, 24, 530_000, seed, 50, 10]))
    pool = rng.permutation(np.concatenate(pool))
    parts, cursor = [], 0
    for stage, quota in enumerate(quotas):
        indices = np.concatenate((kept[stage], pool[cursor:cursor + quota]))
        rng = np.random.default_rng(np.random.SeedSequence([2026, 8, 24, 540_000, seed, 50, 10, stage]))
        parts.append(rng.permutation(indices)); cursor += quota
    order = np.concatenate(parts)
    assert np.array_equal(np.sort(order), np.arange(len(labels)))
    assert all(len(part) == cfg.train_per_stage for part in parts)
    return order


def make_bank(method: str, seed: int, cfg: Config):
    routed, temporal = METHODS[method]
    return ExpertBank(seed, cfg.n_regions if routed else 1, 3 if temporal else 1, cfg, "cpu")


@torch.no_grad()
def encode_dataset(encoder: FixedEncoder, dataset, seed: int, cfg: Config):
    """Reuse frozen features across methods; each training odor receives noise once."""
    result = {}
    generator = torch.Generator().manual_seed(seed + 150_000)
    for split in ("train", "test"):
        samples = dataset[f"{split}_samples"]
        if split == "train":
            samples = samples[dataset["stream_indices"]]
        features = torch.empty((len(samples), cfg.n_kc))
        if split == "train":
            # Respect training checkpoint boundaries as well as ordinary minibatches.
            targets = [stage * cfg.train_per_stage + round(cfg.train_per_stage * point / cfg.evaluation_points_per_region)
                       for stage in range(cfg.n_regions)
                       for point in range(1, cfg.evaluation_points_per_region + 1)]
            boundaries, position = [], 0
            for target in targets:
                while position < target:
                    end = min(position + cfg.batch_size, target)
                    boundaries.append((position, end)); position = end
        else:
            boundaries = [(start, min(start + cfg.evaluation_batch_size, len(samples)))
                          for start in range(0, len(samples), cfg.evaluation_batch_size)]
        for start, end in boundaries:
            x = torch.from_numpy(samples[start:end])
            features[start:end] = encoder(x, cfg.train_noise_sigma if split == "train" else 0, generator)
        result[split] = features
    return result


@torch.no_grad()
def _evaluate(bank, features, labels, seen, routed, sums, counts, active, cfg):
    predictions = []
    for start in range(0, len(labels), cfg.evaluation_batch_size):
        kc = features[start:start + cfg.evaluation_batch_size]
        routes = online_route(kc, sums, counts, active) if routed else torch.zeros(len(kc), dtype=torch.long)
        prediction = torch.empty(len(kc), dtype=torch.long)
        for expert in range(active if routed else 1):
            mask = routes == expert
            if mask.any():
                probability = bank.expert_logits(kc[mask], expert).softmax(-1).mean(1)
                prediction[mask] = probability.argmax(1)
        predictions.append(prediction)
    correct = torch.cat(predictions) == labels
    exposed = seen[labels]
    return float(correct[exposed].float().mean()), float(correct.float().mean())


def train_one(method: str, features, dataset, seed: int, cfg: Config):
    """One pass through the same stream; no replay or GPU use."""
    started = perf_counter()
    torch.manual_seed(seed)
    routed, temporal = METHODS[method]
    bank = make_bank(method, seed, cfg)
    rates = [1e-2, 1e-3, 1e-4] if temporal else [1e-3]
    optimizer = torch.optim.Adam([
        {"params": bank.head(expert, scale).parameters(), "lr": rate}
        for expert in range(bank.n_experts) for scale, rate in enumerate(rates)
    ])
    labels = torch.from_numpy(dataset["train_labels"][dataset["stream_indices"]])
    test_labels = torch.from_numpy(dataset["test_labels"])
    sums = torch.zeros((cfg.n_regions, cfg.n_kc), dtype=torch.float64)
    counts = torch.zeros(cfg.n_regions, dtype=torch.long)
    seen = torch.zeros(cfg.n_classes, dtype=torch.bool)
    records = []
    for stage in range(cfg.n_regions):
        if routed and stage:
            inherit_expert(bank, stage, optimizer)
        expert = stage if routed else 0
        start = stage * cfg.train_per_stage
        targets = [start + round(cfg.train_per_stage * point / cfg.evaluation_points_per_region)
                   for point in range(1, cfg.evaluation_points_per_region + 1)]
        position, losses = start, []
        for target in targets:
            while position < target:
                end = min(position + cfg.batch_size, target)
                kc, y = features["train"][position:end], labels[position:end]
                optimizer.zero_grad(set_to_none=True)
                logits = bank.expert_logits(kc, expert)
                loss = torch.stack([F.cross_entropy(logits[:, scale], y)
                                    for scale in range(bank.n_timescales)]).mean()
                loss.backward(); optimizer.step()
                if routed:
                    sums[stage] += kc.double().sum(0); counts[stage] += len(kc)
                seen[y] = True
                losses.append(float(loss.detach())); position = end
            exposed, overall = _evaluate(bank, features["test"], test_labels, seen,
                                         routed, sums, counts, stage + 1, cfg)
            records.append({"position": position, "exposed_accuracy": exposed, "overall_accuracy": overall})
        print(f"{method:8s} | stage {stage + 1}/{cfg.n_regions} | "
              f"loss {np.mean(losses):.3f} | exposed accuracy {100 * exposed:.2f}%", flush=True)
    positions = np.array([r["position"] for r in records])
    curve = np.array([r["exposed_accuracy"] for r in records])
    auc = np.trapezoid(curve, positions) / (positions[-1] - positions[0])
    return {"method": method, "records": records, "auc": float(auc),
            "final_accuracy": records[-1]["overall_accuracy"], "seconds": perf_counter() - started}
