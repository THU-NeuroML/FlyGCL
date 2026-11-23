"""Training entry points for the EgoExo-Fitness continual benchmarks."""

from dataclasses import dataclass
from pathlib import Path


FITNESS_ROOT = Path(__file__).resolve().parent
SETTINGS = {
    "cvsd": ("ego_only_raan", "ego_exo_raan_rn", "ego_exo_raan_tl"),
    "cvsv": ("ego_only", "ego_exo"),
    "gev": ("ego_only", "ego_exo"),
    "ac": ("ego_only", "ego_anchor_exo_aux"),
}
METHODS = (
    "none", "er", "derpp", "ewc", "lwf", "l2p", "sprompt",
    "dualprompt", "vista", "flyprompt", "flygcl",
)


@dataclass(frozen=True)
class RunSpec:
    script: Path
    config: Path
    extra_args: tuple[str, ...]


def get_run_spec(task: str, setting: str, method: str) -> RunSpec:
    """Resolve one task, input setting, and method into a training command."""
    if task not in SETTINGS:
        raise ValueError(f"Unknown EgoExo-Fitness task: {task}")
    if setting not in SETTINGS[task]:
        raise ValueError(f"Unknown setting {setting!r} for task {task!r}")
    if method not in METHODS:
        raise ValueError(f"Unknown EgoExo-Fitness method: {method}")

    benchmark = FITNESS_ROOT / f"{task.upper()}_benchmark"
    trainer = "continual_train.py"
    if task == "ac" or method in {"flygcl", "dualprompt"}:
        trainer = "continual_train_dual_engine.py"

    extra_args = []
    if task == "ac":
        extra_args.extend((
            "--no_randomize_order", "--eval_task_masked_diagnostics",
            "--eval_disjoint_blurry_diagnostics", "--save_diagnostics",
            "--ac_multiview_mode", "single" if setting == "ego_only" else setting,
        ))
        if setting == "ego_anchor_exo_aux":
            extra_args.extend(("--ac_aux_anchor_loss_weight", "0.3"))
        if method in {"l2p", "sprompt", "dualprompt", "vista", "flyprompt", "flygcl"}:
            extra_args.extend((
                "--ac_router_logit_prior", "--ac_router_logit_prior_beta", "1.0",
                "--ac_router_logit_prior_source", "auto", "--ac_prototype_calibration",
                "--ac_prototype_lambda", "0.5", "--ac_prototype_temperature", "10.0",
            ))

    return RunSpec(
        script=benchmark / trainer,
        config=benchmark / "configs" / setting / f"{method}.yml",
        extra_args=tuple(extra_args),
    )
