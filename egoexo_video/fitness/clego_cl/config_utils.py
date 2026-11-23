from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


def load_yaml_config(path: str) -> Dict[str, Any]:
    """Read a fitness benchmark configuration."""
    import yaml

    with open(path, encoding="utf-8") as config_file:
        config = yaml.safe_load(config_file)
    if not isinstance(config, dict):
        raise ValueError(f"Expected a configuration mapping in {path}")
    base = config.pop("_base_", None)
    if base is None:
        return config
    merged = {}
    for relative in base if isinstance(base, list) else [base]:
        merged.update(load_yaml_config(str(Path(path).parent / relative)))
    merged.update(config)
    return merged


def split_argv_config(argv: List[str]) -> Tuple[Optional[str], List[str]]:
    """Extract --config <path> from argv, return (config_path, remaining_argv)."""
    cfg_path = None
    out = []
    i = 0
    while i < len(argv):
        a = argv[i]
        if a == "--config" and i + 1 < len(argv):
            cfg_path = argv[i + 1]
            i += 2
            continue
        out.append(a)
        i += 1
    return cfg_path, out


def apply_config_as_defaults(parser, cfg: Dict[str, Any]) -> None:
    """Set argparse defaults using keys present in cfg."""
    # only apply flat key/value pairs
    flat = {k: v for k, v in cfg.items() if isinstance(k, str)}
    parser.set_defaults(**flat)
