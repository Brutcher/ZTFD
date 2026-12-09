import importlib.util
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def main() -> None:
    checks = {
        "project_root": str(PROJECT_ROOT),
        "torch_installed": _has_module("torch"),
        "torchvision_installed": _has_module("torchvision"),
        "pillow_installed": _has_module("PIL"),
        "fish_dataset_exists": (PROJECT_ROOT / "CDFSOD-benchmark" / "FISH").exists(),
        "fish_1shot_exists": (PROJECT_ROOT / "CDFSOD-benchmark" / "FISH" / "annotations" / "1_shot.json").exists(),
        "dinov2_weights_exists": (PROJECT_ROOT / "weights" / "dinov2_vitb14.pth").exists(),
        "dinov2_repo_exists": (PROJECT_ROOT / "dinov2-main").exists(),
        "dinov2_hubconf_exists": (PROJECT_ROOT / "dinov2-main" / "hubconf.py").exists(),
    }
    checks["ready"] = all(value for key, value in checks.items() if key != "project_root")
    print(json.dumps(checks, ensure_ascii=False, indent=2))


def _has_module(name: str) -> bool:
    return importlib.util.find_spec(name) is not None


if __name__ == "__main__":
    main()
