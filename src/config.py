import os
import yaml
from pathlib import Path
from dotenv import load_dotenv
from typing import Dict, Any

load_dotenv()


class Config:
    # --- 1. Project config (usually set via environment variables) ---
    # usually in .env file, but can also be set in the shell environment
    BASE_DIR = Path(__file__).resolve().parent.parent
    DATA_ROOT = Path(os.getenv("DATA_ROOT", BASE_DIR / "data"))
    MODEL_ROOT = Path(os.getenv("MODEL_ROOT", BASE_DIR / "model"))
    OUTPUT_ROOT = Path(os.getenv("OUTPUT_ROOT", BASE_DIR / "output"))
    LOG_ROOT = Path(os.getenv("LOG_ROOT", BASE_DIR / "output" / "logs"))
    CACHE_ROOT = Path(os.getenv("CACHE_ROOT", BASE_DIR / "output" / "cache"))

    # whether to show progress bars (e.g., with tqdm) during data loading and training.
    SHOW_PROGRESS = os.getenv("SHOW_PROGRESS", "True").lower() in ("true", "1", "yes")
    SHOW_PROGRESS = not bool(os.environ.get("TQDM_DISABLE", False)) and SHOW_PROGRESS

    # NUM_PROCESSORS = int(os.getenv("NUM_PROCESSORS", os.cpu_count()))
    NUM_PROCESSORS = int(os.getenv("NUM_PROCESSORS", 8))

    # --- 2. Experiment config ---
    _experiment_config: Dict[str, Any] = {}

    @classmethod
    def load_experiment(cls, config_name: str = "default"):
        config_path = cls.BASE_DIR / "conf" / f"{config_name}.yaml"

        if not config_path.exists():
            raise FileNotFoundError(f"File does not exist: {config_path}")

        with open(config_path, "r", encoding="utf-8") as f:
            cls._experiment_config = yaml.safe_load(f)

    # --- 3. Access interface ---
    @classmethod
    def get(cls, key: str, default=None):
        """Get a configuration value by key, with an optional default if the key is not found."""
        return cls._experiment_config.get(key, default)

    @classmethod
    def get_nested(cls, *keys, default=None):
        """Get nested configuration values, e.g., Config.get_nested('model', 'hidden_size')"""
        val = cls._experiment_config
        for key in keys:
            if isinstance(val, dict):
                val = val.get(key)
            else:
                return default
        return val
