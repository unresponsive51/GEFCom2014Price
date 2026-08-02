from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


# PROJECT_ROOT = Path(__file__).resolve().parents[1]
# DEFAULT_DATA_PATH = PROJECT_ROOT / "GEFComPrice" / "gefcom_dataset.csv"
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA_PATH = PROJECT_ROOT / "gefcom_dataset.csv"

@dataclass(frozen=True)
class ExperimentConfig:
    data_path: Path = DEFAULT_DATA_PATH
    target_date: str = "2013-12-17"
    quantiles: tuple[float, ...] = (0.1, 0.5, 0.9)
    strategy_quantile: str = "q50"
    threshold: float = 0.01
    cost_bps: float = 5.0
    min_train_days: int = 365
    backtest_days: int = 30
    random_state: int = 42

