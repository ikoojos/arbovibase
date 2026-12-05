"""Settings from config/settings.yaml, overridable with environment variables (ARBOVIBASE_<KEY>)."""
import os
from dataclasses import dataclass, field
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]


@dataclass
class Settings:
    raw_dir: str = 'data/raw'                 # SINAN raw files: <raw_dir>/<disease>/<PREFIX><yy>.parquet
    store_dir: str = 'data/store'             # aggregated store (no personal data)
    model_dir: str = 'models'                 # model registry
    reference_dir: str = 'data/reference'     # municipality names and boundaries (optional)
    diseases: list = field(default_factory=lambda: ['dengue'])
    alert_min_cases: float = 10.0             # alert threshold floor (protocol section 6)
    alert_quantile: float = 0.9
    alert_years: int = 3                      # years of history used for each municipality's threshold
    api_url: str = 'http://localhost:8000'

    def path(self, key):
        p = Path(getattr(self, key))
        return p if p.is_absolute() else ROOT / p


def load(path=None) -> Settings:
    path = Path(path or os.environ.get('ARBOVIBASE_CONFIG', ROOT / 'config' / 'settings.yaml'))
    data = yaml.safe_load(path.read_text()) if path.exists() else {}
    s = Settings(**(data or {}))
    for k in s.__dataclass_fields__:
        env = os.environ.get(f'ARBOVIBASE_{k.upper()}')
        if env:
            setattr(s, k, env.split(',') if k == 'diseases' else (float(env) if isinstance(getattr(s, k), float) else env))
    return s
