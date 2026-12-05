"""Model registry: versioned model files with the metadata the prediction contract needs.

models/<disease>/<name>-<version>/{model.pkl, meta.json}; models/<disease>/ACTIVE names the served model.
Swapping the served model (for example from the baseline to the AutoML winner) is a registry change only.
"""
import json
import pickle
from datetime import datetime, timezone
from pathlib import Path


def save(model, meta, model_dir, disease, activate=True):
    version = meta.get('version') or datetime.now(timezone.utc).strftime('%Y%m%d%H%M%S')
    meta = {**meta, 'version': version, 'saved_at': datetime.now(timezone.utc).isoformat()}
    d = Path(model_dir) / disease / f"{meta['name']}-{version}"
    d.mkdir(parents=True, exist_ok=True)
    with open(d / 'model.pkl', 'wb') as f:
        pickle.dump(model, f)
    (d / 'meta.json').write_text(json.dumps(meta, indent=1, default=str))
    if activate:
        (Path(model_dir) / disease / 'ACTIVE').write_text(d.name)
    return d


def load(model_dir, disease, name=None):
    base = Path(model_dir) / disease
    name = name or (base / 'ACTIVE').read_text().strip()
    with open(base / name / 'model.pkl', 'rb') as f:
        model = pickle.load(f)
    return model, json.loads((base / name / 'meta.json').read_text())


def list_models(model_dir, disease):
    base = Path(model_dir) / disease
    active = (base / 'ACTIVE').read_text().strip() if (base / 'ACTIVE').exists() else None
    return [dict(json.loads((p / 'meta.json').read_text()), active=p.name == active)
            for p in sorted(base.glob('*/')) if (p / 'meta.json').exists()]
