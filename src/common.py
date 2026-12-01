from pathlib import Path
import json, random
import numpy as np
import torch, yaml

ROOT = Path(__file__).resolve().parents[1]
def load_config():
    with (ROOT / 'config.yaml').open(encoding='utf-8') as f: return yaml.safe_load(f)
def path(key, cfg=None):
    cfg = cfg or load_config()
    return ROOT / cfg['paths'][key]
def seed_everything(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)
def save_json(obj, file):
    file.parent.mkdir(parents=True, exist_ok=True)
    file.write_text(json.dumps(obj, ensure_ascii=False, indent=2, default=lambda x: float(x)), encoding='utf-8')
def segment_cached(text, cfg):
    from src.segmenter import segment
    cache_path = path('seg_cache', cfg)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cache = json.loads(cache_path.read_text(encoding='utf-8')) if cache_path.exists() else {}
    key = str(text)
    if key not in cache:
        cache[key] = segment(key, str(ROOT / cfg['vncorenlp_dir']))
        cache_path.write_text(json.dumps(cache, ensure_ascii=False, indent=2), encoding='utf-8')
    return cache[key]
def add_segmented(df, columns, cfg):
    out = df.copy()
    for col in columns: out[col + '_seg'] = out[col].map(lambda x: segment_cached(x, cfg))
    return out
