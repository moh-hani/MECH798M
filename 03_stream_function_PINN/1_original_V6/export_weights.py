"""Convert each seed*/V6_PINN.pt under a runs folder into V6_PINN_weights.npz (plain NumPy),
so the trained models can be evaluated without PyTorch.
Usage:  python export_weights.py ..\\V6_runs
"""
import sys, json
from pathlib import Path
import numpy as np, torch

root = Path(sys.argv[1] if len(sys.argv) > 1 else '../V6_runs')
found = 0
for pt in sorted(list(root.glob('V6_PINN.pt'))+list(root.glob('seed*/V6_PINN.pt'))):
    ck = torch.load(pt, map_location='cpu', weights_only=False)
    arrays = {k.replace('.', '_'): v.detach().cpu().numpy() for k, v in ck['state'].items()}
    meta = dict(cfg=ck['cfg'], step=int(ck['step']), val_mse=float(ck['val_mse']),
                args={k: (v if isinstance(v, (int, float, str, bool, list)) or v is None else str(v)) for k, v in ck['args'].items()})
    np.savez(pt.parent / 'V6_PINN_weights.npz', meta=json.dumps(meta), **arrays)
    print('exported', pt.parent / 'V6_PINN_weights.npz', '| best step', meta['step'], '| val_mse', meta['val_mse'])
    found += 1
print(f'{found} model(s) exported' if found else f'no seed*/V6_PINN.pt found under {root.resolve()}')
