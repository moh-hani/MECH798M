"""Export V6+ predictions for all supplied cases and compare the three evaluation geometries."""
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from train_v6_plus import StreamNet, predict_uv
from vortex_tools import corner_masks, lower_region

torch.set_num_threads(2)
results = Path('results')
results.mkdir(exist_ok=True)
data = pd.read_csv('data/snapshots.csv')
data = data.loc[np.isclose(data.time_s, 100)].copy()
assert not data.duplicated(['H_W', 'x', 'y']).any()
checkpoint = torch.load('runs/seed0/V6_PINN.pt', map_location='cpu', weights_only=True)
model = StreamNet(**checkpoint['cfg']).eval()
model.load_state_dict(checkpoint['state'])
coords = ['x', 'y', 'H_W']
velocity = ['u', 'v']
points = torch.tensor(data[coords].to_numpy(), dtype=torch.float32)
data[['V6_plus_u', 'V6_plus_v']] = predict_uv(model, points).numpy()
data['V6_plus_speed'] = np.hypot(data.V6_plus_u, data.V6_plus_v)
data['V6_plus_vector_error'] = np.hypot(data.V6_plus_u - data.u, data.V6_plus_v - data.v)
data.to_csv(results / 'predictions_all_cases.csv', index=False)

baseline = pd.read_csv('data/V5A_reference_predictions.csv')
comparison = data.merge(baseline[coords + ['V5A_u', 'V5A_v']], on=coords,
                        how='inner', validate='one_to_one')
assert len(comparison) == 19_200
comparison.to_csv(results / 'predictions_evaluation_cases.csv', index=False)
records = []
for aspect, frame in comparison.groupby('H_W'):
    pts = frame[coords].to_numpy()
    left, right = corner_masks(pts)
    ref = frame[velocity].to_numpy()
    for name in ('V5A', 'V6_plus'):
        error = frame[[f'{name}_u', f'{name}_v']].to_numpy() - ref
        squared = (error**2).sum(axis=1)
        records.append(dict(H_W=aspect, split=frame.split.iloc[0], model=name,
                            full_rmse_m_s=np.sqrt(squared.mean()),
                            lower_interior_rmse_m_s=np.sqrt(squared[lower_region(pts)].mean()),
                            bottom_left_rmse_m_s=np.sqrt(squared[left].mean()),
                            bottom_right_rmse_m_s=np.sqrt(squared[right].mean()),
                            relative_l2_pct=100*np.linalg.norm(error)/np.linalg.norm(ref)))
pd.DataFrame(records).to_csv(results / 'V5A_V6_Plus_metrics.csv', index=False)
print(f'Exported {len(data):,} predictions and {len(comparison):,} evaluation rows.')
