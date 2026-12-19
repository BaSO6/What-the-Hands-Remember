"""Separate a failed position from losing the only solution to a target."""
from pathlib import Path
import csv
import numpy as np
if __name__=='__main__':
    with Path('development/profile_budget.csv').open('w',newline='') as f:
        w=csv.writer(f,lineterminator='\n')
        w.writerow(['data','targets','all_skills_ceiling','best_of_five_slow','lost_targets','lost_at_same_position'])
        for name in ['dev','legacy','design','tuning']:
            y=np.load(f'data/{name}_y.npz')['y'].astype(bool)
            all_skills=y.any(1)
            slow=y[:,10:].any(1)
            w.writerow([name,len(y),int(all_skills.sum()),int(slow.sum()),int((~slow&all_skills).sum()),
                     int((y.reshape(-1,3,5).any(1)&~y[:,10:]).sum())])
