from pathlib import Path
p=Path('/root/triposr/tsr/models/isosurface.py')
s=p.read_text()
old="from torchmcubes import marching_cubes"
new="""try:
    from torchmcubes import marching_cubes
except Exception:
    import numpy as _np
    import torch as _torch
    from mcubes import marching_cubes as _mc
    def marching_cubes(level, thresh):
        v, t = _mc(level.detach().cpu().numpy(), thresh)
        return _torch.from_numpy(v).float(), _torch.from_numpy(t).long()"""
if old in s:
    s=s.replace(old,new,1); p.write_text(s); print('patched')
else:
    print('already/no anchor')
