"""Hash the trained parameter files and record runtime versions on the training host."""
import hashlib,json,platform
from pathlib import Path
import torch,numpy as np
files={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(Path('.').glob('*.pt'))}
info=dict(checkpoint_sha256=files,torch=torch.__version__,cuda_runtime=torch.version.cuda,numpy=np.__version__,python=platform.python_version(),
          random_seeds=[1204,4921,7351],gpu='NVIDIA L20',inference='float32 neural forward, float64 per-case statistical evaluation',
          learning_rates=dict(large=.00045,compact_matched=.00045,small_lr_pilot=.001,extended_continuation=.00023))
Path('provenance.json').write_text(json.dumps(info,indent=2))

