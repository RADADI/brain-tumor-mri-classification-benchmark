from hashlib import file_digest
from pathlib import Path
import json
import os
import sys

roots = (
    'DatasetNew',
    'DatasetNew_Clean_v2',
    'publication_outputs_modern',
    'publication_outputs_ipas',
    'figures',
    'figure_review_all_models_PROVISIONAL',
)
fingerprints = {}
for root in roots:
    for base, _, filenames in os.walk(root):
        for name in filenames:
            path = Path(base) / name
            with path.open('rb') as f:
                digest = file_digest(f, 'sha256').hexdigest()
            stat = path.stat()
            fingerprints[path.as_posix()] = [digest, stat.st_size, stat.st_mtime_ns]
Path(sys.argv[1]).write_text(json.dumps(fingerprints, sort_keys=True))
print(f'{len(fingerprints)} original dataset, checkpoint, evaluation and figure files inventoried')
