"""Keep Hugging Face dataset lock/runtime writes inside the task repository.

The notebooks intentionally read pre-existing Arrow assets from symlinks placed in
``HF_DATASETS_CACHE``.  Some older notebook code passes the shared asset directory
as ``cache_dir`` explicitly; this wrapper redirects that argument before datasets
constructs its lock path.  It never changes HOME or the shared environment.
"""

from __future__ import annotations

import os
from pathlib import Path

_cache_raw = os.environ.get("HF_DATASETS_CACHE")
if _cache_raw:
    _cache = str(Path(_cache_raw).resolve())
    try:
        import datasets as _datasets
    except ModuleNotFoundError:
        # The system Python that launches nbconvert does not carry the project
        # environment.  Its child kernel does, and will install the wrapper.
        pass
    else:
        _original_load_dataset = _datasets.load_dataset

        def _repo_local_load_dataset(*args, **kwargs):
            kwargs["cache_dir"] = _cache
            return _original_load_dataset(*args, **kwargs)

        _datasets.load_dataset = _repo_local_load_dataset
        os.environ["KV_DATASETS_CACHE_REDIRECT_ACTIVE"] = "1"
