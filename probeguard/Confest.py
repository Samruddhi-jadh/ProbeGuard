"""
conftest.py — project-wide test and run configuration.

Place this file at the project ROOT (same level as probeguard/).
Python loads it automatically before any script or test in the project.

What this does:
    1. Silences ChromaDB telemetry errors permanently
       "capture() takes 1 positional argument but 3 were given"
       This is a ChromaDB ≥ 0.4.x telemetry API change — the error is
       harmless but extremely noisy. We patch it at import time.

    2. Silences HuggingFace tokenizer FutureWarning about
       clean_up_tokenization_spaces (cosmetic deprecation, not a bug).

    3. Sets PYTHONHASHSEED=42 for reproducible hash-based operations.
"""

import os
import warnings

# ── Env vars: must be set BEFORE chromadb is imported anywhere ────────────────
os.environ.setdefault("ANONYMIZED_TELEMETRY",    "False")
os.environ.setdefault("CHROMA_TELEMETRY",        "False")
os.environ.setdefault("CHROMA_TELEMETRY_IMPL",   "none")
os.environ.setdefault("PYTHONHASHSEED",          "42")

# ── Warning filters ───────────────────────────────────────────────────────────
warnings.filterwarnings(
    "ignore",
    message=".*clean_up_tokenization_spaces.*",
    category=FutureWarning,
)
warnings.filterwarnings(
    "ignore",
    message=".*symlinks.*",
    category=UserWarning,
)
warnings.filterwarnings(
    "ignore",
    message=".*hf_xet.*",
)

# ── Patch ChromaDB telemetry at import time ───────────────────────────────────
# ChromaDB ≥ 0.4.x changed the telemetry.capture() signature.
# The internal posthog client still calls the old 2-arg form → TypeError.
# We replace the entire telemetry.capture with a no-op so the error
# never reaches the console. This is safe — telemetry is disabled anyway.
try:
    import chromadb.telemetry.product.posthog as _pg

    class _SilentPosthog:
        def capture(self, *args, **kwargs):
            pass
        def __getattr__(self, name):
            return lambda *a, **kw: None

    _pg.Posthog = _SilentPosthog

except Exception:
    pass  # If chromadb isn't installed yet, no-op


try:
    import chromadb.telemetry as _tel

    def _noop_capture(*args, **kwargs):
        pass

    if hasattr(_tel, "capture"):
        _tel.capture = _noop_capture

except Exception:
    pass