"""inkling-forge: Bandwidth- & Compute-Aware Edge Orchestrator Distillation & GGUF Packaging."""

import os

# Default to standard HTTPS CDN transfers when Rust hf-xet CAS encounters proxy/middleware restrictions
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

__version__ = "0.1.0"
