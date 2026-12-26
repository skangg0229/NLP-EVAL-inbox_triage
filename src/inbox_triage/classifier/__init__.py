"""Dataset building, training and inference for the small encoder classifier (Phase 5)."""

import os

# Model weights are downloaded from the Hugging Face Hub once; never send usage telemetry.
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
