"""Repair incomplete Qwen generations in both existing batches."""
import eden_charxiv_qwen as backend
from eden_retry_common import main

if __name__ == "__main__":
    main(backend)
