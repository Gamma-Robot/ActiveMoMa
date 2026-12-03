"""Runs a model server script with PyTorch's allocator capped at a share of the GPU's memory, so that a request that
would need more fails with an out-of-memory error instead of taking more. CUDA_VISIBLE_DEVICES selects the GPU.

    CUDA_VISIBLE_DEVICES=<gpu> python3 scripts/serving/serve_capped.py 0.45 <server script>
"""

import os
import runpy
import sys

import torch

torch.cuda.set_per_process_memory_fraction(float(sys.argv[1]))
sys.argv = sys.argv[2:]
# the script's own directory first, as `python script.py` puts it (hf_server_sft.py imports request_encoding.py
# from there)
sys.path.insert(0, os.path.dirname(os.path.abspath(sys.argv[0])))
runpy.run_path(sys.argv[0], run_name="__main__")
