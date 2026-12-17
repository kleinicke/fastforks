"""The host runtime of the shipped `_measured_graphs` profiles: one intra-op CPU thread (with OMP_NUM_THREADS=4)."""

import torch

torch.set_num_threads(1)
