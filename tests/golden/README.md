# Golden baseline (CP-1)

`capture.py` runs the unmodified Fed-HeLLo bone engine (`ffm_fedavg_depthffm_fim`) on
`config/experiments/golden/image_cifar100_vit_fedavg_depthffm_fim-bone_tiny_pat10.yaml` (10 clients x 16
samples, 4 per round, 3 rounds, batch 8, FIM at round 2, 64 test images, seed 0) and stores per round the
allocation, FIM labels, sampled clients, losses, RNG-state hashes, and the SHA-256 of every LoRA/classifier
tensor after aggregation. `tests/test_regression.py` re-runs it and compares. It must pass at every later
checkpoint with all FedPRISM and fix flags off.

| File | Device | Precision | Tensor check |
|---|---|---|---|
| `fedhello_bone_gpu.json`, `_tensors.pt` | L40 | fp16 (as `accelerate_single_gpu.yaml`) | allclose atol 1e-6 |
| `fedhello_bone_cpu.json`, `_tensors.pt` | CPU | fp32 | exact SHA-256 |

The golden is valid only in the environment it was captured in; the test fails if library versions differ.

Login node, once, before the sbatch (downloads only, no training):

```bash
source /projects/sciences/computing/afzya097/anaconda3/etc/profile.d/conda.sh
conda activate fedhello
export PYTHONNOUSERSITE=1 HF_HOME=/projects/sciences/computing/afzya097/hf_cache
python -m pytest --version || pip install pytest
python -c "from transformers import AutoModelForImageClassification as M, AutoImageProcessor as P; \
m='google/vit-base-patch16-224-in21k'; P.from_pretrained(m); M.from_pretrained(m); \
from datasets import load_dataset; load_dataset('cifar100'); import evaluate; evaluate.load('accuracy'); print('cache OK')"
```
