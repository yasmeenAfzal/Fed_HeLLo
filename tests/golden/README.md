# Golden baseline (CP-1)

`capture.py` runs the unmodified Fed-HeLLo bone engine (`ffm_fedavg_depthffm_fim`) on
`config/experiments/golden/image_cifar100_vit_fedavg_depthffm_fim-bone_tiny_pat10.yaml` (10 clients x 16
samples, 4 per round, 3 rounds, batch 8, FIM at round 2, 64 test images, seed 0) and stores per round the
allocation, FIM labels, sampled clients, losses, RNG-state hashes, and the SHA-256 of every LoRA/classifier
tensor after aggregation. `tests/test_regression.py` re-runs it and compares. It must pass at every later
checkpoint with all FedPRISM and fix flags off.

| File | Device | Precision | Tensor check |
|---|---|---|---|
| `fedhello_bone_gpu.json`, `_tensors.pt` | the model in its `meta.gpu_name` (`scripts/sbatch/golden_model.sh`; partition aoraki_gpu_L40 holds L40 and L40S) | fp16 (as `accelerate_single_gpu.yaml`) | allclose atol 1e-6 |
| `fedhello_bone_cpu.json`, `_tensors.pt` | CPU | fp32 | exact SHA-256 |

The golden is valid only in the environment it was captured in; the test fails if library versions differ.

**What is in git.** Only the two JSON files are committed. The `*_tensors.pt` files (about 9 MB each) are
gitignored: their SHA-256 sums are in `tests/golden/tensors.sha256`, and a backup copy is kept in
`/projects/sciences/computing/afzya097/fedprism_artifacts/golden/`. The GPU regression needs
`fedhello_bone_gpu_tensors.pt` in `tests/golden/`; restore it from the backup and check it with
`cd tests/golden && sha256sum -c tensors.sha256`. The CPU regression compares hashes only and needs no `.pt`.

Captured on Aoraki, job 6799542 (CP-1, approved): NVIDIA L40S, Python 3.9.25, torch 2.0.1 (CUDA 11.8),
transformers 4.31.0, peft 0.10.0, accelerate 0.21.0, datasets 2.18.0, numpy 1.24.4, scikit-learn 1.3.2.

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
