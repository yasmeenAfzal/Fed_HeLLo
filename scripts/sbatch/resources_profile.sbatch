#!/bin/bash
# CP-10d 0026 resource audit: peak GPU memory of ONE client's local training per arm family and tier
# (scripts/resources/profile_memory.py; docs/RESOURCES.md). Not an accuracy run: random images, 3 local steps at
# batch 128 per configuration, 29 configurations, fp16 through accelerate as every CP-10 run. One process, nothing
# else on the GPU. Submit (you run this; one job; the second line only if you also want the RTX6000 numbers):
#   GPU=L40S    scripts/sbatch/submit_gpu.sh scripts/sbatch/resources_profile.sbatch
#   GPU=RTX6000 scripts/sbatch/submit_gpu.sh scripts/sbatch/resources_profile.sbatch
# CP-10d 0028 (B1b): RANKS="32 64" adds the FedPRISM client at LoRA ranks 32 and 64 (8 more configurations, alpha = r):
#   RANKS="32 64" TIME=$(scripts/sbatch/time_from_job.sh <Stage A profile job> 2) GPU=L40S \
#     scripts/sbatch/submit_gpu.sh scripts/sbatch/resources_profile.sbatch
#   (factor 2 = 1.5 x 37 / 29 configurations, rounded up)
# Output: log/resources_profile_<job>/profile.json and the table in resources_profile_<job>.out.
# Last line: "== PROFILE PASS|FAIL". Then, on the login node (CPU):
#   python scripts/resources/resource_audit.py log/ --profile log/resources_profile_<job>/profile.json --out resources_audit.md
#SBATCH --job-name=fedprism-resources
#SBATCH --account=afzya097
#SBATCH --qos=gpu_advanced
#SBATCH --partition=aoraki_gpu_L40
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=00:45:00
#SBATCH --signal=USR1@600
#SBATCH --output=resources_profile_%j.out
#SBATCH --error=resources_profile_%j.err

set -uo pipefail
source /projects/sciences/computing/afzya097/anaconda3/etc/profile.d/conda.sh
conda activate "${ENV_NAME:-fedhello}"
export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 HF_HOME=/projects/sciences/computing/afzya097/hf_cache
export CUBLAS_WORKSPACE_CONFIG=:4096:8
cd "$SLURM_SUBMIT_DIR"
source scripts/sbatch/aoraki_gpus.sh
assert_gpu_model "${GPU_TYPE:-}"
echo "== resources profile job $SLURM_JOB_ID on $SLURMD_NODENAME, $(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader | head -1), $(date)"
echo "== repo: $(git rev-parse HEAD) on $(git rev-parse --abbrev-ref HEAD)"
git status --short
python -c "import sys, torch, transformers, peft, accelerate; print(sys.version.split()[0], torch.__version__, torch.version.cuda, transformers.__version__, peft.__version__, accelerate.__version__)"
ACC_CFG=accelerate_single_gpu.yaml    # the fp16 single-GPU config of every CP-10 run
[ -f "$ACC_CFG" ] || { echo "!! $ACC_CFG not found in the repo root"; exit 2; }
OUT="log/resources_profile_${SLURM_JOB_ID}"
mkdir -p "$OUT"
T0=$(date +%s)
accelerate launch --config_file "$ACC_CFG" scripts/resources/profile_memory.py --out "$OUT/profile.json" \
  --batch-size 128 --steps 3 ${RANKS:+--ranks $RANKS}
RC=$?
echo "== profile exit $RC, $(( $(date +%s) - T0 )) s"
if [ "$RC" = "0" ] && [ -s "$OUT/profile.json" ]; then
  python scripts/resources/resource_audit.py --profile "$OUT/profile.json" | sed -n '/^## D/,$p'
  echo "== PROFILE PASS ($OUT/profile.json)"
else
  echo "== PROFILE FAIL"
  exit 1
fi
