"""Stage D configs (CP-10d 0035): block S3, the CIFAR-100 CP-10 settings, in their own folders
config/experiments/fedprism_cp10/staged_<budget_3_6_12 | k5 | r500>/ so that the frozen confirmation folders
(confirm_*, tests/test_confirmation.py) stay exactly as recorded and Stage D runs get their own setting key.
Each arm takes the confirm_<s> arm as its base and adds nothing (fedprism, fedhello_original, fedhello_fixed), or adds
only the B1 / B1b flags of fedprism_cp10/main/ (B4 candidates fedprism_r32, fedprism_r64, fedhera_prismagg_m2).
The Stage C tree (scripts/stage_c/make_configs.py) already has every candidate except FedPRISM-R.

  python scripts/stage_d/make_configs.py          # write
  python scripts/stage_d/make_configs.py --check  # compare (exit 1 on a difference)
"""
import os
import sys

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
CP10 = os.path.join(REPO, 'config', 'experiments', 'fedprism_cp10')
SETTINGS = ['budget_3_6_12', 'k5', 'r500']
SAME = ['fedprism', 'fedhello_original', 'fedhello_fixed']
CANDIDATES = {'fedprism_r32': 'fedprism', 'fedprism_r64': 'fedprism', 'fedhera_prismagg_m2': 'fedhera_m2'}


def files():
    out = {}
    for s in SETTINGS:
        d = os.path.join(CP10, f'staged_{s}')
        for a in SAME:
            out[os.path.join(d, f'cp10_{a}.yaml')] = (
                f"_base_ : ['../confirm_{s}/cp10_{a}.yaml']\n"
                f"# Stage D block S3 (CP-10d 0035, docs/STAGE_D.md): confirm_{s}/cp10_{a}.yaml unchanged, own folder.\n")
        for a, base in CANDIDATES.items():
            src = open(os.path.join(CP10, 'main', f'cp10_{a}.yaml')).read().splitlines()
            flags = [x for x in src[1:] if x.strip() and not x.startswith('#')]
            out[os.path.join(d, f'cp10_{a}.yaml')] = (
                f"_base_ : ['../confirm_{s}/cp10_{base}.yaml']\n"
                f"# Stage D block S3 (CP-10d 0035, docs/STAGE_D.md): B4 candidate {a} = confirm_{s}/cp10_{base}.yaml\n"
                f"# plus exactly the flags of fedprism_cp10/main/cp10_{a}.yaml (B1 / B1b).\n" + '\n'.join(flags) + '\n')
    return out


def main(argv=None):
    check = '--check' in (argv if argv is not None else sys.argv[1:])
    diff = []
    for p, b in files().items():
        if check:
            if not os.path.exists(p) or open(p).read() != b:
                diff.append(p)
        else:
            os.makedirs(os.path.dirname(p), exist_ok=True)
            open(p, 'w').write(b)
    if check:
        print('OK stage D configs' if not diff else 'DIFFER: ' + ' '.join(diff))
        return 1 if diff else 0
    print(f'wrote {len(files())} configs')
    return 0


if __name__ == '__main__':
    sys.exit(main())
