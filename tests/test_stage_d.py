"""Stage D tooling (CP-10d 0035, docs/STAGE_D.md): registry, B4 gate, planner (device split, time limits, GPU-hours,
refusals), the single submit script's refusal, the S3 configs, and the significance families on real tiny runs made
through main.py. No mocks; the only synthetic inputs are measurement files in the smoke.json format (a CPU cannot
produce GPU timings)."""
import json
import os
import subprocess
import sys
from collections import Counter, defaultdict

import pytest

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, 'tests'))
sys.path.insert(0, os.path.join(REPO, 'scripts', 'stage_d'))
import registry as R  # noqa: E402
import plan as P  # noqa: E402
import make_submit as MS  # noqa: E402

PY = sys.executable


def test_registry_run_set():
    for w in ('fedprism', 'fedprism_r32', 'fedprism_r64', 'fedhera_prismagg_m2'):
        assert R.missing_configs(w) == [], w
        jobs = R.jobs(w)
        seeds = {j['seed'] for j in jobs}
        assert seeds <= set(R.SEEDS_FULL) and not seeds & set(range(10))      # fresh seeds only
        assert len({(j['config'], j['seed']) for j in jobs}) == len(jobs)
        prim = [j for j in jobs if j['block'] == 'P']
        assert len(prim) == len(R.DATASETS) * (1 + len(R.PRIMARY_BASELINES)) * len(R.SEEDS_FULL)
        for ds in R.mc.LLM:     # no original engine on the LLMs: fedhello_fixed takes its slot
            arms = {j['arm'] for j in prim if j['dataset'] == ds}
            assert 'fedhello_original' not in arms and 'fedhello_fixed' in arms
        assert {j['result_arm'] for j in prim if j['arm'] == w} == {R.result_arm(w)}
    assert R.missing_configs('fedprism_r')          # FedPRISM-R has no configs: it cannot be recorded or run
    assert R.result_arm('fedprism') == 'fedprism_s2'
    # the counts quoted in docs/STAGE_D.md
    c = Counter(j['block'] for j in R.jobs('fedprism'))
    # CP-10d 0042 (amendment 2026-12-23): S1 only CIFAR-100 and DomainNet-121, seeds 10-12 (was 525 runs, total 959)
    assert dict(c) == {'P': 175, 'S1': 210, 'S2': 220, 'S3': 39}
    assert {j['dataset'] for j in R.jobs('fedprism') if j['block'] == 'S1'} == {'cifar100', 'domainnet121'}
    assert {j['seed'] for j in R.jobs('fedprism') if j['block'] == 'S1'} == {10, 11, 12}
    doc = open(os.path.join(REPO, 'docs', 'STAGE_D.md')).read()
    assert 'Total 959 runs' in doc and all(f'| {n} |' in doc for n in (175, 525, 220, 39))
    amend = doc.split('## Amendment 2026-12-23', 1)[1]
    assert 'Total 644 runs' in amend and all(f'| {n} |' in amend for n in (175, 210, 220, 39))


def test_stage_d_configs_generated():
    p = subprocess.run([PY, os.path.join(REPO, 'scripts/stage_d/make_configs.py'), '--check'], capture_output=True, text=True)
    assert p.returncode == 0, p.stdout
    from mmengine.config import Config
    d = os.path.join(REPO, 'config/experiments/fedprism_cp10')
    c = Config.fromfile(os.path.join(d, 'staged_k5/cp10_fedprism_r32.yaml'))
    base = Config.fromfile(os.path.join(d, 'confirm_k5/cp10_fedprism.yaml'))
    assert c.prism_lora_r == 32 and c.prism_val_holdout == 0 and c.prism_eval_schedule == 'every'
    assert {k for k in c.keys() if c[k] != base.get(k)} == {'prism_lora_r', 'prism_lora_alpha'}
    for s in ('budget_3_6_12', 'k5', 'r500'):     # same configs as the frozen confirmation folders, which stay untouched
        for a in ('fedprism', 'fedhello_original', 'fedhello_fixed'):
            assert Config.fromfile(os.path.join(d, f'staged_{s}/cp10_{a}.yaml')).to_dict() == \
                Config.fromfile(os.path.join(d, f'confirm_{s}/cp10_{a}.yaml')).to_dict()


def _meas_all(s=10.0):
    meas = {}
    for j in R.jobs('fedprism_r32'):
        for g in P.GPUS:
            meas[(j['setting_key'], j['arm'], g)] = (s, 'test input')
    return meas


def test_planner_devices_times_hours():
    jobs = P.build('fedprism_r32', _meas_all(10.0))
    groups = defaultdict(set)
    per_ds = defaultdict(Counter)
    for j in jobs:
        groups[(j['dataset'], j['setting_key'], j['seed'])].add(j['gpu'])
    for (ds, _, _), g in groups.items():
        assert len(g) == 1                          # one device model per (dataset, setting, seed) group
        per_ds[ds][next(iter(g))] += 1
    for ds, c in per_ds.items():                    # CP-10d 0042: no measured memory -> the RTX PRO 6000 only
        assert set(c) == {'RTX6000'}, (ds, c)
    for j in jobs:
        # CP-10d 0040: no measured peak memory -> one run per job
        assert len(j['runs']) <= (R.PACK_LLM if j['dataset'] in R.mc.LLM else 1)
        assert j['expected_h'] == pytest.approx(j['rounds'] * 10.0 / 3600)
        # CP-10d 0037: max(4 h, 2 x measured), capped at 7 days
        assert j['limit_h'] == pytest.approx(min(168.0, max(4.0, 2 * j['expected_h']))) and not j['capped']
    # a slow arm: 500 rounds x 100 s x 2 = 27.8 h -> 1-03:47:00
    meas = _meas_all(10.0)
    key = ('ledgar/pat10_roc631', 'fedra', 'RTX6000')
    meas[key] = (100.0, 'test input')
    j = [x for x in P.build('fedprism_r32', meas) if x['setting_key'] == key[0] and 'fedra' in x['arms']
         and x['gpu'] == 'RTX6000'][0]
    assert j['time'] == '1-03:47:00' and j['limit_h'] == pytest.approx(2 * 500 * 100 / 3600)
    # a job that would need more than 7 days is capped at 7 days and flagged
    meas[key] = (2000.0, 'test input')
    j = [x for x in P.build('fedprism_r32', meas) if x['setting_key'] == key[0] and 'fedra' in x['arms']
         and x['gpu'] == 'RTX6000'][0]
    assert j['limit_h'] == 168.0 and j['time'] == '7-00:00:00' and j['capped']
    assert P.hms(8.0) == '08:00:00' and P.hms(24.0) == '1-00:00:00' and P.hms(4.0) == '04:00:00'
    lines = []
    tot = P.summary(P.build('fedprism_r32', _meas_all(10.0)), out=lines.append)
    assert tot[4] == 0 and tot[2] > 0 and any(x.startswith('| TOTAL') for x in lines)


def test_planner_lookup_rules():
    meas = {('ledgar/pat10_roc631', 'fedra', 'RTX6000'): (5.0, 'x')}
    assert P.lookup(meas, 'ledgar/pat10_roc631', 'fedra', 'RTX6000', 'ledgar', False) == (5.0, 'measured')
    assert P.lookup(meas, 'ledgar/pat10_roc631', 'fedra', 'L40S', 'ledgar', False) == (5.0, 'other GPU (RTX6000)')
    assert P.lookup(meas, 'ledgar/iid_roc111', 'fedra', 'L40S', 'ledgar', False) == (None, 'UNMEASURED')
    assert P.lookup(meas, 'ledgar/iid_roc111', 'fedra', 'L40S', 'ledgar', True)[1].startswith('proxy: main')
    m3 = {('confirm_k5', 'fedhello_fixed', 'L40S'): (7.0, 'x')}
    assert P.lookup(m3, 'staged_k5', 'fedhello_fixed', 'L40S', 'cifar100', False) == \
        (7.0, 'measured (confirm_k5, same config)')
    jobs = P.build('fedprism_r32', {})
    lines = []
    tot = P.summary(jobs, out=lines.append)
    assert tot[4] == len(jobs) and tot[2] == 0 and any('NO measurement' in x for x in lines)


def _smoke_file(tmp_path, s=12.0, winners=('fedprism_r32', 'fedprism', 'fedhera_prismagg_m2'), peak=None):
    """peak: {dataset: peak GB} logged with per-phase peaks (CP-10d 0042), or None (no memory measured)."""
    rows, seen = [], set()
    for w in winners:
        for j in R.jobs(w, blocks=('P', 'S1', 'S2')):     # smoke.json covers the Stage C tree only
            ds, setting = j['setting_key'].split('/')
            if (ds, setting, j['arm']) in seen:
                continue
            seen.add((ds, setting, j['arm']))
            for g in ('NVIDIA L40S', 'NVIDIA RTX PRO 6000 Blackwell Server Edition'):
                rows.append(dict(dataset=ds, setting=setting, arm=j['arm'], ok=True, gpu=g, s_round_full=s))
                if peak and ds in peak:
                    rows[-1].update(peak_gb=peak[ds], peak_phases={'train': {'peak_reserved_gb': peak[ds]}})
    f = tmp_path / 'smoke.json'
    f.write_text(json.dumps(rows))
    return str(f)


def test_b4_gate_record_and_emit(tmp_path):
    rec = tmp_path / 'B4_RECORD.json'
    env = dict(os.environ, STAGE_D_B4_RECORD=str(rec))
    run = lambda *a: subprocess.run([PY] + list(a), cwd=REPO, env=env, capture_output=True, text=True)  # noqa: E731
    p = run('scripts/stage_d/plan.py', '--check-b4')
    assert p.returncode == 3 and 'not been recorded' in p.stdout
    smoke = _smoke_file(tmp_path)
    p = run('scripts/stage_d/plan.py', '--emit', str(tmp_path / 'j.tsv'), '--winner', 'fedprism_r32', '--smoke', smoke)
    assert p.returncode == 3 and not (tmp_path / 'j.tsv').exists()
    p = run('scripts/stage_d/plan.py', '--winner', 'fedprism_r32', '--smoke', smoke)
    assert p.returncode == 0 and 'PLANNING ONLY' in p.stdout and '| TOTAL |' in p.stdout
    rep = tmp_path / 'b4_report.txt'
    rep.write_text('B4 verdict (test input)\n')
    p = run('scripts/stage_d/record_b4.py', '--winner', 'fedprism_r', '--report', str(rep), '--by', 'test')
    assert p.returncode == 2 and 'no config' in p.stdout and not rec.exists()
    p = run('scripts/stage_d/record_b4.py', '--winner', 'fedprism_r32', '--report', str(tmp_path / 'nope'), '--by', 't')
    assert p.returncode == 2 and not rec.exists()
    p = run('scripts/stage_d/record_b4.py', '--winner', 'fedprism_r32', '--report', str(rep), '--by', 'test')
    assert p.returncode == 0 and json.loads(rec.read_text())['winner'] == 'fedprism_r32'
    p = run('scripts/stage_d/record_b4.py', '--winner', 'fedprism', '--report', str(rep), '--by', 'test')
    assert p.returncode == 2 and json.loads(rec.read_text())['winner'] == 'fedprism_r32'   # never re-recorded
    # CP-10d 0037: a record is provisional until the pre-registered full-pool check is finalized
    p = run('scripts/stage_d/plan.py', '--check-b4')
    assert p.returncode == 3 and 'not final' in p.stdout
    pool = tmp_path / 'b4_full_pool.json'
    pool.write_text(json.dumps({'verdict': 'REVERTS', 'winner': 'fedprism', 'gain': -0.01, 'pooled': {}}))
    p = run('scripts/stage_d/record_b4.py', '--finalize', '--full-pool', str(pool))
    assert p.returncode == 2 and '--freeze first' in p.stdout                  # no pre-registered rule yet
    p = run('scripts/stage_d/record_b4.py', '--freeze')
    assert p.returncode == 0
    r = json.loads(rec.read_text())
    assert r['status'] == 'provisional' and 'full_pool_rule' in r
    assert all(r[k] == R.sha256_of(f) for k, f in R.FROZEN.items())
    assert run('scripts/stage_d/plan.py', '--check-b4').returncode == 3
    p = run('scripts/stage_d/plan.py', '--smoke', smoke)       # plans with the provisional winner, emits nothing
    assert p.returncode == 0 and 'provisional winner fedprism_r32' in p.stdout
    bad = tmp_path / 'withheld.json'
    bad.write_text(json.dumps({'verdict': 'WITHHELD', 'winner': None, 'gain': None, 'pooled': {},
                               'problems': ['MISSING k5/fedhera_m2/seed 4']}))
    p = run('scripts/stage_d/record_b4.py', '--finalize', '--full-pool', str(bad))
    assert p.returncode == 2 and json.loads(rec.read_text())['status'] == 'provisional'
    inc = tmp_path / 'inconsistent.json'
    inc.write_text(json.dumps({'verdict': 'REVERTS', 'winner': 'fedhera_prismagg_m2', 'gain': -0.01, 'pooled': {}}))
    assert run('scripts/stage_d/record_b4.py', '--finalize', '--full-pool', str(inc)).returncode == 2
    p = run('scripts/stage_d/record_b4.py', '--finalize', '--full-pool', str(pool))
    assert p.returncode == 0, p.stdout
    r = json.loads(rec.read_text())
    assert (r['status'], r['winner'], r['provisional_winner']) == ('final', 'fedprism', 'fedprism_r32')
    assert run('scripts/stage_d/record_b4.py', '--finalize', '--full-pool', str(pool)).returncode == 2   # final
    assert run('scripts/stage_d/record_b4.py', '--freeze').returncode == 2
    assert run('scripts/stage_d/plan.py', '--check-b4').returncode == 0
    # a frozen file that changes afterwards invalidates the record
    r2 = dict(r, stage_d_frozen_sha256='0' * 64)
    rec2 = tmp_path / 'changed.json'
    rec2.write_text(json.dumps(r2))
    p = subprocess.run([PY, 'scripts/stage_d/plan.py', '--check-b4'], cwd=REPO, capture_output=True, text=True,
                       env=dict(env, STAGE_D_B4_RECORD=str(rec2)))
    assert p.returncode == 3 and 'changed after Stage D was frozen' in p.stdout
    p = run('scripts/stage_d/plan.py', '--emit', str(tmp_path / 'none.tsv'))       # no measurements
    assert p.returncode == 4 and not (tmp_path / 'none.tsv').exists()
    p = run('scripts/stage_d/plan.py', '--emit', str(tmp_path / 'j.tsv'), '--smoke', smoke)   # S3 unmeasured
    assert p.returncode == 4 and not (tmp_path / 'j.tsv').exists()
    p = run('scripts/stage_d/plan.py', '--emit', str(tmp_path / 'j.tsv'), '--smoke', smoke, '--blocks', 'P,S1,S2')
    assert p.returncode == 0, p.stdout
    lines = (tmp_path / 'j.tsv').read_text().splitlines()
    assert lines[0].startswith('job\tgpu\ttime')
    assert len(lines) - 1 == len(P.build('fedprism', _meas_all(), blocks=('P', 'S1', 'S2')))
    assert all(x.split('\t')[1] in ('L40S', 'RTX6000') for x in lines[1:])
    assert {int(x.split('\t')[3]) for x in lines[1:]} == set(R.SEEDS_FULL)


def test_submit_script_refuses_without_b4(tmp_path):
    for f in ('scripts/stage_d/submit_stage_d.sh', 'scripts/sbatch/stage_d_pack.sbatch'):
        assert subprocess.run(['bash', '-n', os.path.join(REPO, f)]).returncode == 0
    env = dict(os.environ, STAGE_D_B4_RECORD=str(tmp_path / 'missing.json'), PATH=os.path.dirname(PY) + os.pathsep +
               os.environ.get('PATH', ''))
    p = subprocess.run(['bash', os.path.join(REPO, 'scripts/stage_d/submit_stage_d.sh'), '--go'], env=env,
                       capture_output=True, text=True)
    assert p.returncode == 3 and 'refused' in p.stdout
    sb = open(os.path.join(REPO, 'scripts/sbatch/stage_d_pack.sbatch')).read()
    for must in ('--signal=USR1@600', 'conda.sh', 'PYTHONNOUSERSITE=1', 'PYTHONUNBUFFERED=1',
                 'HF_HOME=/projects/sciences/computing/afzya097/hf_cache', 'assert_gpu_model', 'plan.py --check-b4'):
        assert must in sb, must


def test_significance_stage_d_refuses_without_b4(tmp_path):
    env = dict(os.environ, STAGE_D_B4_RECORD=str(tmp_path / 'missing.json'))
    p = subprocess.run([PY, os.path.join(REPO, 'scripts/analysis/significance.py'), str(tmp_path), '--stage-d'],
                       env=env, capture_output=True, text=True)
    assert p.returncode == 3 and 'B4' in p.stdout


def test_families_structure():
    import stats
    fams = stats.families('fedprism_r32')
    prim = [f for f in fams if f[0] == 'PRIMARY']
    assert [f[1] for f in prim] == [f'FedPRISM - {b}' for b in R.PRIMARY_BASELINES]
    for _, _, arm, members in prim:
        assert arm == 'fedprism_r32' and len(members) == 5 and all(m[2] == R.SEEDS_FULL for m in members)
    orig = [f for f in prim if f[1].endswith('fedhello_original')][0][3]
    assert {m[0].split('/')[0]: m[1] for m in orig}['dolly15k'] == 'fedhello_fixed'
    assert stats.families('fedprism')[0][2] == 'fedprism_s2'


@pytest.fixture(scope='module')
def env(tmp_path_factory):
    import stage_c_fixtures as fx
    return fx.build(tmp_path_factory.mktemp('stage_d_fx'))


def test_family_rows_on_real_runs(env, tmp_path):
    """Real tiny runs through main.py at fresh seeds; a complete mini-family gives a verdict, an incomplete one is
    WITHHELD, and runs on different device models would be left out by the shared pairing rule."""
    from test_stage_c import run_main
    import stats
    sys.path.insert(0, os.path.join(REPO, 'scripts', 'analysis'))
    from cp10_runs import load_runs
    for arm in ('fedprism', 'fedra'):
        for seed in (10, 11):
            p, rd = run_main(tmp_path, env, 'ledgar', arm, seed=seed)
            assert p.returncode == 0 and rd, p.stderr[-3000:]
    runs = load_runs([tmp_path], verbose=False)
    key = 'ledgar/pat10_roc631'
    assert {(a, k) for (s, a, k) in runs if s == key} == {('fedprism_s2', 10), ('fedprism_s2', 11), ('fedra', 10),
                                                         ('fedra', 11)}
    rows, complete, have, want = stats.family_rows(runs, 'fedprism_s2', [(key, 'fedra', [10, 11])])
    assert complete and have == want == 2 and rows[0]['n'] == 2 and rows[0]['verdict'] != 'WITHHELD'
    assert rows[0]['best_mean'] is not None
    rows, complete, have, want = stats.family_rows(runs, 'fedprism_s2', [(key, 'fedra', [10, 11, 12])])
    assert not complete and (have, want) == (2, 3) and rows[0]['verdict'] == 'WITHHELD'
    lines = []
    res = stats.report(runs, 'fedprism', out=lines.append, only='PRIMARY', blind=False)
    assert stats.report(runs, 'fedprism', out=lines.append) == [] and 'BLINDED' in lines[-1] + ''.join(lines)
    assert all(not complete for _, _, _, complete in res) and any('WITHHELD' in x for x in lines)


# ------------------------------------------------------------------ CP-10d 0036: B4 recorded, the one submit script
def test_b4_recorded_fedhera_prism():
    rec, why = R.read_b4(require_final=False)
    assert rec is not None, why
    if rec['status'] == 'provisional':                    # CP-10d 0037: Stage D waits for the full-pool check
        assert R.read_b4()[0] is None and 'provisional' in R.read_b4()[1]
    # CP-10d 0041: the record may already be final on the cluster copy (finalize applies the pre-registered rule)
    assert rec['winner'] in ('fedhera_prismagg_m2', 'fedprism') and R.missing_configs(rec['winner']) == []
    assert rec['status'] in ('provisional', 'final') and 'gain over fedhera_m2 is > 0' in rec['full_pool_rule']
    assert 'otherwise FedPRISM r16' in rec['full_pool_rule']
    for k, f in R.FROZEN.items():                         # docs/STAGE_D.md and registry.py as frozen
        assert rec[k] == R.sha256_of(f), f
    import hashlib
    rep = os.path.join(REPO, rec['b4_report'])
    assert hashlib.sha256(open(rep, 'rb').read()).hexdigest() == rec['b4_report_sha256']
    txt = open(rep).read()   # the decision the rule gives on this report
    assert 'B1  fedhera_prismagg_m2 - fedhera_m2 pooled val gain +0.0084; collapse none -> SUCCESS' in txt
    assert 'B1b fedprism_r32 - fedhera_m2 pooled val -0.1180; collapse none -> NOT MET' in txt


def _final_record(tmp_path, winner='fedhera_prismagg_m2'):
    """A copy of the committed record, finalized (as record_b4.py --finalize would write it after STANDS)."""
    rec = json.load(open(os.path.join(REPO, 'docs', 'B4_RECORD.json')))
    rec.update(status='final', winner=winner)
    rec.update({k: R.sha256_of(f) for k, f in R.FROZEN.items()})   # CP-10d 0041: independent of a pending re-hash
    f = tmp_path / 'B4_final.json'
    f.write_text(json.dumps(rec))
    return str(f)


def _hours(t):
    d, hm = t.split('-') if '-' in t else ('0', t)
    h, m, _ = hm.split(':')
    return int(d) * 24 + int(h) + int(m) / 60


def test_make_submit(tmp_path):
    out = tmp_path / 'out'
    out.mkdir()
    from pipeline_fixture import neutral_record   # CP-10d 0052: records with every lr = the registered lr
    env = dict(os.environ, STAGE_D_B4_RECORD=_final_record(tmp_path), STAGE_D_SUBMIT_DIR=str(out),
               PIPELINE_0052_RECORD=neutral_record(tmp_path))
    ms = os.path.join(REPO, 'scripts/stage_d/make_submit.py')
    run = lambda *a: subprocess.run([PY, ms] + list(a), cwd=REPO, env=env, capture_output=True, text=True)  # noqa
    p = run()                                                       # no measurements: nothing written
    assert p.returncode == 4 and not os.listdir(out)
    prov = tmp_path / 'B4_provisional.json'
    prov.write_text(json.dumps(dict(json.load(open(os.path.join(REPO, 'docs', 'B4_RECORD.json'))), status='provisional')))
    p = subprocess.run([PY, ms], cwd=REPO, capture_output=True, text=True, env=dict(env, STAGE_D_B4_RECORD=str(prov)))
    assert p.returncode == 3 and 'provisional' in p.stdout and not os.listdir(out)   # B4 not final
    smoke = _smoke_file(tmp_path, s=12.0, peak={'cifar100': 10.0, 'domainnet121': 12.0, 'ledgar': 50.0,
                                                'natural_instruction': 30.0, 'dolly15k': 20.0})
    p = run('--smoke', smoke)
    assert p.returncode == 0, p.stdout
    jobs = P.build('fedhera_prismagg_m2', P.measurements([smoke]), allow_proxy=True, pk=P.peaks([smoke]))
    lines = (out / 'submit_all.sh').read_text().splitlines()
    assert len(lines) == len(jobs) and all(x.startswith('bash scripts/stage_d/submit_job.sh ') for x in lines)
    assert f'jobs: {len(jobs)} ' in p.stdout
    assert 'RTX6000:' in p.stdout and '| TOTAL |' in p.stdout       # GPU-h per model, dataset
    assert 'packed jobs (RTX6000: n x max peak <= 85 GB' in p.stdout                      # CP-10d 0051
    assert 'wall-clock, RTX6000 (8 concurrent planned; QOS rtx6000_unlimited 8 + rtx6000_advanced 4): expected' in p.stdout
    assert 'proxy: main' in p.stdout            # S3 and non-main settings use the main-setting smoke, flagged
    tot, order = defaultdict(float), []
    for x, j in zip(lines, jobs):
        f = x.split()
        gpu, time, seed, cfgs = f[2], f[3], int(f[5]), f[6].split(':')
        assert gpu in ('L40S', 'RTX6000') and seed in R.SEEDS_FULL and cfgs == j['configs']
        assert _hours(time) == pytest.approx(min(168, max(4.0, 2 * j['rounds'] * 12.0 / 3600)), abs=1 / 60), x
        tot[j['dataset']] += j['limit_h']
        if not order or order[-1] != j['dataset']:
            order.append(j['dataset'])
    assert len(order) == len(set(order)) == 5                       # one block of lines per dataset
    assert [tot[d] for d in order] == sorted(tot[d] for d in order)  # cheapest datasets first
    # CP-10d 0051 (amendment 2026-12-24): every group not pinned on the RTX PRO 6000, one model per group
    assert {x.split()[2] for x in lines} == {'RTX6000'}
    grp = defaultdict(set)
    for x, j in zip(lines, jobs):
        grp[(j['dataset'], j['setting_key'], j['seed'])].add(x.split()[2])
    assert all(len(v) == 1 for v in grp.values())
    w = MS.wall_clock(jobs)
    assert 'overall expected wall-clock' in p.stdout and '| block | device |' in p.stdout
    assert 'proxy times (main-setting measurement x clients/round' in p.stdout
    assert list(w) == ['RTX6000 (8 concurrent planned; QOS rtx6000_unlimited 8 + rtx6000_advanced 4)']
    assert 'memory packing (1.3 x measured peak' in p.stdout
    # waves under a per-user submit limit: same lines, same order, old files replaced
    p = run('--smoke', smoke, '--max-submit', '100')
    assert p.returncode == 0, p.stdout
    waves = sorted(out.glob('submit_wave_*.sh'))
    assert not (out / 'submit_all.sh').exists() and len(waves) == -(-len(lines) // 100)
    assert [w.name for w in waves][:2] == ['submit_wave_01.sh', 'submit_wave_02.sh']
    assert sum((w.read_text().splitlines() for w in waves), []) == lines
    assert all(len(w.read_text().splitlines()) <= 100 for w in waves)
    assert (out / 'smoke_submit_all.sh').read_text().splitlines() == [
        'bash scripts/stage_c/submit_smoke_half.sh A L40S 16:00:00',
        'bash scripts/stage_c/submit_smoke_half.sh B RTX6000 16:00:00']
    assert not os.path.exists(os.path.join(REPO, 'scripts/stage_d/submit_all.sh'))   # never a committed stale file


def test_submit_job_refuses_without_b4(tmp_path):
    for f in ('scripts/stage_d/submit_job.sh', 'scripts/stage_c/submit_smoke_half.sh'):
        assert subprocess.run(['bash', '-n', os.path.join(REPO, f)]).returncode == 0
    env = dict(os.environ, PATH=os.path.dirname(PY) + os.pathsep + os.environ.get('PATH', ''))
    cfg = R.jobs('fedhera_prismagg_m2')[0]
    line = ['bash', 'scripts/stage_d/submit_job.sh', 'L40S', '04:00:00', '0', '10', cfg['config'], cfg['arm']]
    prov = tmp_path / 'B4_provisional.json'
    prov.write_text(json.dumps(dict(json.load(open(os.path.join(REPO, 'docs', 'B4_RECORD.json'))), status='provisional')))
    for rec in (str(tmp_path / 'missing.json'), str(prov)):   # missing; provisional
        p = subprocess.run(line, cwd=REPO, env=dict(env, STAGE_D_B4_RECORD=rec), capture_output=True, text=True)
        assert p.returncode == 3 and 'B4 is not final' in p.stdout
    p = subprocess.run(['bash', 'scripts/stage_d/submit_job.sh', 'L40S', '04:00:00', '0', '10',
                        'experiments/stage_c/ledgar/pat10_roc631/sc_nope.yaml', 'nope'], cwd=REPO,
                       env=dict(env, STAGE_D_B4_RECORD=_final_record(tmp_path),
                                PIPELINE_0052_RECORD=__import__('pipeline_fixture').neutral_record(tmp_path)),
                       capture_output=True, text=True)
    assert p.returncode == 2 and 'missing config' in p.stdout
