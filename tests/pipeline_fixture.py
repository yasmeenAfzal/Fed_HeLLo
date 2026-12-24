"""CP-10d 0052 test helper: a complete pipeline record whose every lr equals the registered a-priori lr and whose
method is the B4 winner, so Stage D (scripts/stage_d/tuned.py) keeps every registered config unchanged. Used by the
older make_submit tests, which then see exactly the plan they saw before 0052."""
import json
import os
import sys

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, 'scripts', 'analysis'))
sys.path.insert(0, os.path.join(REPO, 'scripts', 'stage_d'))


def neutral_record(tmp_path, method='fedhera_prismagg_m2'):
    import cand_0052 as CA
    import pipeline_0052 as PL
    import tuned as TU
    lrs = {st: {a: TU.a_priori(ds, a) for a in CA.STEP_L_ARMS if CA.definition(a) is None}
           for ds, st in TU.DS_SETTING.items()}
    for st in lrs:
        for a in CA.FAMILIES:
            lrs[st][a] = lrs[st][CA.REFERENCE]
    llm = {ds: {a: {'lr': TU.a_priori(ds, a)} for a in (method, CA.REFERENCE)} for ds in PL.LLM}
    rec = {'step_l': {'lrs': lrs}, 'confirm': {'method': method, 'adopted': False}, 'llm': {'lrs': llm},
           'c2': {'run': False, 'lr_family': None}}
    p = os.path.join(str(tmp_path), 'PIPELINE_0052_neutral.json')
    with open(p, 'w') as f:
        json.dump(rec, f)
    return p
