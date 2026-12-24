"""The arms of the CP-10d 0052 development pipeline (docs/SWEEP_D.md amendment 2026-12-24), in one place.

REFERENCE      tuned FedHera (the bar every candidate is measured against)
METHOD_0051    the frozen method before 0052 (B4 winner slot, FedHera + PRISM); eligible as the dev winner at its
               tuned lr, never withdrawn
BASELINES      tuned in step L, never withdrawn
FAMILIES       new candidates whose lr is tuned in step L (one per rule; F1 at its central mu 0.1)
VARIANTS       new candidates that take the lr of their family (F1 at mu 0.01 and 1)
COMBO          best client rule x best server rule, defined after C1 (pipeline_0052.py cand-c2)
Dropped before any run: FedHera-D (fedhera_d_beta), see the amendment (no bug; positive feedback with AdamW).
Each candidate is its base arm's config plus exactly its flags (tests/test_cp10d_0052.py checks this).
"""
REFERENCE = 'fedhera_m2'
METHOD_0051 = 'fedhera_prismagg_m2'
BASELINES = ['flexlora', 'hetlora', 'fedhello_fixed', 'fedplora']
FAMILIES = {   # name: (base arm, flags, role)
    'fedhera_m2_fcurv01': ('fedhera_m2', {'fedhera_fcurv_mu': 0.1}, 'client'),
    'fedhera_fisheragg_m2': ('fedhera_m2', {'fedhera_fisheragg': True}, 'server'),
    'fedhera_fisheragg_prismagg_m2': ('fedhera_prismagg_m2', {'fedhera_fisheragg': True}, 'server'),
    'fedhera_prismsimple_m2': ('fedhera_prismagg_m2', {'prism_kalman': False, 'prism_stage2': 's1'}, 'server'),
}
VARIANTS = {   # name: (family whose tuned lr it takes, base arm, flags, role)
    'fedhera_m2_fcurv001': ('fedhera_m2_fcurv01', 'fedhera_m2', {'fedhera_fcurv_mu': 0.01}, 'client'),
    'fedhera_m2_fcurv1': ('fedhera_m2_fcurv01', 'fedhera_m2', {'fedhera_fcurv_mu': 1.0}, 'client'),
}
CLIENT_RULES = ['fedhera_m2_fcurv001', 'fedhera_m2_fcurv01', 'fedhera_m2_fcurv1']
# server rules for the combination: the new ones and the frozen PRISM aggregation
SERVER_RULES = ['fedhera_fisheragg_m2', 'fedhera_fisheragg_prismagg_m2', 'fedhera_prismsimple_m2', METHOD_0051]
COMBO = 'fedhera_combo_m2'
# the GPU profile's stand-in for any combination: every new mechanism on at once (F1 + F2 + PRISM), the costliest
PROFILE_COMBO = 'fedhera_m2_fcurv01_fisheragg_prismagg'
PROFILE_COMBO_DEF = ('fedhera_prismagg_m2', {'fedhera_fcurv_mu': 0.1, 'fedhera_fisheragg': True})

NEW = list(FAMILIES) + list(VARIANTS) + [COMBO]
STEP_L_ARMS = [REFERENCE, METHOD_0051] + BASELINES + list(FAMILIES)
DEV_SETTINGS = ['main', 'k5', 'dn_main']   # C1 / C2 / dev decision / wave 2
LR_SOURCE = {'main': 'main', 'k5': 'main', 'dn_main': 'dn_main'}   # k5 (CIFAR-100, 5 per round) takes main's lrs


def definition(arm):
    """(base arm, flags) of a new candidate (None for the others)."""
    if arm in FAMILIES:
        return FAMILIES[arm][0], dict(FAMILIES[arm][1])
    if arm in VARIANTS:
        return VARIANTS[arm][1], dict(VARIANTS[arm][2])
    if arm == PROFILE_COMBO:
        return PROFILE_COMBO_DEF[0], dict(PROFILE_COMBO_DEF[1])
    return None


def lr_family(arm):
    """The step-L arm whose tuned lr this arm runs at."""
    if arm in VARIANTS:
        return VARIANTS[arm][0]
    return arm


def combo_definition(client, server):
    """The combination of a client rule (an F1 arm) and a server rule: the server rule's base and flags plus the
    client rule's mu. Its lr is the F1 family's tuned lr (the client rule changes the local optimisation)."""
    sb, sf = (server, {}) if server == METHOD_0051 else definition(server)
    cb, cf = definition(client)
    flags = dict(sf)
    flags.update(cf)
    return sb, flags


def yaml_flags(flags):
    out = []
    for k, v in sorted(flags.items()):
        if isinstance(v, bool):
            out.append(f'{k}: {"true" if v else "false"}')
        elif isinstance(v, str):
            out.append(f'{k}: {v}')
        else:
            out.append(f'{k}: {v!r}')
    return '\n'.join(out) + '\n'
