# CP-10d 0034 smoke wrapper (scripts/stage_c/smoke.py): the real config, 3 rounds. NOT a result.
_base_ = ['../../../stage_c/natural_instruction/pat15_roc631/sc_fedhello_fedavgm_m05.yaml']
round = 3
prism_eval_schedule = 'sparse'
prism_eval_test_every = 1000000
prism_eval_test_last = 1
stage_c_eval_compare = 256
