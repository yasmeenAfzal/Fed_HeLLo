"""CPU unit test for --fix_freeze_match (CP-0 4.7): the exact layer-index rule versus the original substring rule."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from algorithms.engine.ffm_prism import exact_frozen, substring_frozen  # noqa: E402


def name(j, w='lora_A'):
    return f'base_model.model.vit.encoder.layer.{j}.attention.attention.query.{w}.default.weight'


CLS = 'base_model.model.classifier.modules_to_save.default.weight'


def test_exact_rule_freezes_only_excluded_layers():
    excluded = {1, 2}
    assert [j for j in range(12) if exact_frozen(name(j), excluded)] == [1, 2]
    assert not exact_frozen(CLS, excluded)


def test_substring_rule_overfreezes_two_digit_layers():
    # The original rule: excluding layer 1 also freezes layers 10 and 11 (the 4.7 bug this flag fixes).
    no_weight = [1, 2]
    assert [j for j in range(12) if substring_frozen(name(j), no_weight)] == [1, 2, 10, 11]
    assert not substring_frozen(CLS, no_weight)


def test_rules_agree_without_0_or_1():
    # Excluding 0 or 1 also hits 10/11 under the substring rule, so those cases are left out here.
    for excluded in ([2], [3, 4, 5], [10], [11], [9, 10, 11], list(range(3, 10))):
        assert ([j for j in range(12) if exact_frozen(name(j), set(excluded))]
                == [j for j in range(12) if substring_frozen(name(j), excluded)]), excluded


def test_substring_rule_excluding_layer_0_also_freezes_layer_10():
    assert [j for j in range(12) if substring_frozen(name(j), [0])] == [0, 10]
    assert [j for j in range(12) if exact_frozen(name(j), {0})] == [0]
