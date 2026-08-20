from run_local_model import build_prompt
from score import gold_files, metrics


def test_plain_unified_and_git_patches_have_identical_labels():
    patch = '--- a/pkg/a.py\n+++ b/pkg/a.py\n@@ -1 +1 @@\n-x = 1\n+x = 2\n'
    assert gold_files(patch) == ['pkg/a.py']
    assert gold_files('diff --git a/pkg/a.py b/pkg/a.py\n' + patch) == ['pkg/a.py']


def test_added_deleted_and_nonproduction_paths():
    patch = '--- /dev/null\n+++ b/pkg/new.py\n@@ -0,0 +1 @@\n+x = 1\n--- a/pkg/old.py\n+++ /dev/null\n@@ -1 +0,0 @@\n-x = 1\n--- a/tests/test_a.py\n+++ b/tests/test_a.py\n@@ -1 +1 @@\n-a\n+b\n'
    assert gold_files(patch) == ['pkg/new.py', 'pkg/old.py']


def test_multi_file_coverage_does_not_equal_any_file_hit():
    m = metrics(['pkg/a.py'], ['pkg/a.py', 'pkg/b.py'])
    assert m['hit10'] == 1 and m['recall10'] == .5 and m['all10'] == 0


def test_rank_metrics_use_first_gold_position():
    m = metrics(['x.py', 'y.py', 'pkg/a.py', 'pkg/b.py'], ['pkg/a.py', 'pkg/b.py'])
    assert m['hit1'] == 0 and m['hit5'] == 1 and m['mrr10'] == 1 / 3 and m['all10'] == 1
    assert metrics(['x.py'], [])['recall10'] == 0


def test_prompt_order_ignores_candidate_order_and_caps_issue():
    task = {'instance_id': 'repo__x-1', 'problem_statement': 'cache ' * 5000}
    files = {'a.py': 'def cache(): pass\n', 'b.py': 'x = 1\n', 'c.py': 'y = 2\n'}
    prompt, paths = build_prompt(task, ['a.py', 'b.py', 'c.py'], files)
    assert (prompt, paths) == build_prompt(task, ['c.py', 'a.py', 'b.py'], files)
    assert prompt.count('cache ') < 2100
