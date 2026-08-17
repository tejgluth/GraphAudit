from run_official import collapsed_edges, graph_filename


def test_module_mapping_does_not_confuse_prefixes_or_use_gold():
    graph = {'nodes': [{'id': 'pkg.core.Engine.run'}, {'id': 'pkg.core2.f'}, {'id': 'tests.test_core.f'}, {'id': 'pkg.util.help'}], 'edges': [{'source': 'pkg.core.Engine.run', 'target': 'pkg.util.help'}, {'source': 'pkg.core2.f', 'target': 'pkg.util.help'}, {'source': 'tests.test_core.f', 'target': 'pkg.util.help'}]}
    edges, diag = collapsed_edges(graph, ['pkg/core.py', 'pkg/util.py'])
    assert edges == [(0, 1)]
    assert diag['mapped_nodes'] == 2


def test_unmapped_symbols_and_same_file_calls_add_no_edges():
    graph = {'nodes': [{'id': 'pkg.core.a'}, {'id': 'pkg.core.b'}, {'id': 'vendor.x'}], 'edges': [{'source': 'pkg.core.a', 'target': 'pkg.core.b'}, {'source': 'pkg.core.a', 'target': 'vendor.x'}]}
    edges, diag = collapsed_edges(graph, ['pkg/core.py'])
    assert edges == []
    assert diag['mapped_nodes'] == 2 and diag['mapped_source_files'] == 1


def test_graph_filename_strips_task_number_only():
    assert graph_filename({'instance_id': 'rich_3777', 'base_commit': 'abc'}) == 'rich_abc.json'
    assert graph_filename({'instance_id': 'my_repo_12', 'base_commit': 'f00'}) == 'my_repo_f00.json'
