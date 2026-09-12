from score import metrics


def test_hit5_only_checks_the_first_five_positions():
    ranking = [f"pkg/file{i}.py" for i in range(1, 7)] + ["pkg/gold.py"]
    result = metrics(ranking, ["pkg/gold.py"])
    assert result["hit5"] == 0.0
    assert result["hit10"] == 1.0
