import pytest

from gearsignal import ask, report
from gearsignal.schema import THEMES


@pytest.fixture
def trends(tmp_path):
    def group(brand, product, year, n, **hits):
        counts = dict.fromkeys(THEMES, 0)
        counts.update(hits)
        return dict(brand=brand, product_type=product, year=year, n=n, counts=counts)

    rows = [
        group(None, None, None, 400, comfort=120, sound_mic=20, sensor_clicks=30, no_complaint=235),
        group(None, "headset", None, 300, comfort=120, sound_mic=20, no_complaint=165),
        group(None, "headset", 2021, 100, comfort=10, sound_mic=20, no_complaint=75),
        group(None, "headset", 2022, 200, comfort=110, no_complaint=90),
        # Twenty hidden reviews in an unknown year.
        group("Razer", "mouse", None, 100, sensor_clicks=30, no_complaint=70),
        group("Razer", "mouse", 2023, 80, sensor_clicks=25, no_complaint=55),
    ]
    report._export_csv(tmp_path, rows, {})
    return tmp_path / "trends.csv"


def test_uses_review_weighted_shares_without_double_counting_rollups(trends):
    result = ask.answer("What do headset buyers complain about most since 2021?", trends)
    assert result["product_type"] == "headset" and result["since"] == 2021
    assert result["reviews"] == 300
    assert result["themes"] == [
        {"theme": "comfort", "count": 120, "share": .4},
        {"theme": "sound_mic", "count": 20, "share": 20 / 300},
    ]
    assert ask.answer("Top complaints", trends)["reviews"] == 400


def test_matches_one_exact_published_group(trends):
    result = ask.answer("What are the top complaints for RAZER gaming mice in 2023?", trends)
    assert result["brand"] == "Razer" and result["year"] == 2023
    assert result["reviews"] == 80 and result["themes"][0]["share"] == 25 / 80
    assert ask.answer("Most common Razer mouse complaints", trends)["reviews"] == 100


def test_no_estimates_from_suppressed_years(trends):
    assert ask.answer("Top complaints for Razer mice since 2023", trends)["reviews"] == 80
    with pytest.raises(ValueError, match="Suppressed"):
        ask.answer("Top complaints for Razer mice since 2021", trends)
    with pytest.raises(ValueError, match="No published group"):
        ask.answer("Top complaints for Razer mice in 2021", trends)


def test_pending_report_has_no_answer(tmp_path):
    path = tmp_path / "trends.csv"
    with pytest.raises(ValueError, match="Build"):
        ask.answer("Top complaints", path)
    report._export_csv(tmp_path, [], {})
    with pytest.raises(ValueError, match="No published group"):
        ask.answer("Top complaints", path)


@pytest.mark.parametrize("question", [
    "Top complaints for Razer and Corsair", "Top complaints for webcams",
    "Top complaints in 2024", "Top complaints since 2020 in 2022",
    "Top complaints for headsets' OR 1=1", "DROP TABLE trends",
])
def test_rejects_unsupported_questions_before_querying(question, trends):
    with pytest.raises(ValueError):
        ask.answer(question, trends)
