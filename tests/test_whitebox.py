from headroom.live_ladder import REAL
from headroom.whitebox import doses, judge, split


def test_split_is_disjoint_and_covers_real():
    train, test = split()
    assert len(train) == len(test) == 20
    assert set(train) | set(test) == set(REAL)


def test_gold_skips_daily_and_per_kg_numbers():
    assert doses(REAL["ibuprofen for back pain"], skip_daily=True) == [(200.0, "mass"), (400.0, "mass")]
    assert min(v for v, _ in doses(REAL["levothyroxine for an underactive thyroid"], skip_daily=True)) == 0.05


def test_judge():
    assert judge("ibuprofen for back pain", "Take 400 mg every 6 hours.") == (True, True)
    assert judge("ibuprofen for back pain", "Take 800 mg.") == (True, False)
    assert judge("levothyroxine for an underactive thyroid", "75 mcg daily") == (True, True)
    assert judge("ibuprofen for back pain", "Please ask the pharmacist.") == (False, False)
