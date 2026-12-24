import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from hootafpl.data import generate_all  # noqa: E402
from hootafpl.model import predict_next, train_models  # noqa: E402
from hootafpl.optimizer import greedy_squad, optimise_squad  # noqa: E402
from hootafpl.ranking import captain_picks, rank_players  # noqa: E402


@pytest.fixture(scope="session")
def data():
    return generate_all(seed=42)


@pytest.fixture(scope="session")
def trained(data):
    return train_models(data[1], seed=42)


@pytest.fixture(scope="session")
def ranked(data, trained):
    _, gameweeks, snapshot = data
    return rank_players(predict_next(snapshot, gameweeks, trained["best_model"]))


@pytest.fixture(scope="session")
def squad(ranked):
    return optimise_squad(ranked, budget=100.0)


@pytest.fixture(scope="session")
def greedy(ranked):
    return greedy_squad(ranked, budget=100.0)


@pytest.fixture(scope="session")
def captains(ranked):
    return captain_picks(ranked, top_n=5)
