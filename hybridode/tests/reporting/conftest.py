"""What the tests of the reports share: finished runs of two seeds, their protocol and a clock."""

from dataclasses import replace
from datetime import datetime
from pathlib import Path

import pytest

from hybridode.data.config import DataConfig
from hybridode.evaluation.evaluate import evaluate
from hybridode.evaluation.protocol import Seeds, default_protocol
from hybridode.reporting import summary_report
from hybridode.setup.config import LearningConfig
from hybridode.tuning.train import train

SEEDS = (1000, 1001)


def clock(second: int = 0) -> type[datetime]:
    """A clock which stands at a fixed time, so that a second report gets the name of the first."""

    class Clock(datetime):
        @classmethod
        def now(cls, tz=None):  # noqa: ARG003
            return cls(2026, 1, 1, 12, 0, second).astimezone()

    return Clock


@pytest.fixture
def two_seeds(monkeypatch: pytest.MonkeyPatch) -> None:
    """The protocol of these tests has the two seeds which they train, so that they are no demonstration."""
    protocol = replace(default_protocol(), seeds=Seeds(SEEDS))
    monkeypatch.setattr(summary_report, "default_protocol", lambda: protocol)


def final_runs(
    small_config: DataConfig, learning: LearningConfig, variant: str = "b_simple_nn"
) -> list[Path]:
    runs = []
    for seed in SEEDS:
        seeded = replace(learning, training=replace(learning.training, seed=seed))
        runs.append(train(small_config, seeded, variant=variant))
        evaluate(runs[-1])
    return runs
