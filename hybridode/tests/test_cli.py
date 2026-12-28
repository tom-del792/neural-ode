"""The command line: generate, train and evaluate, and the arguments it refuses."""

import json
from pathlib import Path

import pytest

from hybridode.cli import main


@pytest.mark.empty_runs
def test_command_line(
    small_data: Path, mini_network: Path, runs: Path, capsys: pytest.CaptureFixture
) -> None:
    main(["generate", str(small_data)])
    assert len(list((runs / "datasets").glob("*/dataset.npz"))) == 1
    main(["train", str(small_data), str(mini_network)])
    assert "r2_truth" in capsys.readouterr().out
    (run,) = (runs / "absorption" / "network" / "b_simple_nn").iterdir()
    main(["evaluate", str(run)])
    assert "r2_truth" in capsys.readouterr().out


def test_command_line_variant(
    small_data: Path, mini_network: Path, runs: Path, capsys: pytest.CaptureFixture
) -> None:
    main(["train", str(small_data), str(mini_network), "--variant", "c_spline"])
    (run,) = (runs / "absorption" / "network" / "c_spline").iterdir()
    assert json.loads((run / "run.json").read_text())["variant"] == "c_spline"
    capsys.readouterr()
    with pytest.raises(SystemExit):
        main(["train", str(small_data), str(mini_network), "--variant", "curve"])
    assert "invalid choice: 'curve'" in capsys.readouterr().err


def test_command_line_neural_ode(
    small_data: Path, mini_network: Path, runs: Path, capsys: pytest.CaptureFixture
) -> None:
    main(["train", str(small_data), str(mini_network), "--variant", "d_neural_ode"])
    assert "r2_truth" in capsys.readouterr().out
    (run,) = (runs / "absorption" / "network" / "d_neural_ode").iterdir()
    main(["evaluate", str(run)])
    assert "r2_truth" in capsys.readouterr().out
    with pytest.raises(SystemExit):
        main(["train", str(small_data), str(mini_network), "--variant", "recurrent"])
    assert "invalid choice: 'recurrent'" in capsys.readouterr().err


def test_command_line_latent_ode(
    small_data: Path, mini_network: Path, runs: Path, capsys: pytest.CaptureFixture
) -> None:
    main(["train", str(small_data), str(mini_network), "--variant", "e_latent_ode"])
    assert "r2_truth" in capsys.readouterr().out
    (run,) = (runs / "absorption" / "network" / "e_latent_ode").iterdir()
    main(["evaluate", str(run)])
    assert "r2_truth" in capsys.readouterr().out


def test_the_network_file_belongs_to_the_networks(
    small_data: Path, small_network: Path, capsys: pytest.CaptureFixture
) -> None:
    with pytest.raises(SystemExit):
        main(["train", str(small_data), str(small_network), "--variant", "a_mechanistic"])
    assert "no network" in capsys.readouterr().err
    with pytest.raises(SystemExit):
        main(["train", str(small_data), "--variant", "b_simple_nn"])
    assert "needs a network file" in capsys.readouterr().err
