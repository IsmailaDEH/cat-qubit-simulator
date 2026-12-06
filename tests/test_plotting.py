"""Phase 5 : figures diagnostiques et commande plot."""

from pathlib import Path

import pytest
import yaml
from click.testing import CliRunner

from catqubit.cli import main

BASE = {
    "name": "fig",
    "system": {"N": 14, "alpha": 1.0, "kappa2": 1.0, "kappa1": 0.1},
    "initial_state": {"kind": "logical_0"},
    "time": {"t_final": 20.0, "n_points": 41},
}


def run(tmp_path, cfg, name="r"):
    p = tmp_path / f"{name}.yaml"
    p.write_text(yaml.safe_dump(cfg))
    out = tmp_path / name
    res = CliRunner().invoke(main, ["run", str(p), "-o", str(out)])
    assert res.exit_code == 0, res.output
    return out


@pytest.mark.parametrize(
    "extra, expected",
    [
        ({"solver": {"method": "exact"}}, {"observables.png", "decroissance.png"}),
        (
            {"solver": {"method": "exact"}, "output": {"store_states": True}},
            {"observables.png", "wigner.png"},
        ),
        ({"solver": {"method": "mcwf", "n_traj": 20}}, {"observables.png", "sauts.png"}),
    ],
)
def test_run_produces_expected_figures(tmp_path, extra, expected):
    out = run(tmp_path, {**BASE, **extra})
    names = {p.name for p in (out / "figures").glob("*.png")}
    assert expected <= names
    assert all((out / "figures" / n).stat().st_size > 5_000 for n in expected)


def test_plot_command_regenerates(tmp_path):
    cfg = {**BASE, "output": {"plots": False}}
    out = run(tmp_path, cfg)
    assert not (out / "figures").exists()
    res = CliRunner().invoke(main, ["plot", str(out)])
    assert res.exit_code == 0
    assert [Path(x).name for x in res.stdout.split()] == ["observables.png", "decroissance.png"]
    (tmp_path / "vide").mkdir()
    assert CliRunner().invoke(main, ["plot", str(tmp_path / "vide")]).exit_code == 2


def test_sweep_figure(tmp_path):
    p = tmp_path / "c.yaml"
    p.write_text(yaml.safe_dump({**BASE, "output": {"plots": False}}))
    res = CliRunner().invoke(
        main, ["sweep", str(p), "-p", "system.alpha=0.8,1.0,1.2", "-o", str(tmp_path / "sw")]
    )
    assert res.exit_code == 0, res.output
    assert (tmp_path / "sw" / "figures" / "balayage.png").is_file()


def test_streamlit_app_runs_without_exception():
    pytest.importorskip("streamlit")
    from streamlit.testing.v1 import AppTest

    root = Path(__file__).resolve().parents[1]
    at = AppTest.from_file(str(root / "app.py"), default_timeout=120).run()
    assert not at.exception
    assert len(at.tabs) == 4
