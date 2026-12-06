"""Phase 4 : configuration, CLI et sorties (tests de bout en bout dans tmp_path)."""

import json
import subprocess
import sys
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import pytest
import yaml
from click.testing import CliRunner

from catqubit import cli as cli_mod
from catqubit.cli import main
from catqubit.config import apply_overrides, load_config, parse_config
from catqubit.errors import ConfigError
from catqubit.storage import read_run

ROOT = Path(__file__).resolve().parents[1]

SMALL = {
    "name": "petit",
    "seed": 3,
    "system": {"N": 12, "alpha": 0.0, "kappa2": 0.0, "kappa1": 1.0},
    "initial_state": {"kind": "coherent", "amplitude": [1.0, 0.0]},
    "time": {"t_final": 1.0, "n_points": 11},
    "solver": {"method": "rk4"},
    "output": {"plots": False},
}


def write_cfg(tmp_path, data, name="cfg.yaml"):
    p = tmp_path / name
    if name.endswith(".json"):
        p.write_text(json.dumps(data))
    else:
        p.write_text(yaml.safe_dump(data))
    return p


def invoke(*args):
    return CliRunner().invoke(main, [str(a) for a in args])


# --- configuration --------------------------------------------------------------------- #
def test_defaults_are_explicit_and_auto_N_resolved():
    cfg = parse_config({})
    r = cfg.resolved()
    assert isinstance(r.system.N, int) and r.system.N >= 10
    assert cfg.digest() == parse_config({}).digest()  # stable


@pytest.mark.parametrize(
    "bad, where",
    [
        ({"system": {"kappa1": -1}}, "system.kappa1"),
        ({"system": {"alpah": 2}}, "system.alpah"),  # faute de frappe détectée
        ({"solver": {"method": "euler"}}, "solver.method"),
        ({"initial_state": {"kind": "chat"}}, "initial_state.kind"),
        ({"name": "../evil"}, "name"),
        ({"time": {"n_points": 1}}, "time.n_points"),
        ({"output": {"store_samples": True}}, "store_samples"),
    ],
)
def test_invalid_configs_are_reported_with_location(bad, where):
    with pytest.raises(ConfigError, match=where.replace(".", r"\.")):
        parse_config(bad)


def test_overrides_and_formats(tmp_path):
    data = apply_overrides(SMALL, ["system.alpha=1.5", "solver.n_traj=10", "new.section.key=[1, 2]"])
    assert data["system"]["alpha"] == 1.5 and data["new"]["section"]["key"] == [1, 2]
    assert SMALL["system"]["alpha"] == 0.0  # original intact
    with pytest.raises(ConfigError):
        apply_overrides(SMALL, ["sans_egal"])
    with pytest.raises(ConfigError):
        apply_overrides(SMALL, ["system.N.x=1"])
    j = load_config(write_cfg(tmp_path, SMALL, "c.json"))
    y = load_config(write_cfg(tmp_path, SMALL, "c.yaml"))
    t = load_config(ROOT / "configs" / "trajectoires_chat.toml")
    assert j == y and t.solver.method == "mcwf"


@pytest.mark.parametrize(
    "content, ext", [("a: [1, 2", ".yaml"), ("{", ".json"), ("x = ", ".toml"), ("a", ".ini")]
)
def test_unreadable_files(tmp_path, content, ext):
    p = tmp_path / f"c{ext}"
    p.write_text(content)
    with pytest.raises(ConfigError):
        load_config(p)


@pytest.mark.parametrize("cfg", sorted((ROOT / "configs").glob("*.*")))
def test_shipped_example_configs_are_valid(cfg):
    load_config(cfg).resolved()


# --- validate -------------------------------------------------------------------------- #
def test_validate_ok_prints_resolved_config(tmp_path):
    res = invoke("validate", write_cfg(tmp_path, SMALL))
    assert res.exit_code == 0, res.output
    assert yaml.safe_load(res.stdout)["system"]["N"] == 12


def test_validate_error_codes(tmp_path):
    assert invoke("validate", tmp_path / "absent.yaml").exit_code == 2
    assert invoke("validate", write_cfg(tmp_path, {"system": {"N": 1}})).exit_code == 2
    trunc = {**SMALL, "system": {"N": 6, "alpha": 2.5, "kappa2": 1.0}}
    res = invoke("validate", write_cfg(tmp_path, trunc))
    assert res.exit_code == 3 and "Troncature" in res.output
    big = {**SMALL, "system": {"N": 90, "alpha": 1.0}, "solver": {"method": "exact"}}
    res = invoke("validate", write_cfg(tmp_path, big))
    assert res.exit_code == 2 and "rk4" in res.output


# --- run ------------------------------------------------------------------------------- #
def test_run_happy_path_and_outputs(tmp_path):
    out = tmp_path / "r1"
    res = invoke("run", write_cfg(tmp_path, SMALL), "-o", out)
    assert res.exit_code == 0, res.output
    assert Path(res.stdout.strip()) == out.resolve()
    for f in ("config.resolved.yaml", "metadata.json", "summary.json", "timeseries.parquet", "run.log"):
        assert (out / f).is_file(), f
    run = read_run(out)
    t = run.timeseries["t"].to_numpy()
    np.testing.assert_allclose(run.timeseries["n"], np.exp(-t), rtol=1e-8)  # |1|² e^{−κt}
    assert run.metadata["seed"] == 3 and run.metadata["catqubit_version"]
    assert run.config.system.N == 12
    logs = [json.loads(line) for line in (out / "run.log").read_text().splitlines()]
    assert {"start", "done"} <= {r.get("event") for r in logs}
    assert not list(tmp_path.glob(".r1.*"))  # pas de résidu temporaire


def test_run_refuses_overwrite_and_force_replaces(tmp_path):
    cfg = write_cfg(tmp_path, SMALL)
    out = tmp_path / "r"
    assert invoke("run", cfg, "-o", out).exit_code == 0
    res = invoke("run", cfg, "-o", out)
    assert res.exit_code == 2 and "--force" in res.output
    assert invoke("run", cfg, "-o", out, "--force", "--set", "time.n_points=5").exit_code == 0
    assert len(read_run(out).timeseries) == 5


def test_force_never_deletes_foreign_directory(tmp_path):
    foreign = tmp_path / "important"
    foreign.mkdir()
    (foreign / "these.tex").write_text("ne pas supprimer")
    res = invoke("run", write_cfg(tmp_path, SMALL), "-o", foreign, "--force")
    assert res.exit_code == 2 and "pas un dossier de run" in res.output
    assert (foreign / "these.tex").read_text() == "ne pas supprimer"


def test_numerical_failure_exit_3_and_no_partial_output(tmp_path):
    hot = {
        **SMALL,
        "system": {"N": 6, "alpha": 0.0, "kappa1": 1.0, "n_th": 3.0},
        "initial_state": {"kind": "vacuum"},
    }
    out = tmp_path / "chaud"
    res = invoke("run", write_cfg(tmp_path, hot), "-o", out)
    assert res.exit_code == 3 and "augmenter N" in res.output
    assert not out.exists() and not list(tmp_path.glob(".chaud.*"))


def test_interrupt_exit_130_and_cleanup(tmp_path, monkeypatch):
    import catqubit.runner as runner

    def boom(cfg):
        raise KeyboardInterrupt

    monkeypatch.setattr(runner, "run_simulation", boom)
    out = tmp_path / "stop"
    res = invoke("run", write_cfg(tmp_path, SMALL), "-o", out)
    assert res.exit_code == 130
    assert not out.exists() and not list(tmp_path.glob(".stop.*"))


def test_unexpected_error_exit_1(tmp_path, monkeypatch):
    import catqubit.runner as runner

    monkeypatch.setattr(runner, "run_simulation", lambda cfg: 1 / 0)
    res = invoke("run", write_cfg(tmp_path, SMALL), "-o", tmp_path / "x")
    assert res.exit_code == 1 and "ZeroDivisionError" in res.output


def test_seed_reproducibility_mcwf_and_csv(tmp_path):
    mc = {
        **SMALL,
        "system": {"N": 14, "alpha": 0.8, "kappa2": 1.0, "kappa1": 0.3},
        "initial_state": {"kind": "fock", "n": 2},
    }
    mc["solver"] = {"method": "mcwf", "n_traj": 30}
    mc["output"] = {"plots": False, "timeseries_format": "csv", "store_samples": True}
    cfg = write_cfg(tmp_path, mc)
    for name, seed in (("a", 5), ("b", 5), ("c", 6)):
        assert invoke("run", cfg, "-o", tmp_path / name, "--seed", seed).exit_code == 0
    a, b, c = (pd.read_csv(tmp_path / n / "timeseries.csv") for n in "abc")
    pd.testing.assert_frame_equal(a, b)
    assert not a["n"].equals(c["n"])
    assert {"n_stderr", "parity_stderr"} <= set(a.columns)
    jumps = pd.read_csv(tmp_path / "a" / "jumps.csv")
    assert set(jumps["channel"]) <= {"two_photon", "photon_loss"}
    with h5py.File(tmp_path / "a" / "samples.h5") as h:
        assert h["n"].shape == (30, 11)
    assert read_run(tmp_path / "a").jumps is not None


def test_store_states_hdf5(tmp_path):
    cfg = {**SMALL, "output": {"plots": False, "store_states": True}}
    out = tmp_path / "s"
    assert invoke("run", write_cfg(tmp_path, cfg), "-o", out).exit_code == 0
    with h5py.File(out / "states.h5") as h:
        rho = h["rho"][()]
        assert rho.shape == (11, 12, 12)
        np.testing.assert_allclose(np.trace(rho, axis1=1, axis2=2), 1.0, atol=1e-12)


def test_runs_dir_default_naming(tmp_path):
    res = invoke("run", write_cfg(tmp_path, SMALL), "--runs-dir", tmp_path / "runs")
    assert res.exit_code == 0
    p = Path(res.stdout.strip())
    assert p.parent == (tmp_path / "runs").resolve() and p.name.startswith("petit-")


# --- show / list / sweep ------------------------------------------------------------------ #
def test_show_and_list(tmp_path):
    out = tmp_path / "runs" / "r"
    invoke("run", write_cfg(tmp_path, SMALL), "-o", out)
    res = invoke("show", out)
    assert res.exit_code == 0 and "rk4" in res.stdout and "Observables" in res.stdout
    js = json.loads(invoke("show", out, "--json").stdout)
    assert js["N"] == 12
    lst = invoke("list", tmp_path / "runs")
    assert lst.exit_code == 0 and str(out) in lst.stdout
    assert invoke("show", tmp_path / "nulle_part").exit_code == 2
    (tmp_path / "vide").mkdir()
    assert invoke("show", tmp_path / "vide").exit_code == 2


def test_corrupted_run_is_reported(tmp_path):
    out = tmp_path / "r"
    invoke("run", write_cfg(tmp_path, SMALL), "-o", out)
    (out / "summary.json").write_text("{tronqué")
    res = invoke("show", out)
    assert res.exit_code == 2 and "corrompu" in res.output


def test_sweep_cartesian_product(tmp_path):
    out = tmp_path / "sw"
    res = invoke(
        "sweep",
        write_cfg(tmp_path, SMALL),
        "-p",
        "system.kappa1=0.5:1.0:3",
        "-p",
        "time.t_final=1,2",
        "-o",
        out,
    )
    assert res.exit_code == 0, res.output
    table = pd.read_parquet(out / "sweep.parquet")
    assert len(table) == 6 and {"system.kappa1", "time.t_final", "final.n"} <= set(table.columns)
    # ⟨n⟩(T) = e^{−κ₁ T} pour |β| = 1
    np.testing.assert_allclose(
        table["final.n"], np.exp(-table["system.kappa1"] * table["time.t_final"]), rtol=1e-7
    )
    assert len(list(out.glob("point-*/metadata.json"))) == 6
    assert invoke("show", out).exit_code == 0


@pytest.mark.parametrize(
    "param", ["system.alpha", "system.alpha=1:2", "system.alpha=1:2:0", "system.alpha=", "system.alpha=a:b:3"]
)
def test_sweep_invalid_param(tmp_path, param):
    res = invoke("sweep", write_cfg(tmp_path, SMALL), "-p", param, "-o", tmp_path / "sw")
    assert res.exit_code == 2
    assert not (tmp_path / "sw").exists()


def test_sweep_validates_all_points_before_computing(tmp_path, monkeypatch):
    called = []
    import catqubit.runner as runner

    monkeypatch.setattr(runner, "run_simulation", lambda cfg: called.append(cfg))
    res = invoke("sweep", write_cfg(tmp_path, SMALL), "-p", "system.kappa1=1,-1", "-o", tmp_path / "sw")
    assert res.exit_code == 2 and not called


def test_huge_amplitude_raises_truncation_error():
    from catqubit.core.states import coherent
    from catqubit.errors import TruncationError

    with pytest.raises(TruncationError):
        coherent(12, 62.0)


def test_python_module_entry_point():
    out = subprocess.run(
        [sys.executable, "-m", "catqubit", "--version"], capture_output=True, text=True, cwd=ROOT
    )
    assert out.returncode == 0 and "catqubit" in out.stdout


def test_cli_module_has_no_physics():
    # séparation des couches : la CLI ne contient aucun calcul numérique direct
    src = Path(cli_mod.__file__).read_text()
    assert "scipy" not in src and "solve_" not in src
