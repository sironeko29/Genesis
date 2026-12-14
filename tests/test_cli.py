import json
import sys

import pytest

from genesis.cli import main


def run_cli(monkeypatch, *args):
    monkeypatch.setattr(sys, "argv", ["genesis", *map(str, args)])
    main()


def test_cli_preserves_input_and_emits_portable_reports(tmp_path, monkeypatch):
    source = tmp_path / "test.pt"
    run_cli(monkeypatch, "train", "--ticks", 3, "--population", 12, "--output", source)
    original = source.read_bytes()
    # Session.save used to turn test.bin into test.pt after checking the input path.
    for args in [
        ("convert", source, "--output", source.with_suffix(".bin")),
        ("convert", source, "--output", source),
        ("train", "--resume", source, "--ticks", 2, "--output", source),
    ]:
        with pytest.raises(SystemExit) as error:
            run_cli(monkeypatch, *args)
        assert error.value.code == 2
        assert source.read_bytes() == original
    run_cli(monkeypatch, "convert", source, "--output", tmp_path / "copy.pt")
    run_cli(monkeypatch, "train", "--ticks", 2, "--resume", tmp_path / "copy.pt",
            "--output", tmp_path / "continued.pt")
    assert source.read_bytes() == original
    report = json.loads((tmp_path / "continued.benchmark.json").read_text(encoding="utf-8"))
    assert report["checkpoint"] == "continued.pt"
    assert report["transitions"] > 0
    for journal in (tmp_path / "runs").glob("*.jsonl"):
        header = json.loads(journal.read_text(encoding="utf-8").splitlines()[0])
        if header.get("parent"):
            assert header["parent"]["source"] in {"test.pt", "copy.pt"}
    run_cli(monkeypatch, "evaluate", source, "--ticks", 3, "--seeds", 7, 11,
            "--output", tmp_path / "result")
    rows = json.loads((tmp_path / "result.json").read_text(encoding="utf-8"))
    assert {(r["seed"], r["mode"]) for r in rows} == {
        (seed, mode) for seed in (7, 11) for mode in ("trained", "untrained", "random")
    }
    assert (tmp_path / "result.csv").is_file()


def test_cli_rejects_unsafe_targets_before_loading(tmp_path, monkeypatch):
    source = tmp_path / "source.tmp"
    source.write_bytes(b"preserve this file")
    for args in [
        ("convert", source, "--output", source.with_suffix(".pt")),
        ("train", "--output", tmp_path / "bad.name.pt"),
        ("evaluate", source, "--ticks", 0),
    ]:
        with pytest.raises(SystemExit) as error:
            run_cli(monkeypatch, *args)
        assert error.value.code == 2
    assert source.read_bytes() == b"preserve this file"
    assert not (tmp_path / "runs").exists()
