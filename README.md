# GENESIS

[日本語版](README.ja.md) · [Contributing](CONTRIBUTING.md) · [Roadmap](ROADMAP.md) · [Security](SECURITY.md)

GENESIS is a local, CPU-based artificial life simulator. Herbivores and predators share a grid, observe their immediate surroundings and act through neural policies. You can freeze learning, change a heritable trait and observe how the same policy behaves in a different body.

![A paused research world with 108 herbivores, 92 predators and a selected individual showing age, energy and recent actions](docs/observation.png)

The screenshot shows a previous experiment. A fresh session starts paused with 80 herbivores, 20 predators, PPO learning enabled on resume and mutation off. The interface is in Japanese. No pretrained weights or prior experiment data are required or included.

## Run locally

Use 64-bit Python 3.11 or 3.12 and a current browser. The project requires Python 3.11 or later and a compatible PyTorch build. No GPU, API key or hosted service is required. Initial installation needs access to Python package indexes.

Download and extract the source archive or clone the repository, then open the project folder. It should contain `pyproject.toml`.

```sh
git clone https://github.com/sironeko29/GENESIS.git
cd GENESIS
```

**Windows 11** — run `start_windows.bat` from the extracted folder. It uses the Windows `py` launcher to create a missing virtual environment and checks installed packages before downloading dependencies. Alternatively, run these PowerShell commands.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install "torch>=2.6,<3" --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe -m pip install -e .
.\.venv\Scripts\python.exe -m genesis.cli serve
```

**Linux** — use the CPU index for PyTorch, then the normal Python package index for GENESIS.

```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install "torch>=2.6,<3" --index-url https://download.pytorch.org/whl/cpu
python -m pip install -e .
python -m genesis.cli serve
```

Open [localhost on port 3000](http://127.0.0.1:3000). The server has no authentication. Keep it on the default loopback address. **Only open trusted local checkpoints.** Full worlds contain Python pickle data that can execute code during loading. See [SECURITY.md](SECURITY.md).

## First experiment

1. In **観戦・介入** (Observe), click an individual. Use **表示設定** for vision, paths, tracking and alternative field colors. Drag over cells to select an intervention area.
2. Click **実験を再開** (Resume). One tick advances the world once. The action counter accumulates actions from all individuals. Use **一時停止** to pause.
3. Open **種族別の分析** (Analysis) to compare populations and rewards. **環境・報酬設定** (Environment) separates live changes from settings requiring a new world.
4. In **遺伝子研究室** (Genetics), expand **実験・変異設定**. Choose C for learning and evolution, then manual mutation. Preview and confirm. Try setting the selected individual's genes to `{"speed":1.2}` in the direct edit mode. Choose whether the change passes to offspring.
5. Use **実験・保存管理** (Experiments) to set budgets, save or branch a world, and export statistics. Save before stopping the server with Ctrl+C.

The two species use separate shared PyTorch PPO policies. Untrained comparison groups are frozen. The seven actions are forward movement, two turns, eating, attacking, resting and reproduction. Each of the 226 observation inputs comes from local information or the individual's own state. Eleven inherited multipliers affect physical abilities. Reproduction copies the parent's heritable values and can introduce configured mutations. Policies are independent of inheritance.

| Experiment mode | PPO updates | New mutations |
| --- | --- | --- |
| A · Learning | Per-species setting | Off |
| B · Evolution | Frozen | As configured |
| C · Both | Per-species setting | As configured |
| D · Observation | Frozen | Off |

Life, death and reproduction continue in all four modes while the world runs. Mutations default to off. Extinction is possible. GENESIS does not automatically repopulate a species or script pursuit and escape.

## Command line

Use the same virtual environment. These examples bound training and compare random actions, an untrained network and the saved policies in fresh worlds with matched seeds. A short run is a functional check, not evidence of improved survival.

```sh
python -m genesis.cli train --ticks 32 --seed 42 --population 100 --output artifacts/demo.pt
python -m genesis.cli evaluate artifacts/demo.pt --ticks 32 --seeds 101 202 303 --output artifacts/comparison
python -m genesis.cli train --resume artifacts/demo.pt --ticks 16 --output artifacts/continued.pt
```

Use a new output name for each run. The example writes worlds, SQLite pedigrees, JSON/CSV results and run journals under `artifacts/`. Use a simple filename stem with letters, digits, hyphens or underscores. Keep the world and the matching SQLite file together. See [storage, migration and measurement notes](docs/experiments.md).

## Development

```sh
python -m pip install -e ".[test]"
python -m pytest -q
```

Tests generate their own data. See [CONTRIBUTING.md](CONTRIBUTING.md) for isolated Chromium tests and the code map. [CHANGELOG.md](CHANGELOG.md) distinguishes existing functionality from unreleased work.

## License

Original GENESIS code is [MIT licensed](LICENSE). The included Japanese font subsets use SIL OFL 1.1. The interface audit used [unslop](https://github.com/heydamir/unslop) by Damir Sokolovsky, CC BY 4.0. See [third-party notices](THIRD_PARTY_NOTICES.md).
