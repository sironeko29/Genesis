# Contributing to GENESIS / 開発参加ガイド

English and Japanese are welcome. 日本語での報告・提案も歓迎します。初めての方は、再現手順の確認、READMEの改善、小さな回帰テストから参加できます。

Use a [bug report or feature request](https://github.com/sironeko29/GENESIS/issues/new/choose) for public discussion. For security concerns, follow [SECURITY.md](SECURITY.md). Describe the question before proposing a major model or data format change. Small fixes may go straight to a pull request.

## Local checks / 手元での確認

Fork the repository, clone your fork, create a topic branch and follow the [English](README.md) or [Japanese](README.ja.md) setup. Use a virtual environment with CPU PyTorch installed. Run these commands from the project root with that environment active.

```sh
python -m pip install -e ".[test,browser]"
python -m pip check
python -m pytest -q
python -m playwright install chromium
python scripts/browser_tests.py
```

On Linux hosts missing browser libraries, use `python -m playwright install --with-deps chromium` if system package installation is appropriate. Only the last two commands require a browser. The runner starts a separate local worker on an ephemeral port with temporary storage. Never point the individual UI suites at a live experiment. They create, edit and restore worlds.

Windowsで仮想環境を有効化していない場合、上記の `python` は `.\.venv\Scripts\python.exe` に置き換えてください。ブラウザ試験には専用ランナーを使います。開いている実験には接続しません。

## Where to look / ソース構成

| Path | Responsibility |
| --- | --- |
| `genesis/config.py`, `environment.py`, `events.py` | World parameters, local observations, actions and interventions |
| `genesis/learning.py`, `experiments.py` | Shared PPO policies, updates, checkpoint migration and comparisons |
| `genesis/genetics.py`, `research_store.py` | Genes, mutation, lineage and SQLite queries |
| `genesis/runtime.py` | Worker, command boundaries, snapshots, limits and journals |
| `genesis/cli.py`, `server.py`, `static/` | CLI, local HTTP API and Japanese browser UI |
| `tests/` | Simulation, migration, storage, CLI and browser regressions |

## Review checklist / レビューの観点

- Keep each pull request focused. Explain the observed problem, expected result and how to reproduce it. Add a regression test for fixes. State which checks ran and which were skipped.
- Keep observations local, policies separate from inheritance and rendering separate from training. Preserve the two-species design. Do not script survival strategies or silently rescue an extinct population.
- For behavior changes, list seeds, initial conditions, policy state, mode, interventions and equal budgets. Report negative results and extinctions. Distinguish world ticks from individual actions.
- For schema or observation changes, test old inputs and document migration without overwriting originals. Generate small test fixtures in temporary directories. Never add private worlds or trained weights.
- Review `git diff --cached --check` and `git diff --cached --stat`. Redact personal paths and secrets. Update both READMEs for changed commands and add a changelog entry for user-facing changes.
- Submit only work you can contribute under the [MIT license](LICENSE). Identify any third-party material, permissions and notices. The bundled fonts keep their own license.

変更の目的・再現手順・検証結果・未検証環境をPRに記載してください。研究結果にはシード、比較条件、失敗例、絶滅例も含めます。保存形式を変える場合は旧形式の読み込みと原本保護を確認してください。
