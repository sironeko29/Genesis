# Changelog

The version headings describe development snapshots. They do not imply GitHub releases.

## Unreleased — open-source preparation

- Added English and Japanese setup guides, experiment notes, contribution and security policies, licensing notices and a roadmap.
- Added GitHub Actions checks for Linux and Windows, Chromium checks on Linux, dependency update configuration and issue and pull request templates.
- Replaced private saved test worlds with generated fixtures. Browser checks now use an isolated local server. Excluded historical experiment files, model binaries, personal settings and audit workspaces.
- Declared package assets and license files, specified PyTorch 2.6 or later within 2.x and updated Windows startup checks.
- Fixed accidental input replacement during checkpoint conversion and resumed training. Both require a distinct output ending in `.pt`. New CLI reports and parent references record filenames instead of absolute source paths. Evaluation rejects nonpositive tick counts.

## 0.3.1

- Reworked five Japanese views for observation, analysis, settings, genetics and experiment management. Improved field controls, graph readability, focus and responsive layout.

## 0.3

- Added heritable traits, mutation modes, configurable physical costs, lineage research, gene editing previews and expanded policy observations.

## 0.2

- Added interventions, per-species learning controls, configurable limits, experiment journals, branching and analysis tools.

## 0.1

- Introduced the CPU-based two-species simulator, shared PPO policies, local browser observation and checkpoints.
