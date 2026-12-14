# Experiments / 実験の保存・移行

## Storage / 保存先

The server uses `artifacts/` relative to the launch directory by default. To keep experiments separate, use an empty folder per study.

```sh
python -m genesis.cli serve --directory artifacts/study-a
```

| File | Purpose / 用途 |
| --- | --- |
| `name.pt` and `name-xxxxxxxx.sqlite` | World, policies, optimizer and random state, plus the associated pedigree / 世界と対応する血統データ |
| `runs/` | Per-run JSONL journals and working SQLite databases / 実験履歴と作業用データベース |
| `policies/` | Separate policy snapshots / 方策単体 |
| `presets/`, `gene-presets/` | Settings and gene presets / 環境・遺伝子プリセット |

Pause, save with a unique name, stop the server, then back up the **whole directory**. Saving again with an existing name can replace that checkpoint. A world names its companion database internally. Keep both filenames intact. Loading or branching starts another journal. Use a new save name for the next branch. The live chart and recent exports use bounded history. Keep journals for full analysis and monitor disk usage.

初期保存先は起動フォルダの `artifacts/` です。一時停止して別名保存し、サーバー停止後にフォルダごとバックアップします。同名保存で既存データが置き換わる場合があります。世界と血統ファイルを改名せずに保管し、復元・分岐後も新しい名前で保存してください。全期間の分析には実験履歴を残します。長時間の記録ではディスク空き容量に注意してください。

## Upgrade from earlier versions / 旧版からの移行

1. Keep the old installation intact. Extract into a new folder. Install the dependencies as described in the [README](../README.md). Windows users with an already compatible environment can use the command below from the new folder. It does not install packages into the previous environment.
2. Copy trusted backups into a separate staging folder. Never convert files supplied by strangers. See [SECURITY.md](../SECURITY.md).
3. For a V0.1 or V0.2 world, use the conversion command below. Use a different, unused output ending in `.pt`. For V0.3 worlds, copy the complete directory and point the server at that copy. In **実験・保存管理** select the checkpoint and verify the world while paused.
4. Verify counts, settings and learning controls. Resume briefly, save under another name and reload it before retiring any previous environment.

```bat
start_existing_windows.bat "..\GENESIS-V0.3\.venv\Scripts\python.exe"
```

```sh
python -m genesis.cli convert staging/old.pt --output artifacts/imported.pt
```

The loader understands world schema versions 1–3. For older 204-input networks it appends zero weights for the extra inputs and expands matching optimizer state. This preserves initial responses to the old inputs. Missing historical pedigrees, interventions and observations cannot be reconstructed. Behavior can diverge after resuming.

旧環境に上書きせず、新しいフォルダに展開します。互換性のある既存Pythonは上記バッチで再利用できます。信頼できるバックアップのコピーだけを使い、旧世界は未使用の別名に変換します。V0.3形式は保存フォルダごとコピーして読み込めます。停止状態で設定・個体数を確認し、短時間の再開と別名保存・復元を試してください。旧方策の追加入力は重みゼロで始まり、元データにない過去の血統は復元できません。

## Comparing runs / 比較条件

Record the commit, dependency versions, hardware, seed, initial settings, policies, mutation mode, interventions and stop reason. A tick is one world update. Action counts depend on population and can rise even with PPO frozen. A budget is checked at block boundaries, so the final action count may exceed the requested threshold.

CLI evaluation creates new worlds using the saved configuration with each specified seed. It compares random actions, a freshly initialized network and saved policies without optimizing them. In the output, species index 0 means herbivores and 1 means predators. `species_reward` is the sum of rewards. `restricted_lifetime` includes the current ages of survivors at the end of the observation window. It is not a full lifetime estimate.

比較時はシード、初期条件、方策、変異設定、介入、終了理由、実行環境を記録します。世界の更新回数と全個体の行動数は異なります。上限は処理ブロック単位で確認するため、指定値を超える場合があります。評価の配列は草食型、捕食型の順です。報酬は累計で、生存時間には観測終了時の生存個体の年齢も含みます。短期試験や単一シードだけで優位性を判断しないでください。
