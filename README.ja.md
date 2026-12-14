# GENESIS

[English](README.md) · [開発参加](CONTRIBUTING.md) · [ロードマップ](ROADMAP.md) · [セキュリティ](SECURITY.md)

GENESISは、草食型と捕食型の行動学習と身体の進化を観察できる人工生命シミュレーターです。たとえば学習済みの方策を固定したまま移動速度を変え、消費エネルギーや子孫数がどう変わるかを調べられます。

![草食型108体と捕食型92体の実験を一時停止し、選択個体の状態と行動履歴を表示した画面](docs/observation.png)

画像は過去の実験例です。新規起動時は草食型80体・捕食型20体の停止状態で、再開時は強化学習のみ、突然変異は完全OFFです。UIは日本語です。過去の実験データや学習済みモデルは同梱していません。

## 起動

64ビット版Python 3.11または3.12とブラウザを推奨します。Python 3.11以上と対応するPyTorchが必要です。GPUやAPIキーは不要です。初回に不足するパッケージを取得する際はインターネット接続が必要です。

ソースZIPを展開するか、以下のコマンドで取得します。以降は `pyproject.toml` があるフォルダで操作してください。

```sh
git clone https://github.com/sironeko29/GENESIS.git
cd GENESIS
```

**Windows 11** では `start_windows.bat` を実行します。既存の `.venv` を優先し、必要な場合は `py` ランチャーで作成します。既存の別環境を使う場合は [更新手順](docs/experiments.md) を参照してください。PowerShellで個別に実行する場合は以下を使います。

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install "torch>=2.6,<3" --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe -m pip install -e .
.\.venv\Scripts\python.exe -m genesis.cli serve
```

**Linux** では仮想環境を有効化してからインストールします。

```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install "torch>=2.6,<3" --index-url https://download.pytorch.org/whl/cpu
python -m pip install -e .
python -m genesis.cli serve
```

ブラウザで [http://127.0.0.1:3000](http://127.0.0.1:3000) を開いてください。認証機能のないローカル用サーバーです。**自分で作成したものなど、信頼できる保存世界だけを読み込んでください。** 世界ファイルはPythonのpickleを含み、読み込み時にコードが実行され得ます。[安全な利用と報告方法](SECURITY.md)

## 最初の実験

1. **観戦・介入** で個体をクリックします。「表示設定」から視界・経路・拡大時の追跡を選択できます。範囲はドラッグで指定します。
2. **実験を再開** で世界が進みます。tickは世界が更新された回数、累計個体行動は全個体の行動回数の合計です。「一時停止」で世界全体を止めます。
3. **種族別の分析** で個体数や報酬の推移を比較します。**環境・報酬設定** では現在の世界に適用できる項目と、新規実験が必要な項目を区別しています。
4. **遺伝子研究室** の「実験・変異設定」で実験モードCと手動変異を選び、プレビューして適用します。個体の指定値編集で `{"speed":1.2}` を入力し、変化を確認してから適用できます。子孫に継承するか、一時補正にするかを選べます。
5. **実験・保存管理** で上限設定、保存、復元、分岐、CSV・JSON出力ができます。終了時は一時停止して世界を保存し、コンソールでCtrl+Cを押してください。

PyTorchのPPOで種族ごとに方策を共有します。比較用の未学習グループは固定です。行動は前進・左旋回・右旋回・食事・攻撃・休息・繁殖の7種類です。観測は局所情報と自身の状態を合わせて226要素です。11種類の遺伝子が身体能力に作用します。単独繁殖時に親の遺伝子を複製し、設定に応じて突然変異が起きます。ニューラルネットワークの学習は遺伝と独立しています。

| 実験モード | PPO更新 | 新しい突然変異 |
| --- | --- | --- |
| A 強化学習のみ | 種族別設定に従う | 停止 |
| B 進化のみ | 固定 | 変異設定に従う |
| C 両方 | 種族別設定に従う | 変異設定に従う |
| D 観察 | 固定 | 停止 |

世界が動いている間は全モードで生死と繁殖が続きます。突然変異を止めても既存の遺伝子は維持されます。絶滅は起こり得ます。種族の自動復活や追跡・逃走の戦略を組み込んでいません。

## コマンドで試す

上記の仮想環境で実行します。Windowsで環境を有効化していない場合は、以下の `python` を `.\.venv\Scripts\python.exe` に置き換えてください。

```sh
python -m genesis.cli train --ticks 32 --seed 42 --population 100 --output artifacts/demo.pt
python -m genesis.cli evaluate artifacts/demo.pt --ticks 32 --seeds 101 202 303 --output artifacts/comparison
python -m genesis.cli train --resume artifacts/demo.pt --ticks 16 --output artifacts/continued.pt
```

評価では各シードの新しい世界でランダム行動・未学習ネットワーク・保存方策を比べます。短い実行は動作確認用です。生存能力の改善や進化の優位性は断定できません。

保存先は毎回別名を使い、世界の `.pt` と対応する血統の `.sqlite` を一緒に保管してください。ファイル名の本体には日本語・英数字・ハイフン・下線を使えます。[保存・移行と実験の注意点](docs/experiments.md)

## 開発参加とライセンス

```sh
python -m pip install -e ".[test]"
python -m pytest -q
```

テストデータはその場で生成します。[開発参加ガイド](CONTRIBUTING.md) にブラウザ試験とソース構成を、[変更履歴](CHANGELOG.md) に実装済み機能と公開準備中の変更を記載しています。

GENESISの独自コードには [MITライセンス](LICENSE) を適用します。同梱の日本語フォントはSIL OFL 1.1です。UI監査にはDamir Sokolovsky氏の [unslop](https://github.com/heydamir/unslop)（CC BY 4.0）を使用しました。[第三者クレジット](THIRD_PARTY_NOTICES.md)
