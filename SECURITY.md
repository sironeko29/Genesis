# Security policy / セキュリティ方針

## Report privately

If available, use GitHub's **Report a vulnerability** on the [Security tab](https://github.com/sironeko29/GENESIS/security) to contact maintainers privately. If the option is unavailable, open a public issue requesting a private contact channel **without any vulnerability details**. Wait for a private channel before sending technical information. Do not attach live credentials, private logs or executable checkpoints.

In private, include the affected revision, OS, Python and PyTorch versions, impact and minimal reproduction steps using synthetic data. Focus reports on the latest code on the default branch. There is no guaranteed response time or backport schedule.

脆弱性はGitHubの非公開報告機能が利用できる場合、そちらからお知らせください。利用できないときは公開Issueで非公開の連絡手段だけを問い合わせてください。詳細、実証コード、鍵、実験データは公開しないでください。

## Trust boundary

- GENESIS is a single-user local application. The Flask server has no authentication. Anyone who can reach it may read experiment data and change the world. Keep the default loopback address. Avoid public port forwarding, shared hosts and tunnels.
- **A full world is executable input.** Loading, branching, converting, resuming or evaluating a world invokes PyTorch with `weights_only=False` to restore Python state. A malicious pickle can run arbitrary code with your privileges. Conversion is not a sanitizer. Use only files you created or independently trust, including the paired SQLite database.
- Separate policy import uses `weights_only=True`. Still treat policies, presets and experiment folders as trusted local inputs. Keep dependencies patched and backups offline. Do not run untrusted pull request code alongside private worlds.
- Logs, screenshots and exports may contain user-defined names, paths or other sensitive context. Inspect them before sharing. A Git ignore rule does not remove already tracked files or history.

ローカル専用で認証はありません。外部にポートを公開しないでください。世界の読み込み・分岐・変換・再開・評価では任意のコードが実行される恐れがあります。出所不明の保存世界や方策は使わず、作業前に実験フォルダをバックアップしてください。
