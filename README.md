# voice-isolator-win

Windows 向け **48kHz フルバンド・リアルタイム AI ノイズ除去アプリ**（Rust + ONNX Runtime CUDA Graph + WASAPI + egui + Win32 システムトレイ）。  
GPU 高負荷時でもマイクが途切れない・無音にならない設計と、低 VRAM（約 **1.3 GB**）を両立しています。

## クイックスタート（インストーラー版）
Python や Rust のインストールは不要です（管理者権限も不要）。

1. [Releases](https://github.com/elme613/voice-isolator-win/releases/latest) から `VoiceIsolator-Setup-*.exe` をダウンロードして実行
2. インストール時に必要に応じて **「Windows 起動時に自動起動（トレイ格納）」** を選択
3. 起動後、左上の「オーディオデバイス」で入力マイクと出力先（Discord 等へ渡す場合は `CABLE Input`）を選択
4. 終了するときはタスクバー右下のトレイアイコンを右クリック → **「完全終了」**（ウィンドウの `×` ボタンはトレイ格納）

### 動作環境
- Windows 10 / 11 (64bit)
- NVIDIA GPU（RTX 系推奨 / **CUDA 13 対応の最新ドライバ推奨**）
- 初回起動時は GPU 最適化（CUDA Graph 準備・カーネル生成）のため、環境によっては数十秒かかる場合があります
- 起動・障害時のログ保存先
  - 起動ログ：`%APPDATA%\voice-isolator-win\startup.log`
  - クラッシュレポート／実行時エラーログ：`%APPDATA%\voice-isolator-win\crashes\`（`crash-*.log` / `errors.log`）
- Discord 等へ処理後のマイク音声を渡す場合は [VB-CABLE（VB-Audio Virtual Cable）](https://www.vb-cable.com) が必要です（インストーラーに標準版を未改変で同梱しており、未導入時のみ選択式で導入できます）。
  - **VB-CABLE is a donationware, all participations are welcome!**（[www.vb-cable.com](https://www.vb-cable.com) / 詳細は [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)）

## 主な特徴
- **48kHz フルバンド高音質**: [`moonbox-dev/voice-isolator-realtime-ONNX`](https://huggingface.co/moonbox-dev/voice-isolator-realtime-ONNX)（Apache 2.0, `fp16/model.onnx`）をベースに、`Scan` アンロール・46 入力 `Concat` 分割・`Range` 定数化（`unroll_scan.py`）で CUDA Graph に完全対応。
- **低 VRAM・高速推論**: Native fp16 KV キャッシュ（`model_f8_kv16_native.onnx`）＋ In-place KV バインド＋ **1 レーン構成**（`crossfade_frames=0`）＋高優先度 CUDA Stream（`cudaStreamCreateWithPriority`）で高速実行。
- **無音・音切れ・クロックズレ対策**:
  - オーディオパスは推論を一切待たず、タイムスタンプ付きリングバッファで遅れた区間は **同一時刻の `dry` 音声へ 30ms クロスフェード**（ヒステリシス付き）で滑らかに退避・復帰
  - 仮想ケーブル出力側のバッファ余裕拡大（50ms）＋線形補間によるソフトなクロックドリフト補正＋クリッピング防止
- **コンプレッサー & ノイズゲート**:
  - AI 入力段に **ソフトニー・コンプレッサー**（ゲイン `-18〜+18 dB` を内包、しきい値 `-40〜-3 dB`、圧縮比 `1.5:1〜10.0:1`、リアルタイム GR メーター付き）と **簡易ノイズゲート** を搭載
- **Windows 11 Fluent Dark UI & カスタムアイコン**:
  - 横長 2 カラム固定サイズ（高さ自動フィット）・DWM ダークタイトルバー・`Segoe UI` + `Yu Gothic UI`
  - `.exe`・タスクバー・エクスプローラー・インストーラーで統一したマルチサイズ波形アイコン（`icon.ico`）
  - **左カラム**: オーディオデバイス（入出力／モニター出力）・レベルメーター・コンプレッサー（ゲイン内包）／簡易ノイズゲート
  - **右カラム**: 遅延モード切替（`低遅延 223ms` / `標準 303ms` / `安定 383ms`）・リアルタイム指標・推論時間／バッファ余裕グラフ・リセット可視化
  - **フッター**: 更新ステータス、**「自動更新（1時間毎）」**（既定 ON）、**「Windows 起動時に自動起動（トレイ格納）」**
  - システムトレイアイコンで状態色を常時表示（緑: 稼働中 / 黄: フォールバック / 灰: バイパス / 青: 読込中 / 赤: エラー）
- **自動更新（`exe` のみ高速差し替え）**:
  - 起動時および **1 時間ごと** に GitHub Releases をチェックし、自動更新が ON なら `voice-isolator-win.exe`（約 6.6 MB）だけを自動ダウンロード・差し替え・再起動（`runtime/`・`model/` は維持）
  - 自動更新を OFF にすると、上部バナーから手動更新できます
- **クラッシュレポート & エラーログ**:
  - パニック／致命的エラー発生時にバックトレース・`config.json`・直近エラーログを含む `crash-YYYYMMDD-HHMMSS.log` を自動保存し、ダイアログで保存先を通知（最新 20 件保持）

## 実測パフォーマンス（RTX 3090 / Ryzen 9 5950X, `block_frames=8` = 80ms 予算）
| 項目 | 実測値 |
| --- | --- |
| VRAM 使用量（アプリ全体） | **1,327.5 MB**（`model_f8_kv16_native.onnx` + 1 レーン） |
| 推論時間（GPU 100% ゲーム負荷時） | **36.9〜39.5 ms** |
| 安定性（`標準 303ms` / `buffer_blocks=3`） | `fb=0.0%`, `late=0`, `drop_in=0`（余裕約 141〜151 ms） |
| モデル精度（元モデル比） | `SNR = 69.75 dB`（`mean_abs = 3.42e-06`） |

## 遅延モード（`buffer_blocks`）
- **低遅延 (`223ms` / `b=2`)**: レスポンス重視（軽い負荷環境向け）
- **標準 (`303ms` / `b=3`)**: 既定値。ゲーム等 GPU 高負荷時でも安定動作
- **安定 (`383ms` / `b=4`)**: 極端な高負荷や音切れを徹底的に避けたい場合向け

設定ファイルは `%APPDATA%\voice-isolator-win\config.json` に自動保存されます。

## 開発・ビルド手順
必要環境: `Rust (stable MSVC)` + `Visual Studio Build Tools 2022`（C++ ワークロード）  
インストーラー作成時は加えて `Inno Setup 6`（`winget install JRSoftware.InnoSetup`）

```powershell
# テスト & リリースビルド
cargo test --manifest-path native/Cargo.toml
cargo build --release --manifest-path native/Cargo.toml

# 配布用スタンドアロンフォルダ組み立て (dist/VoiceIsolator/)
.\pack_dist.ps1

# インストーラー作成 (dist/installer/VoiceIsolator-Setup-*.exe)
& "$env:LOCALAPPDATA\Programs\Inno Setup 6\ISCC.exe" installer\VoiceIsolator.iss
```

### CLI オプション
```powershell
# デバイス名確認
.\native\target\release\voice-isolator-win.exe --list-devices

# デバイス・モデルを指定して起動
.\native\target\release\voice-isolator-win.exe --in "AG06/AG03" --out "CABLE Input" --model model\unrolled\model_f8_kv16_native.onnx

# コンソールログ付き / dry 比較モード / トレイ最小化起動
.\native\target\release\voice-isolator-win.exe --cli --in "AG06/AG03" --out "CABLE Input"
.\native\target\release\voice-isolator-win.exe --cli --dry-only --in "AG06/AG03" --out "CABLE Input"
.\native\target\release\voice-isolator-win.exe --minimized
```

## ファイル構成
- `native/` — Rust ネイティブアプリ
  - `build.rs` — Windows `.exe` アイコン・バージョンリソース埋め込み（`winresource`）
  - `assets/icon.ico` / `icon.rgba` — アプリアイコン
  - `src/main.rs` — エントリーポイント / ワーカースレッド / 自動更新ループ / 単一インスタンス制御
  - `src/app_ui.rs` — Windows 11 Fluent Dark `egui` コントロールパネル
  - `src/tray_ui.rs` — Win32 システムトレイ UI
  - `src/ort_engine.rs` — ONNX Runtime CUDA Graph エンジン（In-place KV / fp16 KV 自動判定 / 1・2 レーン対応）
  - `src/cuda_stream.rs` — `cudart64_13.dll` 動的ロード & 高優先度 CUDA Stream
  - `src/fallback_bridge.rs` — タイムスタンプ付き固定長リングバッファ & 30ms フォールバック
  - `src/audio_wasapi.rs` — WASAPI 共有モード 48kHz / MMCSS `Pro Audio` / クロックドリフト補正 / ゲイン・コンプレッサー・ゲート
  - `src/stft.rs` — `realfft` 2048pt Hann 窓 & `correction()`
  - `src/config.rs` — 設定ファイル読み書き & 自動起動レジストリ管理
  - `src/updater.rs` — GitHub Releases ベースの `exe` 単体自動アップデーター
  - `src/crash_report.rs` — クラッシュレポート & 実行時エラーログ
- `installer/VoiceIsolator.iss` — Inno Setup 6 インストーラー定義
- `pack_dist.ps1` — スタンドアロン配布フォルダ作成スクリプト（exe + DLL + モデル）
- `unroll_scan.py` — `Scan` アンロール / 大規模 `Concat` 分割 / `Range` 定数化スクリプト
