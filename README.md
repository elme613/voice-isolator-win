# voice-isolator-win

Windows 向け **48kHz フルバンド・リアルタイム AI ノイズ除去アプリ**（Rust + ONNX Runtime CUDA Graph + WASAPI + egui + Win32 システムトレイ）。  
GPU 高負荷時でもマイクが途切れない・無音にならない設計と、低 VRAM（約 **1.3 GB**）を両立しています。

## クイックスタート（配布版）
Python や Rust のインストールは不要です。

1. [Releases](https://github.com/elme613/voice-isolator-win/releases/latest) から `VoiceIsolator-win-x64.zip` をダウンロードして解凍
2. `VoiceIsolator\voice-isolator-win.exe` を起動
3. 左上の「オーディオデバイス」で入力マイクと出力先（Discord 等へ渡す場合は `CABLE Input`）を選択
4. 終了するときはタスクバー右下のトレイアイコンを右クリック → **「完全終了」**（ウィンドウの `×` ボタンはトレイ格納）

### 動作環境
- Windows 10 / 11 (64bit)
- NVIDIA GPU（RTX 系推奨 / **CUDA 13 対応の最新ドライバ推奨**）
- 初回起動時は GPU 最適化（CUDA Graph 準備・カーネル生成）のため、環境によっては数十秒かかる場合があります
- 起動に失敗・停止する場合は `%APPDATA%\voice-isolator-win\startup.log` に起動ログが出力されます
- Discord 等へ処理後のマイク音声を渡す場合は [VB-Audio Virtual Cable](https://vb-audio.com/Cable/) などの仮想マイクドライバを別途インストールしてください

## 主な特徴
- **48kHz フルバンド高音質**: [`moonbox-dev/voice-isolator-realtime-ONNX`](https://huggingface.co/moonbox-dev/voice-isolator-realtime-ONNX)（Apache 2.0, `fp16/model.onnx`）をベースに、`Scan` アンロール・46 入力 `Concat` 分割・`Range` 定数化（`unroll_scan.py`）で CUDA Graph に完全対応。
- **低 VRAM・高速推論**: Native fp16 KV キャッシュ（`model_f8_kv16_native.onnx`）＋ In-place KV バインド＋ **1 レーン構成**（`crossfade_frames=0`）＋高優先度 CUDA Stream（`cudaStreamCreateWithPriority`）で高速実行。
- **無音・音切れ・クロックズレ対策**:
  - オーディオパスは推論を一切待たず、タイムスタンプ付きリングバッファで遅れた区間は **同一時刻の `dry` 音声へ 30ms クロスフェード**（ヒステリシス付き）で滑らかに退避・復帰
  - 仮想ケーブル出力側のバッファ余裕拡大（50ms）＋線形補間によるソフトなクロックドリフト補正＋クリッピング防止
- **Windows 11 Fluent Dark UI**:
  - 横長 2 カラム固定サイズ（高さ自動フィット）・DWM ダークタイトルバー・`Segoe UI` + `Yu Gothic UI`
  - **左カラム**: オーディオデバイス（入出力／モニター出力）・レベルメーター・入力ゲイン／簡易ノイズゲート
  - **右カラム**: 遅延モード切替（`低遅延 223ms` / `標準 303ms` / `安定 383ms`）・リアルタイム指標・推論時間／バッファ余裕グラフ・リセット可視化
  - 右下に **「Windows 起動時に自動起動（トレイ格納）」** チェックボックス、システムトレイアイコンで状態色を常時表示（緑: 稼働中 / 黄: フォールバック / 灰: バイパス / 青: 読込中 / 赤: エラー）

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

```powershell
# テスト & リリースビルド
cargo test --manifest-path native/Cargo.toml
cargo build --release --manifest-path native/Cargo.toml

# 配布用スタンドアロンフォルダ組み立て (dist/VoiceIsolator/)
.\pack_dist.ps1
```

### CLI オプション
```powershell
# デバイス名確認
.\native\target\release\voice-isolator-win.exe --list-devices

# デバイス・モデルを指定して起動
.\native\target\release\voice-isolator-win.exe --in "AG06/AG03" --out "CABLE Input" --model model\unrolled\model_f8_kv16_native.onnx

# コンソールログ付き / dry 比較モード
.\native\target\release\voice-isolator-win.exe --cli --in "AG06/AG03" --out "CABLE Input"
.\native\target\release\voice-isolator-win.exe --cli --dry-only --in "AG06/AG03" --out "CABLE Input"
```

## ファイル構成
- `native/` — Rust ネイティブアプリ
  - `src/main.rs` — エントリーポイント / ワーカースレッド / 単一インスタンス制御
  - `src/app_ui.rs` — Windows 11 Fluent Dark `egui` コントロールパネル
  - `src/tray_ui.rs` — Win32 システムトレイ UI
  - `src/ort_engine.rs` — ONNX Runtime CUDA Graph エンジン（In-place KV / fp16 KV 自動判定 / 1・2 レーン対応）
  - `src/cuda_stream.rs` — `cudart64_13.dll` 動的ロード & 高優先度 CUDA Stream
  - `src/fallback_bridge.rs` — タイムスタンプ付き固定長リングバッファ & 30ms フォールバック
  - `src/audio_wasapi.rs` — WASAPI 共有モード 48kHz & MMCSS `Pro Audio` & クロックドリフト補正
  - `src/stft.rs` — `realfft` 2048pt Hann 窓 & `correction()`
  - `src/config.rs` — 設定ファイル読み書き & 自動起動レジストリ管理
- `pack_dist.ps1` — スタンドアロン配布フォルダ作成スクリプト（exe + DLL + モデル）
- `unroll_scan.py` — `Scan` アンロール / 大規模 `Concat` 分割 / `Range` 定数化スクリプト
- `realtime_demo.py` / `bench*.py` — Python プロトタイプ & ベンチマークスクリプト
