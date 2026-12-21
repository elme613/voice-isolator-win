# voice-isolator-win

Windows 環境で、**GPU 高負荷時でもマイクが途切れない・無音にならない** 48kHz フルバンド・リアルタイムノイズキャンセリングアプリ（Rust + ONNX Runtime CUDA Graph + WASAPI + Win32 システムトレイ）。

## 主な特徴
- **48kHz フルバンド高音質**: [`moonbox-dev/voice-isolator-realtime-ONNX`](https://huggingface.co/moonbox-dev/voice-isolator-realtime-ONNX)（Apache 2.0, `fp16/model.onnx`）をベースに、`Scan` アンロール・46入力 `Concat` 分割・`Range` 定数化（`unroll_scan.py`）で CUDA Graph に完全対応（元モデルとの最大誤差 `3.05e-05`）。
- **ゼロコピー 4 グラフ分離**: `2 lanes × ping-pong 2` に対し `gpu_graph_id=0..3` を分離し、`copy_mamba_from` も GPU 内 `cudaMemcpyAsync(D2D)` で高速化。
- **高優先度 CUDA Stream**: `cudaStreamCreateWithPriority` の最高優先度ストリーム（RTX 3090 で `priority=-5`）で推論を実行。
- **絶対に無音にしない安全設計**: オーディオパスは推論を一切待たず、共通サンプル番号（タイムスタンプ）付き固定長リングバッファで、遅れた区間は **同一時刻の `dry` 音声へ 30ms クロスフェード**（ヒステリシス付き）で滑らかに退避・復帰。
- **軽量 Win32 トレイ UI**: 緑（Wet 安定）/ 黄（フォールバック中）/ 灰（Bypass）/ 赤（エラー）アイコン、リアルタイムツールチップ、ON/Bypass 切替、WASAPI 入出力デバイス即切替（`%APPDATA%\voice-isolator-win\config.json` に保存）。

## 実測パフォーマンス（RTX 3090 / Ryzen 9 5950X, `block_frames=8` = 80ms 予算）
- **起動**: モデルロード **1.73s** + 4 グラフ捕捉 **0.85s**（計 **2.58s**）
- **定常 1 レーン**: **26.8〜27.0 ms**（`fb=0.0%`, `late=0`, `drop_in=0`）
- **定常 2 レーン（クロスフェード）**: **55.3〜55.4 ms**（`fb=0.0%`, `late=0`, `drop_in=0`）

> **注意**: `TensorrtExecutionProvider` の `trt_cuda_graph_enable="True"` は ORT 1.32.0 + TensorRT 10.16 環境で初回出力を固定リプレイして無音になる問題を確認済みのため、本アプリでは `CUDAExecutionProvider`（`use_tf32="0"`, `enable_cuda_graph="1"`）を採用しています。

## セットアップ
1. **モデル取得・変換（Python）**
   ```powershell
   uv venv .venv --python 3.12
   uv pip install --python .venv/Scripts/python.exe numpy "onnxruntime-gpu[cuda,cudnn]" huggingface-hub onnx sounddevice soundfile
   .venv\Scripts\python.exe -c "from huggingface_hub import hf_hub_download; hf_hub_download('moonbox-dev/voice-isolator-realtime-ONNX','fp16/model.onnx',local_dir='model'); hf_hub_download('moonbox-dev/voice-isolator-realtime-ONNX','fp16/pipeline.py',local_dir='model')"
   .venv\Scripts\python.exe unroll_scan.py 8
   ```
2. **Rust ネイティブ版ビルド**
   - 必要環境: `Rust (stable MSVC)` + `Visual Studio Build Tools 2022`（C++ ワークロード）
   ```powershell
   cargo test --manifest-path native/Cargo.toml
   cargo build --release --manifest-path native/Cargo.toml
   ```

## 使い方
```powershell
# デバイス名確認
.\native\target\release\voice-isolator-win.exe --list-devices

# システムトレイ常駐モード
.\native\target\release\voice-isolator-win.exe --in "AG06/AG03" --out "CABLE Input" --model model\unrolled\model_f8.onnx

# コンソールログ付きモード / dry 比較モード
.\native\target\release\voice-isolator-win.exe --cli --in "AG06/AG03" --out "INZONE Buds - Game" --model model\unrolled\model_f8.onnx
.\native\target\release\voice-isolator-win.exe --cli --dry-only --in "AG06/AG03" --out "INZONE Buds - Game"
```

## ファイル構成
- `native/` — Rust ネイティブ常駐アプリ
  - `src/main.rs` — エントリーポイント / ワーカースレッド / モード切替
  - `src/ort_engine.rs` — ONNX Runtime CUDA Graph エンジン（`gpu_graph_id=0..3` / D2D）
  - `src/cuda_stream.rs` — `cudart64_13.dll` 動的ロード & 高優先度 CUDA Stream
  - `src/fallback_bridge.rs` — タイムスタンプ付き固定長リングバッファ & 30ms フォールバック
  - `src/stft.rs` — `realfft` 2048pt Hann 窓 & `correction()`
  - `src/audio_wasapi.rs` — WASAPI 共有モード 48kHz & MMCSS `Pro Audio`
  - `src/tray_ui.rs` — Win32 システムトレイ UI
  - `src/config.rs` — 設定ファイル読み書き
- `unroll_scan.py` — `Scan` アンロール / 大規模 `Concat` 分割 / `Range` 定数化スクリプト
- `realtime_demo.py` — Python 試聴プロトタイプ（タイムスタンプ付き `DryFallbackBridge` 付き）
- `bench.py` / `bench_unrolled.py` / `bench_trt.py` — ベンチマークスクリプト
