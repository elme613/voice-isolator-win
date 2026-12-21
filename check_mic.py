"""Check which input device is receiving your voice, then play back 2s through device 9."""

import numpy as np
import sounddevice as sd

SR = 48000
CANDIDATES = [1, 2, 3, 5, 7]

print("=== 入力デバイス確認（各 1.5 秒。喋りながら実行してください） ===")
best_idx, best_db, best_audio = None, -120.0, None
for idx in CANDIDATES:
    try:
        info = sd.query_devices(idx)
        rec = sd.rec(int(SR * 1.5), samplerate=SR, channels=1, device=idx, dtype="float32")
        sd.wait()
        pk = float(np.max(np.abs(rec)))
        db = 20.0 * np.log10(max(pk, 1e-6))
        print(f"  [{idx}] {info['name']}: peak={db:5.1f} dB")
        if db > best_db:
            best_db, best_idx, best_audio = db, idx, rec[:, 0]
    except Exception as e:
        print(f"  [{idx}] ERR: {e}")

print(f"\n一番大きかった入力: [{best_idx}] ({best_db:.1f} dB)")
if best_audio is not None and best_db > -45.0:
    print("その音声を device=9 (INZONE Buds - Game) で再生します...")
    sd.play(best_audio, SR, device=9)
    sd.wait()
    print("再生完了")
else:
    print("※ どのマイクからも十分な音量が検出されませんでした。")
