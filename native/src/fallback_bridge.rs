//! Timestamped fixed-length ring buffer bridge between audio callback and GPU worker.
//!
//! - `dry` and `wet` share global sample indices (timestamps).
//! - Zero heap allocations in the real-time audio path.
//! - Smooth 30ms crossfade between time-aligned `dry[t]` and `wet[t]` with hysteresis.

use std::collections::VecDeque;
use std::sync::Mutex;

pub const SR: usize = 48_000;
pub const N_FFT: usize = 2_048;
pub const HOP: usize = 480;
#[allow(dead_code)]
pub const HALF: usize = N_FFT / 2;

#[derive(Debug, Clone, Copy, Default)]
pub struct BridgeStats {
    pub in_peak: f32,
    pub out_peak: f32,
    pub fallback_samples: u64,
    pub total_samples: u64,
    pub dropped_late_samples: u64,
    pub dropped_input_blocks: u64,
    pub wet_mix: f32,
    pub ahead_samples: usize,
    pub in_fallback: bool,
}

#[inline]
fn ring_write_f32(ring: &mut [f32], pos: i64, data: &[f32]) {
    if data.is_empty() || pos < 0 {
        return;
    }
    let rlen = ring.len();
    let n = data.len();
    let idx = (pos as usize) % rlen;
    let first = n.min(rlen - idx);
    ring[idx..idx + first].copy_from_slice(&data[..first]);
    let rem = n - first;
    if rem > 0 {
        ring[..rem].copy_from_slice(&data[first..]);
    }
}

#[inline]
fn ring_fill_bool(ring: &mut [bool], pos: i64, n: usize, val: bool) {
    if n == 0 || pos < 0 {
        return;
    }
    let rlen = ring.len();
    let idx = (pos as usize) % rlen;
    let first = n.min(rlen - idx);
    ring[idx..idx + first].fill(val);
    let rem = n - first;
    if rem > 0 {
        ring[..rem].fill(val);
    }
}

#[inline]
fn ring_read_f32(ring: &[f32], pos: i64, out: &mut [f32]) {
    let rlen = ring.len();
    let n = out.len();
    if n == 0 || pos < 0 {
        out.fill(0.0);
        return;
    }
    let idx = (pos as usize) % rlen;
    let first = n.min(rlen - idx);
    out[..first].copy_from_slice(&ring[idx..idx + first]);
    let rem = n - first;
    if rem > 0 {
        out[first..].copy_from_slice(&ring[..rem]);
    }
}

#[inline]
fn ring_all_true(ring: &[bool], pos: i64, n: usize) -> bool {
    if pos < 0 || n == 0 {
        return false;
    }
    let rlen = ring.len();
    let idx = (pos as usize) % rlen;
    let first = n.min(rlen - idx);
    if !ring[idx..idx + first].iter().all(|&v| v) {
        return false;
    }
    let rem = n - first;
    if rem > 0 {
        return ring[..rem].iter().all(|&v| v);
    }
    true
}

#[inline]
fn ring_contiguous_true(ring: &[bool], pos: i64, max_n: usize) -> usize {
    if pos < 0 || max_n == 0 {
        return 0;
    }
    let rlen = ring.len();
    let idx = (pos as usize) % rlen;
    let first = max_n.min(rlen - idx);
    if let Some(off) = ring[idx..idx + first].iter().position(|&v| !v) {
        return off;
    }
    let rem = max_n - first;
    if rem == 0 {
        return first;
    }
    if let Some(off) = ring[..rem].iter().position(|&v| !v) {
        return first + off;
    }
    max_n
}

pub struct InputBlock {
    pub start_sample: i64,
    pub samples: Vec<f32>,
}

struct SharedState {
    wet_ring: Vec<f32>,
    wet_valid: Vec<bool>,
    in_queue: VecDeque<InputBlock>,
    max_queue_blocks: usize,
    read_pos: i64,
    in_fallback: bool,
    prebuffering: bool,
    fallback_samples: u64,
    total_samples: u64,
    dropped_late_samples: u64,
    dropped_input_blocks: u64,
}

pub struct DryFallbackBridge {
    block_samples: usize,
    ring_len: usize,
    fade_samples: usize,
    resume_thresh: usize,

    // Capture-side state (single-producer)
    dry_ring: Vec<f32>,
    write_pos: i64,
    in_acc: Vec<f32>,
    in_acc_len: usize,
    in_acc_start: i64,

    // Render-side scratch buffers (zero alloc)
    dry_buf: Vec<f32>,
    wet_buf: Vec<f32>,
    wet_mix: f32,
    pub dry_mode: bool,

    // Peaks (updated from audio thread)
    in_peak: f32,
    out_peak: f32,

    shared: Mutex<SharedState>,
}

impl DryFallbackBridge {
    pub fn new(block_samples: usize, delay_samples: usize, fade_samples: usize) -> Self {
        // Reserve room for up to 4 blocks + STFT lookahead so runtime latency switching needs no realloc.
        let max_delay = delay_samples.max(N_FFT + HOP * 4 + block_samples * 4);
        let ring_len = max_delay + block_samples * 16;
        let fade_samples = fade_samples.max(1);
        let resume_thresh = (block_samples / 2).max(HOP);
        Self {
            block_samples,
            ring_len,
            fade_samples,
            resume_thresh,
            dry_ring: vec![0.0; ring_len],
            write_pos: 0,
            in_acc: vec![0.0; block_samples],
            in_acc_len: 0,
            in_acc_start: 0,
            dry_buf: vec![0.0; HOP],
            wet_buf: vec![0.0; HOP],
            wet_mix: 0.0,
            dry_mode: false,
            in_peak: 0.0,
            out_peak: 0.0,
            shared: Mutex::new(SharedState {
                wet_ring: vec![0.0; ring_len],
                wet_valid: vec![false; ring_len],
                in_queue: VecDeque::with_capacity(4),
                max_queue_blocks: 4,
                read_pos: -(delay_samples as i64),
                in_fallback: true,
                prebuffering: true,
                fallback_samples: 0,
                total_samples: 0,
                dropped_late_samples: 0,
                dropped_input_blocks: 0,
            }),
        }
    }

    /// Dynamically switch target delay (e.g., Normal ×3 / Low-latency ×2 / Ultra-low ×1)
    /// without reallocating buffers or reloading the ONNX model.
    pub fn set_delay_samples(&mut self, new_delay_samples: usize, buffer_blocks: usize) {
        let max_allowed = self.ring_len.saturating_sub(self.block_samples * 4);
        let target = new_delay_samples.min(max_allowed);
        self.resume_thresh = if buffer_blocks <= 2 {
            (self.block_samples / 2).max(HOP)
        } else {
            self.block_samples
        };
        let mut st = self.shared.lock().unwrap();
        st.read_pos = self.write_pos - target as i64;
        st.wet_valid.fill(false);
        st.in_fallback = true;
        st.prebuffering = true;
        st.dropped_late_samples = 0;
        st.dropped_input_blocks = 0;
    }

    /// Process one mono input chunk and write time-aligned output into `out`.
    pub fn process_block(&mut self, input: &[f32], out: &mut [f32]) {
        let n = input.len().min(out.len());
        if n == 0 {
            return;
        }
        if self.dry_buf.len() < n {
            self.dry_buf.resize(n, 0.0);
            self.wet_buf.resize(n, 0.0);
        }

        // Peak meter (input)
        for &s in &input[..n] {
            let a = s.abs();
            if a > self.in_peak {
                self.in_peak = a;
            }
        }

        // 1) Store input into timestamped dry ring
        ring_write_f32(&mut self.dry_ring, self.write_pos, &input[..n]);

        // 2) Accumulate fixed-size blocks for the GPU worker
        let mut rem = n;
        let mut off = 0usize;
        while rem > 0 {
            let space = self.block_samples - self.in_acc_len;
            let take = rem.min(space);
            if self.in_acc_len == 0 {
                self.in_acc_start = self.write_pos + off as i64;
            }
            self.in_acc[self.in_acc_len..self.in_acc_len + take]
                .copy_from_slice(&input[off..off + take]);
            self.in_acc_len += take;
            off += take;
            rem -= take;
            if self.in_acc_len == self.block_samples {
                let block = InputBlock {
                    start_sample: self.in_acc_start,
                    samples: self.in_acc.clone(),
                };
                if let Ok(mut st) = self.shared.lock() {
                    if st.in_queue.len() >= st.max_queue_blocks {
                        st.in_queue.pop_front();
                        st.dropped_input_blocks += 1;
                    }
                    st.in_queue.push_back(block);
                }
                self.in_acc_len = 0;
            }
        }
        self.write_pos += n as i64;

        // 3) Read delay-aligned dry[rpos..rpos+n]
        let (rpos, use_wet) = {
            let mut st = self.shared.lock().unwrap();
            let rpos = st.read_pos;
            let dry = &mut self.dry_buf[..n];
            if rpos + n as i64 <= 0 {
                dry.fill(0.0);
            } else if rpos < 0 {
                let z = (-rpos) as usize;
                dry[..z].fill(0.0);
                ring_read_f32(&self.dry_ring, 0, &mut dry[z..]);
            } else {
                ring_read_f32(&self.dry_ring, rpos, dry);
            }

            if self.dry_mode {
                st.read_pos += n as i64;
                (rpos, false)
            } else {
                let has_now = ring_all_true(&st.wet_valid, rpos, n);
                if st.prebuffering {
                    if ring_all_true(&st.wet_valid, rpos, self.resume_thresh) {
                        st.prebuffering = false;
                        st.in_fallback = false;
                    }
                } else if st.in_fallback {
                    if ring_all_true(&st.wet_valid, rpos, self.resume_thresh) {
                        st.in_fallback = false;
                    }
                } else if !has_now {
                    st.in_fallback = true;
                }

                let use_wet = (!st.prebuffering) && (!st.in_fallback) && has_now;
                if use_wet {
                    ring_read_f32(&st.wet_ring, rpos, &mut self.wet_buf[..n]);
                    ring_fill_bool(&mut st.wet_valid, rpos, n, false);
                } else {
                    if rpos >= 0 {
                        ring_fill_bool(&mut st.wet_valid, rpos, n, false);
                    } else if rpos + n as i64 > 0 {
                        ring_fill_bool(&mut st.wet_valid, 0, (rpos + n as i64) as usize, false);
                    }
                    st.fallback_samples += n as u64;
                }
                st.total_samples += n as u64;
                st.read_pos += n as i64;
                (rpos, use_wet)
            }
        };
        let _ = rpos;

        if self.dry_mode {
            out[..n].copy_from_slice(&self.dry_buf[..n]);
            for &s in &out[..n] {
                let a = s.abs();
                if a > self.out_peak {
                    self.out_peak = a;
                }
            }
            return;
        }

        // 4) Smooth 30ms crossfade between time-aligned dry[t] and wet[t]
        let target = if use_wet { 1.0_f32 } else { 0.0_f32 };
        let mut mix = self.wet_mix;
        let step = 1.0_f32 / self.fade_samples as f32;
        if (mix - target).abs() < 1e-6 {
            if use_wet {
                out[..n].copy_from_slice(&self.wet_buf[..n]);
            } else {
                out[..n].copy_from_slice(&self.dry_buf[..n]);
            }
        } else if use_wet {
            for i in 0..n {
                mix = (mix + step).min(1.0);
                out[i] = self.dry_buf[i] * (1.0 - mix) + self.wet_buf[i] * mix;
            }
            self.wet_mix = mix;
        } else {
            for i in 0..n {
                mix = (mix - step).max(0.0);
                out[i] = self.dry_buf[i] * (1.0 - mix) + self.dry_buf[i] * mix;
            }
            self.wet_mix = mix;
        }

        for &s in &out[..n] {
            let a = s.abs();
            if a > self.out_peak {
                self.out_peak = a;
            }
        }
    }

    pub fn pop_input_block(&self) -> Option<InputBlock> {
        self.shared.lock().ok()?.in_queue.pop_front()
    }

    /// Write wet samples at their exact global output timestamp `out_start`.
    pub fn push_wet(&self, mut out_start: i64, mut samples: &[f32]) {
        if samples.is_empty() {
            return;
        }
        let mut st = match self.shared.lock() {
            Ok(g) => g,
            Err(_) => return,
        };
        let rpos = st.read_pos;
        let end = out_start + samples.len() as i64;
        if end <= rpos {
            st.dropped_late_samples += samples.len() as u64;
            return;
        }
        if out_start < rpos {
            let skip = (rpos - out_start) as usize;
            st.dropped_late_samples += skip as u64;
            samples = &samples[skip..];
            out_start = rpos;
        }
        let max_ahead = (self.ring_len - self.block_samples) as i64;
        if out_start - rpos >= max_ahead {
            st.dropped_late_samples += samples.len() as u64;
            return;
        }
        if out_start + samples.len() as i64 - rpos > max_ahead {
            let keep = (max_ahead - (out_start - rpos)) as usize;
            samples = &samples[..keep];
        }
        ring_write_f32(&mut st.wet_ring, out_start, samples);
        ring_fill_bool(&mut st.wet_valid, out_start, samples.len(), true);
    }

    /// Lightweight snapshot of current buffer headroom (samples) and fallback flag.
    pub fn peek_ahead(&self) -> (usize, bool) {
        let st = self.shared.lock().unwrap();
        let ahead = ring_contiguous_true(&st.wet_valid, st.read_pos, self.block_samples * 8);
        (ahead, st.in_fallback)
    }

    pub fn take_stats(&mut self) -> BridgeStats {
        let mut st = self.shared.lock().unwrap();
        let ahead = ring_contiguous_true(&st.wet_valid, st.read_pos, self.block_samples * 8);
        let stats = BridgeStats {
            in_peak: self.in_peak,
            out_peak: self.out_peak,
            fallback_samples: st.fallback_samples,
            total_samples: st.total_samples,
            dropped_late_samples: st.dropped_late_samples,
            dropped_input_blocks: st.dropped_input_blocks,
            wet_mix: self.wet_mix,
            ahead_samples: ahead,
            in_fallback: st.in_fallback,
        };
        self.in_peak = 0.0;
        self.out_peak = 0.0;
        st.fallback_samples = 0;
        st.total_samples = 0;
        st.dropped_late_samples = 0;
        st.dropped_input_blocks = 0;
        stats
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn timestamp_alignment_and_recovery() {
        let bs = 8 * HOP;
        let delay = N_FFT + HOP * 2 + bs * 3;
        let mut br = DryFallbackBridge::new(bs, delay, HOP * 3);
        let mut out = vec![0.0_f32; HOP];
        let mut saw_dry = false;
        let mut saw_wet = false;
        let mut saw_mid = false;

        for i in 0..120usize {
            let t0 = i * HOP;
            let x: Vec<f32> = (t0..t0 + HOP).map(|t| (t as f32) / 100_000.0).collect();
            let rpos_before = br.shared.lock().unwrap().read_pos;
            if i % 8 == 0 && !(25_000..36_000).contains(&t0) {
                let w: Vec<f32> = (t0..t0 + bs)
                    .map(|t| 2.0 * (t as f32) / 100_000.0)
                    .collect();
                br.push_wet(t0 as i64, &w);
            }
            br.process_block(&x, &mut out);
            for (k, &y) in out.iter().enumerate() {
                let t = rpos_before + k as i64;
                if t >= 100 {
                    let dry = t as f32 / 100_000.0;
                    let ratio = y / dry;
                    assert!((0.999..=2.001).contains(&ratio), "ratio={ratio} at t={t}");
                    if ratio <= 1.01 {
                        saw_dry = true;
                    } else if ratio >= 1.99 {
                        saw_wet = true;
                    } else {
                        saw_mid = true;
                    }
                }
            }
        }
        assert!(saw_dry && saw_wet && saw_mid);
    }
}
