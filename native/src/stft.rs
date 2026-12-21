//! 48kHz STFT / ISTFT + VoiceIsolatorNetwork::correction matching pipeline.py exactly.

use realfft::{ComplexToReal, RealFftPlanner, RealToComplex};
use rustfft::num_complex::Complex32;
use std::f32::consts::PI;
use std::sync::Arc;

pub const N_FFT: usize = 2_048;
pub const HOP: usize = 480;
pub const HALF: usize = N_FFT / 2;
pub const BINS: usize = HALF + 1; // 1025
pub const CORRECTION_BOUND: f32 = 0.5;

pub struct StftProcessor {
    window: [f32; N_FFT],
    w2: [f32; N_FFT],
    r2c: Arc<dyn RealToComplex<f32>>,
    c2r: Arc<dyn ComplexToReal<f32>>,
    time_buf: Vec<f32>,
    spec_buf: Vec<Complex32>,
    inv_buf: Vec<f32>,
}

impl StftProcessor {
    pub fn new() -> Self {
        let mut planner = RealFftPlanner::<f32>::new();
        let r2c = planner.plan_fft_forward(N_FFT);
        let c2r = planner.plan_fft_inverse(N_FFT);

        let mut window = [0.0_f32; N_FFT];
        let mut w2 = [0.0_f32; N_FFT];
        for i in 0..N_FFT {
            let w = 0.5 - 0.5 * (2.0 * PI * i as f32 / N_FFT as f32).cos();
            window[i] = w;
            w2[i] = w * w;
        }

        Self {
            window,
            w2,
            r2c,
            c2r,
            time_buf: vec![0.0; N_FFT],
            spec_buf: vec![Complex32::new(0.0, 0.0); BINS],
            inv_buf: vec![0.0; N_FFT],
        }
    }

    pub fn window_sq(&self) -> &[f32; N_FFT] {
        &self.w2
    }

    /// Analyze a single windowed 2048-sample frame into 1025 complex bins.
    pub fn analyze_frame(&mut self, frame: &[f32; N_FFT], out_spec: &mut [Complex32; BINS]) {
        for i in 0..N_FFT {
            self.time_buf[i] = frame[i] * self.window[i];
        }
        self.r2c
            .process(&mut self.time_buf, &mut self.spec_buf)
            .expect("rfft forward failed");
        out_spec.copy_from_slice(&self.spec_buf);
    }

    /// Apply VoiceIsolatorNetwork::correction (mask delta + bounded complex residual)
    /// and synthesize one windowed 2048-sample time frame.
    pub fn synthesize_frame(
        &mut self,
        raw_frame: &[f32], // [BINS * 4]
        spec_frame: &[Complex32; BINS],
        out_frame: &mut [f32; N_FFT],
    ) {
        let inv_scale = 1.0_f32 / N_FFT as f32;
        for b in 0..BINS {
            let r0 = raw_frame[b * 4];
            let r1 = raw_frame[b * 4 + 1];
            let r2 = raw_frame[b * 4 + 2];
            let r3 = raw_frame[b * 4 + 3];

            let m_re = 2.0 * r0.tanh();
            let m_im = 2.0 * r1.tanh();

            let c_re = r2.tanh();
            let c_im = r3.tanh();
            let norm = (c_re * c_re + c_im * c_im).sqrt().max(1.0);
            let s = spec_frame[b];
            let mag = (s.re * s.re + s.im * s.im).sqrt();
            let scale = CORRECTION_BOUND * mag / norm;

            let res_re = c_re * scale;
            let res_im = c_im * scale;

            self.spec_buf[b] = Complex32::new(
                s.re * m_re - s.im * m_im + res_re,
                s.re * m_im + s.im * m_re + res_im,
            );
        }
        // realfft requires DC & Nyquist imaginary parts to be 0
        self.spec_buf[0].im = 0.0;
        self.spec_buf[BINS - 1].im = 0.0;

        self.c2r
            .process(&mut self.spec_buf, &mut self.inv_buf)
            .expect("irfft inverse failed");
        for i in 0..N_FFT {
            out_frame[i] = self.inv_buf[i] * inv_scale * self.window[i];
        }
    }
}
