//! Persistent configuration stored in %APPDATA%\voice-isolator-win\config.json.

use anyhow::Result;
use serde::{Deserialize, Serialize};
use std::fs;
use std::path::PathBuf;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AppConfig {
    pub input_device_name: Option<String>,
    pub output_device_name: Option<String>,
    pub model_path: String,
    pub block_frames: usize,
    pub lookahead_frames: usize,
    pub enabled: bool,
    pub high_priority_cuda_stream: bool,
}

impl Default for AppConfig {
    fn default() -> Self {
        Self {
            input_device_name: Some("Line (AG06/AG03)".to_string()),
            output_device_name: None,
            model_path: "../model/unrolled/model_f8.onnx".to_string(),
            block_frames: 8,
            lookahead_frames: 2,
            enabled: true,
            high_priority_cuda_stream: true,
        }
    }
}

impl AppConfig {
    pub fn config_path() -> PathBuf {
        let base = std::env::var("APPDATA")
            .map(PathBuf::from)
            .unwrap_or_else(|_| PathBuf::from("."));
        base.join("voice-isolator-win").join("config.json")
    }

    pub fn load() -> Self {
        let path = Self::config_path();
        if let Ok(text) = fs::read_to_string(&path) {
            if let Ok(cfg) = serde_json::from_str(&text) {
                return cfg;
            }
        }
        Self::default()
    }

    pub fn save(&self) -> Result<()> {
        let path = Self::config_path();
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent)?;
        }
        let text = serde_json::to_string_pretty(self)?;
        fs::write(path, text)?;
        Ok(())
    }
}
