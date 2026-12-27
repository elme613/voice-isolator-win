//! Lightweight exe-only self-updater backed by GitHub Releases.
//!
//! - Checks `https://api.github.com/repos/elme613/voice-isolator-win/releases/latest`
//! - Uses Windows built-in `curl.exe` (zero extra TLS/HTTP crates)
//! - Downloads `voice-isolator-win.exe` only (~6-7 MB), keeping `runtime/` and `model/` untouched
//! - Atomically swaps the running exe via rename (`exe` -> `exe.old`, `exe.new` -> `exe`)
//!   and launches the updated binary after a short delay so the single-instance mutex is released.

use anyhow::{bail, Context, Result};
use serde_json::Value;
use std::path::PathBuf;
use std::process::Command;

const REPO_API_LATEST: &str =
    "https://api.github.com/repos/elme613/voice-isolator-win/releases/latest";
const EXE_ASSET_NAME: &str = "voice-isolator-win.exe";
const MODEL_ASSET_NAME: &str = "model_f8_kv16_native.onnx";
const MIN_EXE_BYTES: u64 = 1_000_000;
const MIN_MODEL_BYTES: u64 = 50_000_000;

#[derive(Debug, Clone)]
pub struct UpdateInfo {
    pub version: String,
    pub download_url: String,
    pub model_download_url: Option<String>,
    pub model_size: Option<u64>,
}

#[derive(Debug, Clone)]
pub enum UpdateState {
    Checking,
    UpToDate,
    Available(UpdateInfo),
    Downloading(String),
    Failed(String),
    CheckFailed,
}

pub fn current_version() -> &'static str {
    env!("CARGO_PKG_VERSION")
}

/// Remove any leftover `.old` / `.new` files created by a previous self-update.
pub fn cleanup_old_exe() {
    if let Ok(exe) = std::env::current_exe() {
        for suffix in ["old", "new"] {
            let p = PathBuf::from(format!("{}.{suffix}", exe.display()));
            if p.is_file() {
                let _ = std::fs::remove_file(&p);
            }
        }
        if let Some(dir) = exe.parent() {
            let model_base = dir.join("model").join(MODEL_ASSET_NAME);
            for suffix in ["old", "new"] {
                let p = PathBuf::from(format!("{}.{suffix}", model_base.display()));
                if p.is_file() {
                    let _ = std::fs::remove_file(&p);
                }
            }
        }
    }
}

/// Query GitHub Releases for a newer version containing `voice-isolator-win.exe`.
pub fn check_for_update() -> Result<Option<UpdateInfo>> {
    let mut cmd = Command::new("curl.exe");
    cmd.args([
        "-sSL",
        "--max-time",
        "10",
        "-H",
        "Accept: application/vnd.github+json",
        "-H",
        "User-Agent: voice-isolator-win",
        REPO_API_LATEST,
    ]);
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        const CREATE_NO_WINDOW: u32 = 0x0800_0000;
        cmd.creation_flags(CREATE_NO_WINDOW);
    }

    let out = cmd.output().context("curl.exe failed to run")?;
    if !out.status.success() {
        bail!("GitHub API request failed (status {})", out.status);
    }

    let json: Value =
        serde_json::from_slice(&out.stdout).context("Invalid GitHub Releases JSON")?;
    let tag = json
        .get("tag_name")
        .and_then(|v| v.as_str())
        .unwrap_or("")
        .trim()
        .to_string();
    let latest_ver = tag.strip_prefix('v').unwrap_or(&tag).to_string();
    if latest_ver.is_empty() || !is_newer_version(&latest_ver, current_version()) {
        return Ok(None);
    }

    let assets = json.get("assets").and_then(|v| v.as_array());
    let download_url = assets
        .and_then(|arr| {
            arr.iter().find(|a| {
                a.get("name").and_then(|n| n.as_str()) == Some(EXE_ASSET_NAME)
            })
        })
        .and_then(|a| a.get("browser_download_url").and_then(|u| u.as_str()))
        .map(|s| s.to_string());

    let Some(download_url) = download_url else {
        return Ok(None);
    };

    let model_asset = assets.and_then(|arr| {
        arr.iter().find(|a| {
            a.get("name").and_then(|n| n.as_str()) == Some(MODEL_ASSET_NAME)
        })
    });
    let model_download_url = model_asset
        .and_then(|a| a.get("browser_download_url").and_then(|u| u.as_str()))
        .map(|s| s.to_string());
    let model_size = model_asset.and_then(|a| a.get("size").and_then(|s| s.as_u64()));

    Ok(Some(UpdateInfo {
        version: latest_ver,
        download_url,
        model_download_url,
        model_size,
    }))
}

fn download_file(url: &str, dest: &PathBuf, timeout_secs: &str, min_bytes: u64) -> Result<()> {
    let _ = std::fs::remove_file(dest);
    let mut cmd = Command::new("curl.exe");
    cmd.args([
        "-sSL",
        "--fail",
        "--max-time",
        timeout_secs,
        "-H",
        "User-Agent: voice-isolator-win",
        "-o",
    ]);
    cmd.arg(dest);
    cmd.arg(url);
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        const CREATE_NO_WINDOW: u32 = 0x0800_0000;
        cmd.creation_flags(CREATE_NO_WINDOW);
    }

    let status = cmd.status().context("curl.exe download failed")?;
    if !status.success() {
        let _ = std::fs::remove_file(dest);
        bail!("Download failed (status {status})");
    }

    let meta = std::fs::metadata(dest).context("Downloaded file missing")?;
    if meta.len() < min_bytes {
        let _ = std::fs::remove_file(dest);
        bail!(
            "Downloaded file is unexpectedly small ({} bytes)",
            meta.len()
        );
    }
    Ok(())
}

/// Download the new executable (and updated ONNX model if published in the release),
/// swap them in place, and schedule a delayed relaunch.
/// Caller should immediately exit the current process when this returns `Ok(())`.
pub fn download_and_install(info: &UpdateInfo) -> Result<()> {
    let exe = std::env::current_exe().context("Cannot locate current executable")?;
    let new_path = PathBuf::from(format!("{}.new", exe.display()));
    let old_path = PathBuf::from(format!("{}.old", exe.display()));

    download_file(&info.download_url, &new_path, "120", MIN_EXE_BYTES)?;

    // Optionally update the bundled ONNX model if the release includes it and size differs.
    if let (Some(model_url), Some(exe_dir)) = (&info.model_download_url, exe.parent()) {
        let model_dir = exe_dir.join("model");
        if model_dir.is_dir() {
            let model_path = model_dir.join(MODEL_ASSET_NAME);
            let local_size = std::fs::metadata(&model_path).ok().map(|m| m.len());
            let need_model = match (local_size, info.model_size) {
                (Some(loc), Some(rem)) => loc != rem,
                _ => true,
            };
            if need_model {
                let model_new = PathBuf::from(format!("{}.new", model_path.display()));
                let model_old = PathBuf::from(format!("{}.old", model_path.display()));
                if download_file(model_url, &model_new, "300", MIN_MODEL_BYTES).is_ok() {
                    let _ = std::fs::remove_file(&model_old);
                    if !model_path.exists() || std::fs::rename(&model_path, &model_old).is_ok() {
                        if std::fs::rename(&model_new, &model_path).is_err() {
                            let _ = std::fs::rename(&model_old, &model_path);
                            let _ = std::fs::remove_file(&model_new);
                        }
                    } else {
                        let _ = std::fs::remove_file(&model_new);
                    }
                }
            }
        }
    }

    // Rename running exe out of the way and move the new exe into place.
    let _ = std::fs::remove_file(&old_path);
    std::fs::rename(&exe, &old_path).context("Failed to rename current executable")?;
    if let Err(e) = std::fs::rename(&new_path, &exe) {
        // Best-effort rollback so the user is never left without an exe
        let _ = std::fs::rename(&old_path, &exe);
        return Err(e).context("Failed to place new executable");
    }

    // Spawn a tiny detached PowerShell helper to wait 2s (so mutex/audio/GPU release)
    // and start the new exe cleanly without cmd.exe quote-escaping issues.
    let escaped = exe.display().to_string().replace('\'', "''");
    let mut relaunch = Command::new("powershell.exe");
    relaunch.args([
        "-NoProfile",
        "-WindowStyle",
        "Hidden",
        "-Command",
        &format!("Start-Sleep -Seconds 2; Start-Process -FilePath '{escaped}'"),
    ]);
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        const CREATE_NO_WINDOW: u32 = 0x0800_0000;
        relaunch.creation_flags(CREATE_NO_WINDOW);
    }
    let _ = relaunch.spawn();
    Ok(())
}

fn parse_semver(s: &str) -> Option<(u64, u64, u64)> {
    let mut parts = s.trim().split('.');
    let major = parts.next()?.parse::<u64>().ok()?;
    let minor = parts.next().unwrap_or("0").parse::<u64>().ok()?;
    let patch_raw = parts.next().unwrap_or("0");
    let patch_digits: String = patch_raw.chars().take_while(|c| c.is_ascii_digit()).collect();
    let patch = if patch_digits.is_empty() {
        0
    } else {
        patch_digits.parse::<u64>().ok()?
    };
    Some((major, minor, patch))
}

fn is_newer_version(candidate: &str, current: &str) -> bool {
    match (parse_semver(candidate), parse_semver(current)) {
        (Some(c), Some(cur)) => c > cur,
        _ => false,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn semver_compare() {
        assert!(is_newer_version("0.1.1", "0.1.0"));
        assert!(is_newer_version("0.2.0", "0.1.9"));
        assert!(is_newer_version("1.0.0", "0.99.99"));
        assert!(!is_newer_version("0.1.0", "0.1.0"));
        assert!(!is_newer_version("0.0.9", "0.1.0"));
    }
}
