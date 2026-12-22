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
const MIN_EXE_BYTES: u64 = 1_000_000;

#[derive(Debug, Clone)]
pub struct UpdateInfo {
    pub version: String,
    pub download_url: String,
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

/// Remove any leftover `voice-isolator-win.exe.old` created by a previous self-update.
pub fn cleanup_old_exe() {
    if let Ok(exe) = std::env::current_exe() {
        let old = PathBuf::from(format!("{}.old", exe.display()));
        if old.is_file() {
            let _ = std::fs::remove_file(&old);
        }
        let tmp = PathBuf::from(format!("{}.new", exe.display()));
        if tmp.is_file() {
            let _ = std::fs::remove_file(&tmp);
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

    let download_url = json
        .get("assets")
        .and_then(|v| v.as_array())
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

    Ok(Some(UpdateInfo {
        version: latest_ver,
        download_url,
    }))
}

/// Download the new executable, swap it in place, and schedule a delayed relaunch.
/// Caller should immediately exit the current process when this returns `Ok(())`.
pub fn download_and_install(info: &UpdateInfo) -> Result<()> {
    let exe = std::env::current_exe().context("Cannot locate current executable")?;
    let new_path = PathBuf::from(format!("{}.new", exe.display()));
    let old_path = PathBuf::from(format!("{}.old", exe.display()));

    let _ = std::fs::remove_file(&new_path);

    let mut cmd = Command::new("curl.exe");
    cmd.args([
        "-sSL",
        "--fail",
        "--max-time",
        "120",
        "-H",
        "User-Agent: voice-isolator-win",
        "-o",
    ]);
    cmd.arg(&new_path);
    cmd.arg(&info.download_url);
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        const CREATE_NO_WINDOW: u32 = 0x0800_0000;
        cmd.creation_flags(CREATE_NO_WINDOW);
    }

    let status = cmd.status().context("curl.exe download failed")?;
    if !status.success() {
        let _ = std::fs::remove_file(&new_path);
        bail!("Download failed (status {status})");
    }

    let meta = std::fs::metadata(&new_path).context("Downloaded exe missing")?;
    if meta.len() < MIN_EXE_BYTES {
        let _ = std::fs::remove_file(&new_path);
        bail!(
            "Downloaded file is unexpectedly small ({} bytes)",
            meta.len()
        );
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
