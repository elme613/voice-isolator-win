//! Automatic crash reporting and rolling runtime error logging.
//!
//! Stores files under `%APPDATA%\voice-isolator-win\crashes\`:
//! - `crash-YYYYMMDD-HHMMSS.log`: written on panics or fatal top-level errors
//!   (includes timestamp, app version, OS/arch, thread, location, message, backtrace, config.json snapshot).
//! - `errors.log`: rolling log of non-fatal runtime errors (audio device errors, inference errors, model load errors).

use crate::config::AppConfig;
use std::backtrace::Backtrace;
use std::fs::{self, OpenOptions};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::Mutex;

const MAX_CRASH_FILES: usize = 20;
const MAX_ERROR_LOG_BYTES: u64 = 1024 * 1024; // 1 MB

static ERROR_LOG_LOCK: Mutex<()> = Mutex::new(());

pub fn crash_dir() -> PathBuf {
    let base = std::env::var("APPDATA")
        .map(PathBuf::from)
        .unwrap_or_else(|_| PathBuf::from("."));
    base.join("voice-isolator-win").join("crashes")
}

pub fn error_log_path() -> PathBuf {
    crash_dir().join("errors.log")
}

#[cfg(windows)]
fn local_timestamp() -> (String, String) {
    #[repr(C)]
    #[derive(Default)]
    struct SystemTime {
        year: u16,
        month: u16,
        day_of_week: u16,
        day: u16,
        hour: u16,
        minute: u16,
        second: u16,
        milliseconds: u16,
    }
    extern "system" {
        fn GetLocalTime(lp: *mut SystemTime);
    }
    let mut st = SystemTime::default();
    unsafe { GetLocalTime(&mut st) };
    let display = format!(
        "{:04}-{:02}-{:02} {:02}:{:02}:{:02}.{:03}",
        st.year, st.month, st.day, st.hour, st.minute, st.second, st.milliseconds
    );
    let file_tag = format!(
        "{:04}{:02}{:02}-{:02}{:02}{:02}",
        st.year, st.month, st.day, st.hour, st.minute, st.second
    );
    (display, file_tag)
}

#[cfg(not(windows))]
fn local_timestamp() -> (String, String) {
    use std::time::{SystemTime, UNIX_EPOCH};
    let secs = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);
    (format!("unix-{secs}"), format!("unix-{secs}"))
}

/// Append a non-fatal runtime error line to `errors.log` (auto-rotated at 1 MB).
pub fn log_error(context: &str, message: &str) {
    let _guard = ERROR_LOG_LOCK.lock().ok();
    let dir = crash_dir();
    let _ = fs::create_dir_all(&dir);
    let path = dir.join("errors.log");

    if let Ok(meta) = fs::metadata(&path) {
        if meta.len() > MAX_ERROR_LOG_BYTES {
            let old = dir.join("errors.old.log");
            let _ = fs::rename(&path, old);
        }
    }

    let (ts, _) = local_timestamp();
    if let Ok(mut f) = OpenOptions::new().create(true).append(true).open(&path) {
        let _ = writeln!(f, "[{ts}] [{context}] {message}");
    }
}

/// Write a full crash report file and return its path if successful.
pub fn write_crash_report(kind: &str, thread_name: &str, location: &str, message: &str) -> Option<PathBuf> {
    let dir = crash_dir();
    fs::create_dir_all(&dir).ok()?;
    let (ts, tag) = local_timestamp();
    let path = unique_report_path(&dir, &tag);

    let exe = std::env::current_exe()
        .map(|p| p.display().to_string())
        .unwrap_or_else(|_| "<unknown>".to_string());
    let cwd = std::env::current_dir()
        .map(|p| p.display().to_string())
        .unwrap_or_else(|_| "<unknown>".to_string());
    let args: Vec<String> = std::env::args().collect();
    let bt = Backtrace::force_capture();
    let cfg_snapshot = fs::read_to_string(AppConfig::config_path())
        .unwrap_or_else(|_| "<config.json unavailable>".to_string());
    let recent_errors = tail_lines(&dir.join("errors.log"), 30);

    let body = format!(
        "=== Voice Isolator Crash Report ===\n\
         Timestamp : {ts}\n\
         Kind      : {kind}\n\
         Version   : v{}\n\
         Target    : {} / {}\n\
         Thread    : {thread_name}\n\
         Location  : {location}\n\
         Exe       : {exe}\n\
         CWD       : {cwd}\n\
         Args      : {:?}\n\
         \n\
         --- Message ---\n\
         {message}\n\
         \n\
         --- Backtrace ---\n\
         {bt}\n\
         \n\
         --- config.json ---\n\
         {cfg_snapshot}\n\
         \n\
         --- Recent Errors ---\n\
         {recent_errors}\n",
        env!("CARGO_PKG_VERSION"),
        std::env::consts::OS,
        std::env::consts::ARCH,
        args,
    );

    fs::write(&path, body).ok()?;
    prune_old_reports(&dir);
    Some(path)
}

fn unique_report_path(dir: &Path, tag: &str) -> PathBuf {
    let first = dir.join(format!("crash-{tag}.log"));
    if !first.exists() {
        return first;
    }
    for n in 1..100 {
        let p = dir.join(format!("crash-{tag}-{n}.log"));
        if !p.exists() {
            return p;
        }
    }
    first
}

fn prune_old_reports(dir: &Path) {
    let Ok(entries) = fs::read_dir(dir) else {
        return;
    };
    let mut reports: Vec<PathBuf> = entries
        .filter_map(|e| e.ok().map(|x| x.path()))
        .filter(|p| {
            p.file_name()
                .and_then(|n| n.to_str())
                .map(|s| s.starts_with("crash-") && s.ends_with(".log"))
                .unwrap_or(false)
        })
        .collect();
    if reports.len() <= MAX_CRASH_FILES {
        return;
    }
    reports.sort();
    let remove_count = reports.len() - MAX_CRASH_FILES;
    for old in &reports[..remove_count] {
        let _ = fs::remove_file(old);
    }
}

fn tail_lines(path: &Path, max_lines: usize) -> String {
    let Ok(text) = fs::read_to_string(path) else {
        return "(none)".to_string();
    };
    let lines: Vec<&str> = text.lines().collect();
    if lines.is_empty() {
        return "(none)".to_string();
    }
    let start = lines.len().saturating_sub(max_lines);
    lines[start..].join("\n")
}

/// Install a global panic hook that writes a crash report and notifies the user in GUI mode.
pub fn install_panic_hook(show_dialog: bool) {
    let prev = std::panic::take_hook();
    std::panic::set_hook(Box::new(move |info| {
        let thread = std::thread::current();
        let thread_name = thread.name().unwrap_or("<unnamed>");
        let location = info
            .location()
            .map(|l| format!("{}:{}:{}", l.file(), l.line(), l.column()))
            .unwrap_or_else(|| "<unknown>".to_string());
        let message = if let Some(s) = info.payload().downcast_ref::<&str>() {
            (*s).to_string()
        } else if let Some(s) = info.payload().downcast_ref::<String>() {
            s.clone()
        } else {
            info.to_string()
        };

        log_error("PANIC", &format!("[{thread_name}] {location}: {message}"));
        let report_path = write_crash_report("PANIC", thread_name, &location, &message);

        if show_dialog {
            if let Some(p) = &report_path {
                show_error_dialog(&format!(
                    "Voice Isolator で予期しないエラーが発生しました。\n\nクラッシュレポートを保存しました:\n{}\n\n{}",
                    p.display(),
                    message
                ));
            }
        }
        prev(info);
    }));
}

#[cfg(windows)]
pub fn show_error_dialog(msg: &str) {
    use windows::core::{w, PCWSTR};
    use windows::Win32::UI::WindowsAndMessaging::{MessageBoxW, MB_ICONERROR, MB_OK};
    let wide: Vec<u16> = msg.encode_utf16().chain(std::iter::once(0)).collect();
    unsafe {
        let _ = MessageBoxW(
            None,
            PCWSTR(wide.as_ptr()),
            w!("Voice Isolator - クラッシュレポート"),
            MB_OK | MB_ICONERROR,
        );
    }
}

#[cfg(not(windows))]
pub fn show_error_dialog(_msg: &str) {}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn crash_report_writes_and_reads_tail() {
        let p = write_crash_report("TEST", "unit-test", "crash_report.rs:0", "synthetic test report");
        let path = p.expect("should write crash report");
        let content = fs::read_to_string(&path).expect("should read crash report");
        assert!(content.contains("Voice Isolator Crash Report"));
        assert!(content.contains("synthetic test report"));
        let _ = fs::remove_file(path);
    }
}
