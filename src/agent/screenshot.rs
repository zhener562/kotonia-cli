//! OS-mediated desktop capture. Never fall back to shell probing on failure.

use std::path::{Path, PathBuf};
use std::time::Duration;

const TIMEOUT: Duration = Duration::from_secs(60);
const MAX_BYTES: u64 = 10 * 1024 * 1024;

pub async fn capture(workspace: &Path) -> Result<PathBuf, String> {
    // A private, unique file, with no model-controlled output path or script.
    let file = tempfile::Builder::new()
        .prefix("kotonia-screen-")
        .suffix(".png")
        .tempfile_in(workspace)
        .map_err(|e| format!("cannot create screenshot file: {e}"))?;
    let path = file.into_temp_path();
    tokio::time::timeout(TIMEOUT, capture_os(&path))
        .await
        .map_err(|_| "capture timed out; check the PC for an OS permission dialog".to_string())??;
    let meta = tokio::fs::metadata(&path)
        .await
        .map_err(|e| e.to_string())?;
    if meta.len() == 0 || meta.len() > MAX_BYTES {
        return Err(format!("capture size {} is outside 1..10 MB", meta.len()));
    }
    let bytes = tokio::fs::read(&path).await.map_err(|e| e.to_string())?;
    if !bytes.starts_with(b"\x89PNG\r\n\x1a\n") {
        return Err("OS did not return a PNG screenshot".into());
    }
    path.keep().map_err(|e| e.to_string())
}

#[cfg(target_os = "linux")]
fn portal_path(uri: &str) -> Result<PathBuf, String> {
    reqwest::Url::parse(uri)
        .map_err(|e| format!("invalid screenshot URI: {e}"))?
        .to_file_path()
        .map_err(|_| "portal returned a non-local file URI".into())
}

#[cfg(target_os = "linux")]
async fn capture_os(destination: &Path) -> Result<(), String> {
    let response = ashpd::desktop::screenshot::Screenshot::request()
        .interactive(false)
        .modal(false)
        .send()
        .await
        .map_err(|e| format!("desktop portal unavailable or capture denied: {e}"))?
        .response()
        .map_err(|e| format!("desktop portal capture cancelled or denied: {e}"))?;
    let source = portal_path(response.uri().as_str())?;
    // Do not remove the portal's own file: it may belong to the user's Pictures.
    let meta = tokio::fs::metadata(&source)
        .await
        .map_err(|e| e.to_string())?;
    if !meta.is_file() || meta.len() > MAX_BYTES {
        return Err("portal image is not a regular file under 10 MB".into());
    }
    tokio::fs::copy(source, destination)
        .await
        .map_err(|e| e.to_string())?;
    Ok(())
}

#[cfg(target_os = "macos")]
async fn capture_os(destination: &Path) -> Result<(), String> {
    let output = tokio::process::Command::new("/usr/sbin/screencapture")
        .args(["-x", "-t", "png"])
        .arg(destination)
        .kill_on_drop(true)
        .output()
        .await
        .map_err(|e| e.to_string())?;
    if !output.status.success() {
        return Err(
            "capture failed; enable Screen Recording for this app in macOS settings".into(),
        );
    }
    Ok(())
}

#[cfg(target_os = "windows")]
async fn capture_os(destination: &Path) -> Result<(), String> {
    // The path is passed as environment data, never interpolated into code.
    let script = r#"
$ErrorActionPreference = 'Stop'
Add-Type -AssemblyName System.Windows.Forms
Add-Type -AssemblyName System.Drawing
$r = [System.Windows.Forms.SystemInformation]::VirtualScreen
$bmp = New-Object System.Drawing.Bitmap($r.Width, $r.Height)
try {
    $g = [System.Drawing.Graphics]::FromImage($bmp)
    try { $g.CopyFromScreen($r.Left, $r.Top, 0, 0, $bmp.Size) }
    finally { $g.Dispose() }
    $bmp.Save($env:KOTONIA_SCREENSHOT_PATH, [System.Drawing.Imaging.ImageFormat]::Png)
} finally { $bmp.Dispose() }
"#;
    let output = tokio::process::Command::new("powershell.exe")
        .args(["-NoProfile", "-NonInteractive", "-Command", script])
        .env("KOTONIA_SCREENSHOT_PATH", destination)
        .kill_on_drop(true)
        .output()
        .await
        .map_err(|e| e.to_string())?;
    if !output.status.success() {
        return Err(
            "Windows capture failed; the PC must have an unlocked interactive desktop".into(),
        );
    }
    Ok(())
}

#[cfg(not(any(target_os = "linux", target_os = "macos", target_os = "windows")))]
async fn capture_os(_: &Path) -> Result<(), String> {
    Err("desktop capture is unsupported on this OS".into())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[cfg(target_os = "linux")]
    #[test]
    fn portal_uri_must_be_local_and_decodes_unicode_and_spaces() {
        assert_eq!(
            portal_path("file:///tmp/%E7%94%BB%E9%9D%A2%20shot.png").unwrap(),
            PathBuf::from("/tmp/画面 shot.png")
        );
        for uri in ["https://example.com/a.png", "file://remote/a.png", "bad"] {
            assert!(portal_path(uri).is_err(), "{uri}");
        }
    }

    #[tokio::test]
    #[ignore = "captures the real desktop; run explicitly with user authorization"]
    async fn real_desktop_capture() {
        let workspace = tempfile::tempdir().unwrap();
        let path = capture(workspace.path()).await.unwrap();
        assert!(path.starts_with(workspace.path()));
        assert!(std::fs::metadata(path).unwrap().len() > 8);
    }
}
