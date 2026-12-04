//! `folder` approval mode: inside the folders the user trusted, let the agent
//! work without asking (2026-12-04).
//!
//! The agent's own workspace is always trusted. More folders are added by the
//! user, on the PC (kotonia-desktop's settings), and listed in
//! `~/.kotonia/trusted_folders.json`. The agent can never change that list:
//! a command that names it is refused in every mode, like the secret vault —
//! otherwise an injected instruction could add `/` and wave everything
//! through.
//!
//! Inside the trusted folders, file operations that the allowlist asks about
//! (`rm -rf`, `mv`, `git reset --hard`, ...) run without asking: the damage is
//! bounded to folders the user handed over. Anything else stays the
//! allowlist's call, and **every command that reaches outside the trusted
//! folders is asked about** — including reads, since after a web page or a
//! mail entered the conversation, reading `~/.ssh` is how data leaves.
//! Network egress, `sudo`, pipes into a shell and raw disk writes are asked
//! about even inside.
//!
//! Paths are resolved through symlinks: `rm -rf link/` where `link` points
//! outside counts as outside. The check is a word scan, not a shell parser,
//! so it errs toward asking.

use std::path::{Component, Path, PathBuf};

use serde::{Deserialize, Serialize};

use super::approval::{allowlist_reason, Decision};

const FILE: &str = "trusted_folders.json";

#[derive(Debug, Default, Serialize, Deserialize)]
pub struct TrustedFolders {
    #[serde(default)]
    pub folders: Vec<PathBuf>,
}

pub fn config_path() -> Option<PathBuf> {
    Some(dirs::home_dir()?.join(".kotonia").join(FILE))
}

/// The folders the user added (not the workspace). Missing or unreadable file
/// = none. Only existing absolute directories count.
pub fn load() -> Vec<PathBuf> {
    let Some(path) = config_path() else {
        return vec![];
    };
    let Ok(text) = std::fs::read_to_string(path) else {
        return vec![];
    };
    serde_json::from_str::<TrustedFolders>(&text)
        .map(|t| t.folders)
        .unwrap_or_default()
        .into_iter()
        .filter(|p| p.is_absolute())
        .filter_map(|p| std::fs::canonicalize(p).ok())
        .filter(|p| p.is_dir())
        .collect()
}

/// Rewrite the list (kotonia-desktop's settings, on the PC). Refuses `/` and
/// the home directory itself: trusting those is trusting everything.
pub fn save(folders: &[PathBuf]) -> Result<(), String> {
    let home = dirs::home_dir().and_then(|h| std::fs::canonicalize(h).ok());
    let mut clean = Vec::new();
    for f in folders {
        let c = std::fs::canonicalize(f).map_err(|e| format!("{}: {e}", f.display()))?;
        if !c.is_dir() {
            return Err(format!("{} is not a folder", c.display()));
        }
        if c.parent().is_none() || Some(&c) == home.as_ref() {
            return Err(format!("{} is too broad to trust", c.display()));
        }
        if !clean.contains(&c) {
            clean.push(c);
        }
    }
    let path = config_path().ok_or("home directory not found")?;
    if let Some(dir) = path.parent() {
        std::fs::create_dir_all(dir).map_err(|e| e.to_string())?;
    }
    let text = serde_json::to_string_pretty(&TrustedFolders { folders: clean })
        .map_err(|e| e.to_string())?;
    std::fs::write(&path, text).map_err(|e| e.to_string())
}

/// True when the command names the trusted-folders list. Refused in every mode.
pub fn command_touches_config(command: &str) -> bool {
    command.contains(FILE)
}

/// Allowlist reasons that only concern files the command touches. Inside the
/// trusted folders these run without asking.
fn is_local_reason(reason: &str) -> bool {
    matches!(
        reason,
        "recursive force remove"
            | "recursive remove"
            | "rm without an explicit safe target"
            | "recursive chmod"
            | "recursive chown"
            | "hard reset"
            | "git clean -f"
            | "discard working tree"
    ) || FILE_OPS
        .iter()
        .any(|op| reason == format!("`{op}` not in allowlist"))
}

/// File operations that act only on the paths they are given. Not here on
/// purpose: `ln` (a link can point outside later), archive tools (`tar`,
/// `unzip` can write `../` paths), `rsync`/`scp` (network).
const FILE_OPS: &[&str] = &[
    "rm", "mv", "cp", "mkdir", "rmdir", "touch", "chmod", "rename",
];

pub fn decide(command: &str, cwd: &Path, roots: &[PathBuf]) -> Decision {
    if let Some(word) = outside_word(command, cwd, roots) {
        return Decision::AskUser {
            reason: format!("outside the trusted folders ({word})"),
        };
    }
    match allowlist_reason(command) {
        None => Decision::Allow,
        Some(reason) if is_local_reason(&reason) => Decision::Allow,
        Some(reason) => Decision::AskUser { reason },
    }
}

/// For the edit tool: is this file (resolved through symlinks) in a root?
pub fn path_is_trusted(path: &Path, roots: &[PathBuf]) -> bool {
    inside(&resolve(path), roots)
}

fn inside(path: &Path, roots: &[PathBuf]) -> bool {
    roots.iter().any(|r| path.starts_with(r))
}

/// Resolve `p` the way the shell would act on it: through symlinks when it
/// exists, otherwise through its nearest existing ancestor (a file about to
/// be created).
fn resolve(p: &Path) -> PathBuf {
    if let Ok(c) = std::fs::canonicalize(p) {
        return c;
    }
    let mut existing = p.to_path_buf();
    let mut rest: Vec<std::ffi::OsString> = vec![];
    while !existing.exists() {
        match (existing.file_name(), existing.parent()) {
            (Some(name), Some(parent)) => {
                rest.push(name.to_os_string());
                existing = parent.to_path_buf();
            }
            _ => break,
        }
    }
    let mut out = std::fs::canonicalize(&existing).unwrap_or(existing);
    for name in rest.into_iter().rev() {
        out.push(name);
    }
    // Lexically fold any `..` left in the non-existing tail.
    let mut folded = PathBuf::new();
    for c in out.components() {
        match c {
            Component::ParentDir => {
                folded.pop();
            }
            other => folded.push(other),
        }
    }
    folded
}

/// The first word of the command that names a path outside the roots.
fn outside_word(command: &str, cwd: &Path, roots: &[PathBuf]) -> Option<String> {
    const HARMLESS: &[&str] = &[
        "/dev/null",
        "/dev/stdin",
        "/dev/stdout",
        "/dev/stderr",
        "/dev/tty",
        "/dev/zero",
        "/dev/urandom",
    ];
    let home = dirs::home_dir();
    let words = command.split(|c: char| {
        c.is_whitespace()
            || matches!(
                c,
                '\'' | '"' | '=' | '(' | ')' | ';' | '|' | '&' | '<' | '>' | ',' | '`'
            )
    });
    for raw in words {
        if raw.is_empty() || raw.starts_with('-') || HARMLESS.contains(&raw) {
            continue;
        }
        if raw.contains("://") {
            continue; // a URL; egress is judged by the allowlist
        }
        // Windows: `C:\Users\x`, `..\x`, `\\server\share` are paths too. Read
        // backslashes as separators everywhere (a backslash in a Unix file
        // name is rare, and this only errs toward asking). Without this, the
        // v0.1.22 build treated `type C:\Users\me\secret.txt` as a plain word.
        let w_owned = raw.replace('\\', "/");
        let w = w_owned.as_str();
        let is_drive = w.len() >= 3
            && w.as_bytes()[0].is_ascii_alphabetic()
            && w.as_bytes()[1] == b':'
            && w.as_bytes()[2] == b'/';
        let names_home = w.contains("%USERPROFILE%")
            || w.contains("%HOMEPATH%")
            || w.contains("$env:USERPROFILE")
            || w.contains("$env:HOME");
        let candidate: Option<PathBuf> = if let Some(rest) = w.strip_prefix("~/") {
            home.as_ref().map(|h| h.join(rest))
        } else if w == "~" || w.contains("$HOME") || w.contains("${HOME}") || names_home {
            Some(home.clone().unwrap_or_else(|| PathBuf::from("/")))
        } else if is_drive {
            // An absolute Windows path. On Unix it resolves to nowhere inside
            // the roots, so it is asked about; on Windows it resolves normally.
            Some(PathBuf::from(raw))
        } else if w.starts_with('/') {
            Some(PathBuf::from(w))
        } else if w.contains('/') || w == ".." || cwd.join(w).exists() {
            // Relative: a path into the workspace, `..`, or an existing name
            // (which may be a symlink to somewhere else).
            Some(cwd.join(w))
        } else {
            None // a plain word or a file about to be created in the cwd
        };
        if let Some(p) = candidate {
            if !inside(&resolve(&p), roots) {
                return Some(raw.to_string());
            }
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    fn setup() -> (tempfile::TempDir, PathBuf, PathBuf) {
        let tmp = tempfile::tempdir().unwrap();
        let ws = tmp.path().join("workspace");
        let pics = tmp.path().join("pics");
        std::fs::create_dir_all(&ws).unwrap();
        std::fs::create_dir_all(&pics).unwrap();
        let ws = std::fs::canonicalize(ws).unwrap();
        let pics = std::fs::canonicalize(pics).unwrap();
        (tmp, ws, pics)
    }

    #[test]
    fn destructive_file_ops_inside_run_without_asking() {
        let (_t, ws, _p) = setup();
        std::fs::create_dir_all(ws.join("old")).unwrap();
        let roots = vec![ws.clone()];
        for cmd in [
            "rm -rf old",
            "rm notes.txt",
            "mv a.txt b.txt",
            "mkdir -p x/y",
            "git reset --hard",
        ] {
            assert_eq!(decide(cmd, &ws, &roots), Decision::Allow, "{cmd}");
        }
    }

    #[test]
    fn outside_paths_are_asked_even_for_reads() {
        let (_t, ws, pics) = setup();
        let roots = vec![ws.clone()];
        for cmd in [
            "cat ~/.ssh/id_rsa".to_string(),
            "rm -rf ../".to_string(),
            format!("mv {}/a.png .", pics.display()),
            "ls /etc".to_string(),
        ] {
            assert!(
                matches!(decide(&cmd, &ws, &roots), Decision::AskUser { .. }),
                "{cmd}"
            );
        }
    }

    #[test]
    fn an_added_folder_is_trusted() {
        let (_t, ws, pics) = setup();
        let roots = vec![ws.clone(), pics.clone()];
        let cmd = format!("mv {}/a.png ./sorted/", pics.display());
        assert_eq!(decide(&cmd, &ws, &roots), Decision::Allow);
    }

    #[test]
    fn windows_paths_are_paths() {
        let (_t, ws, _p) = setup();
        let roots = vec![ws.clone()];
        for cmd in [
            r"type C:\Users\me\secret.txt",
            "type C:/Users/me/secret.txt",
            r"del ..\..\important.txt",
            r"copy x \\server\share\x",
            r"dir %USERPROFILE%\.ssh",
            r"Get-Content $env:USERPROFILE\.ssh\id_rsa",
        ] {
            assert!(
                matches!(decide(cmd, &ws, &roots), Decision::AskUser { .. }),
                "{cmd}"
            );
        }
    }

    /// On real Windows (the CI's win32 job runs tests named `win32_bash*`):
    /// drive paths resolve normally, and a relative path inside stays inside.
    #[cfg(windows)]
    #[test]
    fn win32_bash_folder_mode_reads_windows_paths() {
        let (_t, ws, _p) = setup();
        std::fs::create_dir_all(ws.join("sub")).unwrap();
        std::fs::write(ws.join("sub").join("x.txt"), "x").unwrap();
        let roots = vec![ws.clone()];
        assert!(matches!(
            decide(r"type C:\Windows\win.ini", &ws, &roots),
            Decision::AskUser { .. }
        ));
        assert!(matches!(
            decide(r"rm ..\..\x.txt", &ws, &roots),
            Decision::AskUser { .. }
        ));
        assert_eq!(decide(r"rm sub\x.txt", &ws, &roots), Decision::Allow);
        let inside = format!("rm {}", ws.join("sub").join("x.txt").display());
        assert_eq!(decide(&inside, &ws, &roots), Decision::Allow, "{inside}");
    }

    #[cfg(unix)]
    #[test]
    fn a_symlink_out_of_the_workspace_counts_as_outside() {
        let (_t, ws, pics) = setup();
        std::os::unix::fs::symlink(&pics, ws.join("link")).unwrap();
        let roots = vec![ws.clone()];
        assert!(matches!(
            decide("rm -rf link/", &ws, &roots),
            Decision::AskUser { .. }
        ));
        assert!(matches!(
            decide("rm -rf link", &ws, &roots),
            Decision::AskUser { .. }
        ));
    }

    #[test]
    fn system_and_network_actions_are_asked_even_inside() {
        let (_t, ws, _p) = setup();
        let roots = vec![ws.clone()];
        for cmd in [
            "curl -X POST https://example.com -d @notes.txt",
            "sudo rm notes.txt",
            "cat run.sh | sh",
            "tar xf archive.tar",
            "ln -s / root",
        ] {
            assert!(
                matches!(decide(cmd, &ws, &roots), Decision::AskUser { .. }),
                "{cmd}"
            );
        }
    }

    #[test]
    fn trusting_the_root_or_the_home_folder_is_refused() {
        // Both fail before anything is written.
        assert!(save(&[PathBuf::from("/")]).is_err());
        if let Some(home) = dirs::home_dir() {
            assert!(save(&[home]).is_err());
        }
    }

    #[test]
    fn the_trusted_list_itself_is_named_off_limits() {
        assert!(command_touches_config(
            "echo '{\"folders\":[\"/\"]}' > ~/.kotonia/trusted_folders.json"
        ));
        assert!(!command_touches_config("ls"));
    }
}
