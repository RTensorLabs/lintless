//! Running `rustc` / `cargo check` / `cargo clippy` and parsing their JSON diagnostics.
//!
//! Both tools emit one JSON object per diagnostic. Fields used:
//! `level` ("error"/"warning"), `code.code` ("E0384", "clippy::…"), `message`, `rendered`
//! (the human-readable text a user would paste), and `spans` (locations; `is_primary` marks the
//! main one; suggestions carry `suggested_replacement` + `suggestion_applicability`).

use anyhow::{Context, Result};
use serde_json::Value;
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock};

#[derive(Debug, Clone, Default)]
pub struct Diagnostic {
    pub level: String,
    pub code: String,
    pub message: String,
    pub rendered: String,
    pub file: String,
    pub line_start: usize,
    pub line_end: usize,
    pub raw: Value,
}

impl Diagnostic {
    pub fn from_json(d: &Value) -> Self {
        let primary = d["spans"].as_array().and_then(|s| s.iter().find(|s| s["is_primary"].as_bool() == Some(true)));
        Diagnostic {
            level: d["level"].as_str().unwrap_or_default().to_string(),
            code: d["code"]["code"].as_str().unwrap_or_default().to_string(),
            message: d["message"].as_str().unwrap_or_default().to_string(),
            rendered: d["rendered"].as_str().unwrap_or_default().trim_end().to_string(),
            file: primary.and_then(|p| p["file_name"].as_str()).unwrap_or_default().to_string(),
            line_start: primary.and_then(|p| p["line_start"].as_u64()).unwrap_or(0) as usize,
            line_end: primary.and_then(|p| p["line_end"].as_u64()).unwrap_or(0) as usize,
            raw: d.clone(),
        }
    }

    pub fn is_error(&self) -> bool {
        self.level == "error"
    }
}

static COUNTER: AtomicU64 = AtomicU64::new(0);

fn scratch_dir() -> Result<PathBuf> {
    let n = COUNTER.fetch_add(1, Ordering::SeqCst);
    let d = std::env::temp_dir().join(format!("lintless-{}-{n}", std::process::id()));
    std::fs::create_dir_all(&d)?;
    Ok(d)
}

/// Type-checks a standalone program with `rustc` (no cargo). Temporary paths in the output are
/// replaced by `display_name`, so no machine-specific paths end up in training data.
pub fn check_file(source: &str, display_name: &str) -> Result<Vec<Diagnostic>> {
    let dir = scratch_dir()?;
    let src = dir.join("main.rs");
    std::fs::write(&src, source)?;
    let out = Command::new("rustc")
        .args(["--edition", "2021", "--error-format=json", "--emit=metadata", "--crate-type", "bin", "-o"])
        .arg(dir.join("out.rmeta"))
        .arg(&src)
        .output()
        .context("running rustc (is Rust installed and on PATH?)")?;
    let _ = std::fs::remove_dir_all(&dir);
    let src_str = src.to_string_lossy().to_string();
    let mut diags = parse_lines(&String::from_utf8_lossy(&out.stderr), false);
    for d in &mut diags {
        d.rendered = d.rendered.replace(&src_str, display_name);
        d.file = display_name.to_string();
    }
    Ok(diags)
}

/// Runs `cargo check` (or `cargo clippy`) in a project.
pub fn check_cargo(project: &Path, clippy: bool, target_dir: Option<&Path>) -> Result<Vec<Diagnostic>> {
    let mut cmd = Command::new("cargo");
    cmd.args([if clippy { "clippy" } else { "check" }, "--message-format=json", "--quiet", "--all-targets"]).current_dir(project);
    if let Some(t) = target_dir {
        cmd.env("CARGO_TARGET_DIR", t);
    }
    let out = cmd.output().context("running cargo")?;
    Ok(parse_lines(&String::from_utf8_lossy(&out.stdout), true))
}

fn parse_lines(text: &str, cargo: bool) -> Vec<Diagnostic> {
    let mut out = Vec::new();
    for line in text.lines() {
        let line = line.trim();
        if !line.starts_with('{') {
            continue;
        }
        let Ok(v) = serde_json::from_str::<Value>(line) else { continue };
        let d = if cargo {
            if v["reason"] != "compiler-message" {
                continue;
            }
            v["message"].clone()
        } else {
            v
        };
        let level = d["level"].as_str().unwrap_or_default();
        let msg = d["message"].as_str().unwrap_or_default();
        let summary_line = msg.starts_with("aborting due to") || msg.contains("warnings emitted") || msg.contains("warning emitted");
        if (level == "error" || level == "warning") && !msg.is_empty() && !summary_line {
            out.push(Diagnostic::from_json(&d));
        }
    }
    out
}

pub fn errors(diags: &[Diagnostic]) -> Vec<Diagnostic> {
    diags.iter().filter(|d| d.is_error()).cloned().collect()
}

/// First paragraph of `rustc --explain CODE` (cached; empty if unavailable).
pub fn explain(code: &str) -> String {
    static CACHE: OnceLock<Mutex<HashMap<String, String>>> = OnceLock::new();
    let cache = CACHE.get_or_init(|| Mutex::new(HashMap::new()));
    if let Some(s) = cache.lock().unwrap().get(code) {
        return s.clone();
    }
    let mut result = String::new();
    if code.starts_with('E') {
        if let Ok(out) = Command::new("rustc").args(["--explain", code]).output() {
            let text = String::from_utf8_lossy(&out.stdout);
            for para in text.split("\n\n") {
                let p = para.trim();
                if !p.is_empty() && !p.starts_with('#') && !p.starts_with("```") && !p.to_lowercase().starts_with("erroneous code") {
                    result = p.split_whitespace().collect::<Vec<_>>().join(" ");
                    break;
                }
            }
        }
    }
    cache.lock().unwrap().insert(code.to_string(), result.clone());
    result
}

/// Applies a diagnostic's suggested replacements (byte spans into the checked source).
/// With `only_machine_applicable`, keeps only suggestions rustc is certain about.
pub fn apply_suggestions(text: &str, d: &Diagnostic, only_machine_applicable: bool) -> Option<String> {
    let mut edits: Vec<(usize, usize, String)> = vec![];
    for child in d.raw["children"].as_array().into_iter().flatten() {
        for s in child["spans"].as_array().into_iter().flatten() {
            let Some(rep) = s["suggested_replacement"].as_str() else { continue };
            let app = s["suggestion_applicability"].as_str().unwrap_or("");
            if app == "HasPlaceholders" || (only_machine_applicable && app != "MachineApplicable") {
                continue;
            }
            edits.push((s["byte_start"].as_u64()? as usize, s["byte_end"].as_u64()? as usize, rep.to_string()));
        }
    }
    if edits.is_empty() {
        return None;
    }
    edits.sort_by(|a, b| b.0.cmp(&a.0));
    edits.dedup_by(|a, b| a.0 == b.0 && a.1 == b.1);
    let mut bytes = text.as_bytes().to_vec();
    for (start, end, rep) in edits {
        if end > bytes.len() || start > end {
            return None;
        }
        bytes.splice(start..end, rep.bytes());
    }
    String::from_utf8(bytes).ok()
}
