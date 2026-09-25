//! Dataset collection and the train/test split.
//!
//! Sources (all produce the same [`Record`]):
//! * **seeds**: standalone `.rs` programs; each mutation is checked with `rustc`
//!   (fast, and evaluation can re-compile fixes because the whole broken file is stored);
//! * **project**: a cargo project; mutations are applied in a scratch copy and checked with
//!   `cargo check` (real-world code, slower);
//! * **clippy**: clippy warnings whose suggestions are machine-applicable (the suggestion is the fix).

use crate::diagnostics::{self as dg, Diagnostic};
use crate::mutations::all_mutations;
use crate::prompt::build_explanation;
use anyhow::{Context, Result};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use std::io::{BufRead, Write};
use std::path::{Path, PathBuf};

/// How much code the model sees. Small windows keep samples inside the base model's context.
#[derive(Debug, Clone, Copy)]
pub struct WindowCfg {
    /// Files up to this many lines are shown whole.
    pub whole_file: usize,
    /// Otherwise: this many lines before and after the error.
    pub context: usize,
}

impl Default for WindowCfg {
    fn default() -> Self {
        Self { whole_file: 20, context: 8 }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Record {
    pub id: String,
    pub source: String,
    pub mutation: String,
    pub code: String,
    pub message: String,
    pub rendered: String,
    pub broken: String,
    pub fixed: String,
    pub explanation: String,
    pub location: String,
    pub file: String,
    /// 0-based line range [start, end) of the window inside the file.
    pub window: [usize; 2],
    /// The whole broken file (seed samples only) so evaluation can splice a fix in and compile.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub broken_file: Option<String>,
}

/// FNV-1a: a tiny stable hash (std's hasher is not guaranteed stable across Rust versions).
pub fn fnv1a(s: &str) -> u64 {
    let mut h: u64 = 0xcbf29ce484222325;
    for b in s.bytes() {
        h ^= b as u64;
        h = h.wrapping_mul(0x100000001b3);
    }
    h
}

pub fn window_for(n_lines: usize, line_start: usize, line_end: usize, w: WindowCfg) -> (usize, usize) {
    if n_lines <= w.whole_file {
        return (0, n_lines);
    }
    let lo = line_start.max(1).saturating_sub(1).saturating_sub(w.context);
    let hi = (line_end.max(line_start).max(1) + w.context).min(n_lines);
    (lo, hi)
}

#[allow(clippy::too_many_arguments)]
pub fn make_record(source: &str, mutation: &str, d: &Diagnostic, fixed_lines: &[String], broken_lines: &[String], file: &str, hint: &str, w: WindowCfg) -> Record {
    let (lo, hi) = window_for(fixed_lines.len(), d.line_start, d.line_end, w);
    let broken = broken_lines[lo..hi].join("\n");
    let fixed = fixed_lines[lo..hi].join("\n");
    let name = Path::new(file).file_name().map(|s| s.to_string_lossy().to_string()).unwrap_or_else(|| file.to_string());
    Record {
        id: format!("{:016x}", fnv1a(&format!("{file}|{mutation}|{broken}"))),
        source: source.into(),
        mutation: mutation.into(),
        code: d.code.clone(),
        message: d.message.clone(),
        rendered: d.rendered.clone(),
        broken,
        fixed,
        explanation: build_explanation(&d.code, &d.message, hint, &dg::explain(&d.code)),
        location: format!("{name}, lines {}-{}", lo + 1, hi),
        file: file.into(),
        window: [lo, hi],
        broken_file: None,
    }
}

fn split_lines(text: &str) -> Vec<String> {
    text.split('\n').map(String::from).collect()
}

pub fn seed_samples(path: &Path, per_operator: usize, w: WindowCfg) -> Result<Vec<Record>> {
    let text = std::fs::read_to_string(path)?;
    let name = path.file_name().unwrap().to_string_lossy().to_string();
    if !dg::errors(&dg::check_file(&text, &name)?).is_empty() {
        eprintln!("  skip {} (does not compile on its own)", path.display());
        return Ok(vec![]);
    }
    let lines = split_lines(&text);
    let mut out = vec![];
    for mu in all_mutations(&lines, per_operator) {
        let mut broken = lines.clone();
        broken[mu.line] = mu.new_line.clone();
        let broken_text = broken.join("\n");
        let errs = dg::errors(&dg::check_file(&broken_text, &name)?);
        let Some(first) = errs.first() else { continue }; // still compiles → not an example
        let mut r = make_record("seed", mu.name, first, &lines, &broken, &path.to_string_lossy(), &mu.hint, w);
        r.broken_file = Some(broken_text);
        out.push(r);
    }
    Ok(out)
}

pub fn write_jsonl(path: &Path, records: &[Record]) -> Result<()> {
    if let Some(p) = path.parent() {
        std::fs::create_dir_all(p)?;
    }
    let mut f = std::io::BufWriter::new(std::fs::File::create(path)?);
    for r in records {
        writeln!(f, "{}", serde_json::to_string(r)?)?;
    }
    Ok(())
}

pub fn read_jsonl(path: &Path) -> Result<Vec<Record>> {
    let f = std::io::BufReader::new(std::fs::File::open(path).with_context(|| format!("opening {}", path.display()))?);
    f.lines().filter(|l| l.as_ref().map(|l| !l.trim().is_empty()).unwrap_or(true)).map(|l| Ok(serde_json::from_str(&l?)?)).collect()
}

pub fn collect_seeds(dir: &Path, out: &Path, per_operator: usize, w: WindowCfg) -> Result<usize> {
    let mut files: Vec<PathBuf> = walkdir::WalkDir::new(dir)
        .into_iter()
        .filter_map(|e| e.ok())
        .map(|e| e.into_path())
        .filter(|p| p.extension().is_some_and(|x| x == "rs"))
        .collect();
    files.sort();
    anyhow::ensure!(!files.is_empty(), "no .rs files under {}", dir.display());
    let t0 = std::time::Instant::now();
    let per_file: Vec<(PathBuf, Vec<Record>)> = files.par_iter().map(|f| (f.clone(), seed_samples(f, per_operator, w).unwrap_or_default())).collect();
    let mut all = vec![];
    for (f, recs) in per_file {
        println!("  {}: {} samples", f.file_name().unwrap().to_string_lossy(), recs.len());
        all.extend(recs);
    }
    write_jsonl(out, &all)?;
    println!("wrote {} samples from {} files to {} in {:.1}s", all.len(), files.len(), out.display(), t0.elapsed().as_secs_f64());
    Ok(all.len())
}

fn copy_project(src: &Path, dst: &Path) -> Result<()> {
    for e in walkdir::WalkDir::new(src).into_iter().filter_entry(|e| {
        let n = e.file_name().to_string_lossy();
        n != "target" && n != ".git"
    }) {
        let e = e?;
        let rel = e.path().strip_prefix(src)?;
        let to = dst.join(rel);
        if e.file_type().is_dir() {
            std::fs::create_dir_all(&to)?;
        } else if e.file_type().is_file() {
            std::fs::copy(e.path(), &to)?;
        }
    }
    Ok(())
}

pub fn collect_project(project: &Path, out: &Path, per_operator: usize, max_samples: usize, w: WindowCfg) -> Result<usize> {
    let src = project.canonicalize()?;
    anyhow::ensure!(src.join("Cargo.toml").exists(), "{} is not a cargo project", src.display());
    let work = std::env::temp_dir().join(format!("lintless-project-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&work);
    copy_project(&src, &work)?;
    // a persistent target dir makes every check after the first incremental
    let target = src.join("target").join("lintless-check");
    anyhow::ensure!(dg::errors(&dg::check_cargo(&work, false, Some(&target))?).is_empty(), "the project does not compile cleanly; fix it first");
    let t0 = std::time::Instant::now();
    let mut records = vec![];
    let mut files: Vec<PathBuf> = walkdir::WalkDir::new(&work).into_iter().filter_map(|e| e.ok()).map(|e| e.into_path()).filter(|p| p.extension().is_some_and(|x| x == "rs")).collect();
    files.sort();
    'outer: for rs in files {
        let original = std::fs::read_to_string(&rs)?;
        let lines = split_lines(&original);
        let rel = rs.strip_prefix(&work)?.to_string_lossy().to_string();
        for mu in all_mutations(&lines, per_operator) {
            if records.len() >= max_samples {
                break 'outer;
            }
            let mut broken = lines.clone();
            broken[mu.line] = mu.new_line.clone();
            std::fs::write(&rs, broken.join("\n"))?;
            let diags = dg::check_cargo(&work, false, Some(&target));
            std::fs::write(&rs, &original)?; // always restore
            let name = rs.file_name().unwrap().to_string_lossy().to_string();
            if let Some(d) = dg::errors(&diags?).into_iter().find(|d| d.file.ends_with(&name)) {
                records.push(make_record("project", mu.name, &d, &lines, &broken, &rel, &mu.hint, w));
                if records.len() % 25 == 0 {
                    println!("  {} samples ({:.0}s)", records.len(), t0.elapsed().as_secs_f64());
                }
            }
        }
    }
    let _ = std::fs::remove_dir_all(&work);
    write_jsonl(out, &records)?;
    println!("wrote {} samples to {} in {:.0}s", records.len(), out.display(), t0.elapsed().as_secs_f64());
    Ok(records.len())
}

pub fn collect_clippy(project: &Path, out: &Path, w: WindowCfg) -> Result<usize> {
    let root = project.canonicalize()?;
    let diags = dg::check_cargo(&root, true, None)?;
    let mut records = vec![];
    for d in diags.iter().filter(|d| d.level == "warning" && d.code.starts_with("clippy::")) {
        let path = root.join(&d.file);
        let Ok(text) = std::fs::read_to_string(&path) else { continue };
        let Some(fixed) = dg::apply_suggestions(&text, d, true) else { continue };
        let (lines, fixed_lines) = (split_lines(&text), split_lines(&fixed));
        if lines.len() != fixed_lines.len() {
            continue; // keep line-preserving fixes so windows line up
        }
        let hint = d.raw["children"][0]["message"].as_str().unwrap_or("apply clippy's suggestion").to_string();
        records.push(make_record("clippy", &d.code, d, &fixed_lines, &lines, &d.file, &hint, w));
    }
    write_jsonl(out, &records)?;
    println!("wrote {} clippy samples to {}", records.len(), out.display());
    Ok(records.len())
}

/// Merges raw files (dropping duplicate ids) and splits train/test **by source file**,
/// so the test set only contains code the model never saw.
pub fn split(inputs: &[PathBuf], out_dir: &Path, test_fraction: f64) -> Result<(usize, usize)> {
    let mut seen = std::collections::HashSet::new();
    let mut records = vec![];
    for p in inputs {
        for r in read_jsonl(p)? {
            if seen.insert(r.id.clone()) {
                records.push(r);
            }
        }
    }
    let buckets = if test_fraction > 0.0 { (1.0 / test_fraction).round().max(2.0) as u64 } else { u64::MAX };
    let is_test = |file: &str| fnv1a(&format!("lintless|{file}")).is_multiple_of(buckets);
    let (mut test, mut train): (Vec<Record>, Vec<Record>) = records.iter().cloned().partition(|r| is_test(&r.file));
    if test.is_empty() && records.len() > 10 {
        // tiny corpora: make sure there is something to evaluate on
        let mut files: Vec<String> = records.iter().map(|r| r.file.clone()).collect();
        files.sort();
        files.dedup();
        let held: std::collections::HashSet<String> = files.iter().step_by(buckets.min(10) as usize).cloned().collect();
        (test, train) = records.into_iter().partition(|r| held.contains(&r.file));
    }
    write_jsonl(&out_dir.join("train.jsonl"), &train)?;
    write_jsonl(&out_dir.join("test.jsonl"), &test)?;
    let mut codes: std::collections::BTreeMap<&str, usize> = Default::default();
    for r in &train {
        *codes.entry(r.code.as_str()).or_default() += 1;
    }
    let mut top: Vec<_> = codes.into_iter().collect();
    top.sort_by(|a, b| b.1.cmp(&a.1));
    println!("train: {}  test: {}  (test files never appear in train)", train.len(), test.len());
    println!("error codes in train: {}", top.iter().take(12).map(|(c, n)| format!("{c}×{n}")).collect::<Vec<_>>().join(", "));
    Ok((train.len(), test.len()))
}
