//! Compile-based evaluation on the held-out test set.
//!
//! Per sample:
//! * `compiles`: the model's fixed window, spliced back into the broken file, type-checks
//!   (seed samples; the objective metric);
//! * `exact`: the fix equals the original code (whitespace-normalised);
//! * `code_named`: the reply mentions the right error code;
//! * `has_code`: the reply contains a ```rust block.
//!
//! **Baseline: rustc's own suggestions.** For the same samples we apply the compiler's
//! suggested edits (`help: consider …`) and compile. Lintless is only useful where it beats that.

use crate::collect::Record;
use crate::diagnostics as dg;
use crate::infer::Fixer;
use anyhow::Result;
use serde_json::json;
use std::collections::BTreeMap;
use std::io::Write;
use std::path::Path;

pub fn splice(file: &str, window: [usize; 2], code: &str) -> String {
    let lines: Vec<&str> = file.split('\n').collect();
    let (lo, hi) = (window[0].min(lines.len()), window[1].min(lines.len()));
    let mut out: Vec<&str> = lines[..lo].to_vec();
    out.extend(code.split('\n'));
    out.extend(&lines[hi..]);
    out.join("\n")
}

fn norm(s: &str) -> String {
    s.trim().lines().map(|l| l.trim_end()).collect::<Vec<_>>().join("\n")
}

fn compiles(src: &str) -> bool {
    dg::check_file(src, "main.rs").map(|d| dg::errors(&d).is_empty()).unwrap_or(false)
}

/// Does applying rustc's suggestions (the compiler's own fix) make the file compile?
pub fn rustc_baseline(r: &Record) -> Option<bool> {
    let file = r.broken_file.as_ref()?;
    let diags = dg::check_file(file, "main.rs").ok()?;
    let first = dg::errors(&diags).into_iter().next()?;
    Some(dg::apply_suggestions(file, &first, false).map(|fixed| compiles(&fixed)).unwrap_or(false))
}

#[derive(Default, Clone)]
struct Agg {
    n: usize,
    compiles: usize,
    compile_n: usize,
    rustc: usize,
    rustc_n: usize,
    exact: usize,
    named: usize,
    has_code: usize,
}

fn pct(a: usize, n: usize) -> String {
    if n == 0 {
        "–".into()
    } else {
        format!("{:.1}%", 100.0 * a as f64 / n as f64)
    }
}

pub fn evaluate(fixer: &Fixer, records: &[Record], out_dir: &Path) -> Result<()> {
    std::fs::create_dir_all(out_dir)?;
    let mut f = std::io::BufWriter::new(std::fs::File::create(out_dir.join("eval.jsonl"))?);
    let mut total = Agg::default();
    let mut by_code: BTreeMap<String, Agg> = BTreeMap::new();
    let t0 = std::time::Instant::now();
    for (i, r) in records.iter().enumerate() {
        let (reply, code) = fixer.fix(&r.rendered, &r.broken, &r.location)?;
        let c = match (&code, &r.broken_file) {
            (Some(code), Some(file)) => Some(compiles(&splice(file, r.window, code))),
            _ => None,
        };
        let base = rustc_baseline(r);
        let exact = code.as_ref().is_some_and(|c| norm(c) == norm(&r.fixed));
        let named = !r.code.is_empty() && reply.contains(&r.code);
        for a in [&mut total, by_code.entry(r.code.clone()).or_default()] {
            a.n += 1;
            a.exact += exact as usize;
            a.named += named as usize;
            a.has_code += code.is_some() as usize;
            if r.broken_file.is_some() {
                a.compile_n += 1;
                a.compiles += c.unwrap_or(false) as usize;
            }
            if let Some(b) = base {
                a.rustc_n += 1;
                a.rustc += b as usize;
            }
        }
        writeln!(f, "{}", json!({"id": r.id, "code": r.code, "mutation": r.mutation, "compiles": c, "rustc_baseline": base,
            "exact": exact, "code_named": named, "has_code": code.is_some(), "reply": reply}))?;
        if (i + 1) % 10 == 0 {
            println!("  {}/{} ({:.1} s/sample)", i + 1, records.len(), t0.elapsed().as_secs_f64() / (i + 1) as f64);
        }
    }
    let row = |name: &str, a: &Agg| {
        format!("| {name} | {} | {} | {} | {} | {} |", a.n, pct(a.compiles, a.compile_n), pct(a.rustc, a.rustc_n), pct(a.exact, a.n), pct(a.named, a.n))
    };
    let mut table = vec!["| code | n | Lintless compiles | rustc-suggestion compiles | exact | code named |".to_string(), "|---|---:|---:|---:|---:|---:|".to_string()];
    table.push(row("**all**", &total));
    for (k, a) in &by_code {
        table.push(row(if k.is_empty() { "-" } else { k }, a));
    }
    let table = table.join("\n");
    println!("\n{table}");
    std::fs::write(out_dir.join("summary.md"), format!("{table}\n"))?;
    println!("\nsaved {}/eval.jsonl and summary.md", out_dir.display());
    Ok(())
}
