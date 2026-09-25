//! `lintless fix FILE.rs`: explain and fix the first compiler error in a file.

use crate::collect::{window_for, WindowCfg};
use crate::diagnostics as dg;
use crate::evaluate::splice;
use crate::infer::Fixer;
use anyhow::Result;
use std::path::Path;

pub fn fix_file(fixer: &Fixer, path: &Path, cargo_dir: Option<&Path>, apply: bool) -> Result<()> {
    let text = std::fs::read_to_string(path)?;
    let name = path.file_name().unwrap().to_string_lossy().to_string();
    let check = |t: &str| -> Result<Vec<dg::Diagnostic>> {
        Ok(match cargo_dir {
            Some(dir) => dg::errors(&dg::check_cargo(dir, false, None)?).into_iter().filter(|d| d.file.ends_with(&name)).collect(),
            None => dg::errors(&dg::check_file(t, &name)?),
        })
    };
    let errs = check(&text)?;
    let Some(d) = errs.first() else {
        println!("no compiler errors: nothing to fix");
        return Ok(());
    };
    let lines: Vec<&str> = text.split('\n').collect();
    let (lo, hi) = window_for(lines.len(), d.line_start, d.line_end, WindowCfg::default());
    let location = format!("{name}, lines {}-{}", lo + 1, hi);
    println!("{}\n", d.rendered);
    let (reply, code) = fixer.fix(&d.rendered, &lines[lo..hi].join("\n"), &location)?;
    println!("── Lintless ──\n{reply}");
    if apply {
        let Some(code) = code else {
            println!("(no code block in the reply; nothing applied)");
            return Ok(());
        };
        let backup = path.with_extension("rs.bak");
        std::fs::copy(path, &backup)?;
        let new_text = splice(&text, [lo, hi], &code);
        std::fs::write(path, &new_text)?;
        let remaining = check(&new_text)?.len();
        println!("\napplied to {} (backup: {}); {} error(s) remain", path.display(), backup.display(), remaining);
    }
    Ok(())
}
