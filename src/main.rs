//! `lintless`: build data, fine-tune a FLAME model, evaluate it, and fix Rust files.
//! Run `lintless --help` or `lintless <command> --help`.

use anyhow::Result;
use clap::{Parser, Subcommand};
use lintless::collect::{self, WindowCfg};
use lintless::infer::Fixer;
use std::path::PathBuf;

#[derive(Parser)]
#[command(name = "lintless", version, about = "A FLAME model fine-tuned to explain and fix Rust compiler errors")]
struct Cli {
    #[command(subcommand)]
    cmd: Cmd,
}

#[derive(clap::Args, Clone, Copy)]
struct Window {
    /// Files up to this many lines are shown to the model whole.
    #[arg(long, default_value_t = 20)]
    whole_file: usize,
    /// Otherwise, this many lines of context around the error.
    #[arg(long, default_value_t = 8)]
    context: usize,
}

impl From<Window> for WindowCfg {
    fn from(w: Window) -> Self {
        WindowCfg { whole_file: w.whole_file, context: w.context }
    }
}

#[derive(Subcommand)]
enum Cmd {
    /// Mutate standalone .rs programs and record the rustc errors.
    CollectSeeds {
        #[arg(long, default_value = "seeds")]
        seeds: PathBuf,
        #[arg(long, default_value = "data/raw/seeds.jsonl")]
        out: PathBuf,
        #[arg(long, default_value_t = 6)]
        per_operator: usize,
        #[command(flatten)]
        window: Window,
    },
    /// Mutate a cargo project (in a scratch copy) and record `cargo check` errors.
    CollectProject {
        project: PathBuf,
        #[arg(long)]
        out: PathBuf,
        #[arg(long, default_value_t = 3)]
        per_operator: usize,
        #[arg(long, default_value_t = 2000)]
        max_samples: usize,
        #[command(flatten)]
        window: Window,
    },
    /// Clippy lints with machine-applicable fixes from a cargo project.
    CollectClippy {
        project: PathBuf,
        #[arg(long)]
        out: PathBuf,
        #[command(flatten)]
        window: Window,
    },
    /// Merge raw files and split train/test by source file.
    Split {
        #[arg(required = true, num_args = 1..)]
        inputs: Vec<PathBuf>,
        #[arg(long, default_value = "data")]
        out: PathBuf,
        #[arg(long, default_value_t = 0.1)]
        test_fraction: f64,
    },
    /// Fine-tune a FLAME base model (pausable: Ctrl+C / --max-minutes / PAUSE file; rerun to resume).
    Train {
        #[arg(long, default_value = "configs/finetune-30m.toml")]
        config: PathBuf,
        #[arg(long, default_value = "runs/lintless-30m")]
        run: PathBuf,
        #[arg(long)]
        max_minutes: Option<f64>,
        #[arg(long)]
        steps: Option<u64>,
        #[arg(long)]
        fresh: bool,
        #[arg(long)]
        cpu: bool,
    },
    /// Evaluate on the test set: does the fix compile? (compared with rustc's own suggestions)
    Eval {
        #[arg(long, default_value = "runs/lintless-30m")]
        run: PathBuf,
        #[arg(long, default_value = "data/test.jsonl")]
        test: PathBuf,
        #[arg(long)]
        limit: Option<usize>,
        #[arg(long, default_value_t = 512)]
        max_new_tokens: usize,
        #[arg(long)]
        cpu: bool,
    },
    /// Explain and fix the first compiler error in a Rust file.
    Fix {
        file: PathBuf,
        #[arg(long, default_value = "runs/lintless-30m")]
        run: PathBuf,
        /// Check with `cargo check` in this project instead of plain rustc.
        #[arg(long)]
        cargo_dir: Option<PathBuf>,
        /// Write the fix into the file (a .rs.bak backup is kept).
        #[arg(long)]
        apply: bool,
        #[arg(long, default_value_t = 512)]
        max_new_tokens: usize,
        #[arg(long)]
        cpu: bool,
    },
}

fn fixer(run: &std::path::Path, max_new_tokens: usize, cpu: bool) -> Result<Fixer> {
    let device = flame::select_device(cpu)?;
    let (model, tok) = lintless::finetune::load_run(run, &device)?;
    Ok(Fixer { model, tok, device, max_new_tokens })
}

fn main() -> Result<()> {
    match Cli::parse().cmd {
        Cmd::CollectSeeds { seeds, out, per_operator, window } => {
            collect::collect_seeds(&seeds, &out, per_operator, window.into())?;
        }
        Cmd::CollectProject { project, out, per_operator, max_samples, window } => {
            collect::collect_project(&project, &out, per_operator, max_samples, window.into())?;
        }
        Cmd::CollectClippy { project, out, window } => {
            collect::collect_clippy(&project, &out, window.into())?;
        }
        Cmd::Split { inputs, out, test_fraction } => {
            collect::split(&inputs, &out, test_fraction)?;
        }
        Cmd::Train { config, run, max_minutes, steps, fresh, cpu } => {
            lintless::finetune::run(&config, &run, max_minutes, steps, fresh, cpu)?;
        }
        Cmd::Eval { run, test, limit, max_new_tokens, cpu } => {
            let f = fixer(&run, max_new_tokens, cpu)?;
            let mut records = collect::read_jsonl(&test)?;
            if let Some(n) = limit {
                records.truncate(n);
            }
            lintless::evaluate::evaluate(&f, &records, &run.join("eval"))?;
        }
        Cmd::Fix { file, run, cargo_dir, apply, max_new_tokens, cpu } => {
            let f = fixer(&run, max_new_tokens, cpu)?;
            lintless::fix::fix_file(&f, &file, cargo_dir.as_deref(), apply)?;
        }
    }
    Ok(())
}
