//! Fine-tuning a FLAME base model into Lintless.
//!
//! 1. Read the base run (`<base_run>/config.toml` + its best weights + its tokenizer).
//! 2. Encode the Lintless records with the *base model's* tokenizer (the fine-tune must speak
//!    the same "language" as pre-training).
//! 3. Train with FLAME's unchanged `Trainer`, starting from the base weights. Pause/resume,
//!    checkpoints, validation and ETA all come from FLAME.
//!
//! The run directory is self-contained, so `eval`/`fix` (and even `flame status` /
//! `flame generate`) work on it:
//!
//! ```text
//! runs/<name>/config.toml     FLAME RunConfig (base model architecture + fine-tune [train])
//! runs/<name>/tokenizer.json  copy of the base tokenizer
//! runs/<name>/finetune.toml   frozen Lintless fine-tune config
//! runs/<name>/checkpoints/, best/, metrics.jsonl, sessions.log   (from FLAME's trainer)
//! ```

use crate::collect::read_jsonl;
use crate::sft::{encode_all, is_val, SftData};
use anyhow::{Context, Result};
use candle_core::Device;
use flame::config::{DataConfig, RunConfig, TrainConfig};
use flame::model::Transformer;
use flame::tokenizer::Tokenizer;
use flame::trainer::{TrainOptions, Trainer};
use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct FinetuneConfig {
    /// FLAME run directory of the base model (e.g. "../FLAME/runs/rust-30m-stage2").
    pub base_run: String,
    pub train_file: String,
    pub test_file: String,
    pub epochs: f64,
    pub micro_batch_size: usize,
    #[serde(default = "one")]
    pub grad_accum_steps: usize,
    pub lr: f64,
    #[serde(default)]
    pub min_lr: f64,
    #[serde(default)]
    pub warmup_steps: u64,
    #[serde(default)]
    pub weight_decay: f64,
    #[serde(default = "eval_every")]
    pub eval_every: u64,
    #[serde(default = "eval_batches")]
    pub eval_batches: usize,
    #[serde(default = "log_every")]
    pub log_every: u64,
    #[serde(default = "ckpt")]
    pub checkpoint_every_minutes: f64,
    #[serde(default = "seed")]
    pub seed: u64,
}

fn one() -> usize {
    1
}
fn eval_every() -> u64 {
    200
}
fn eval_batches() -> usize {
    20
}
fn log_every() -> u64 {
    10
}
fn ckpt() -> f64 {
    10.0
}
fn seed() -> u64 {
    42
}

/// The base run's tokenizer path is relative to the FLAME checkout; try it as given, then
/// relative to the FLAME root (two levels above `runs/<name>`).
fn resolve_tokenizer(base_run: &Path, tokenizer: &str) -> Result<PathBuf> {
    let direct = PathBuf::from(tokenizer);
    if direct.exists() {
        return Ok(direct);
    }
    if let Some(root) = base_run.parent().and_then(|p| p.parent()) {
        let p = root.join(tokenizer);
        if p.exists() {
            return Ok(p);
        }
    }
    anyhow::bail!("cannot find the base model's tokenizer {tokenizer:?} (looked relative to the current directory and to the FLAME checkout)")
}

pub fn run(cfg_path: &Path, run_dir: &Path, max_minutes: Option<f64>, steps: Option<u64>, fresh: bool, cpu: bool) -> Result<()> {
    let cfg: FinetuneConfig = flame::config::load_toml(cfg_path)?;
    if fresh && run_dir.exists() {
        let now = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH)?.as_secs();
        let bak = PathBuf::from(format!("{}.bak-{now}", run_dir.display()));
        std::fs::rename(run_dir, &bak)?;
        println!("[lintless] --fresh: moved the old run to {}", bak.display());
    }
    let frozen = run_dir.join("finetune.toml");
    if frozen.exists() {
        let old: FinetuneConfig = flame::config::load_toml(&frozen)?;
        anyhow::ensure!(
            old.base_run == cfg.base_run && old.train_file == cfg.train_file,
            "base_run/train_file differ from the run's frozen {}; use a new --run or --fresh",
            frozen.display()
        );
    }
    std::fs::create_dir_all(run_dir)?;

    // --- base model ---
    let base = PathBuf::from(&cfg.base_run);
    let base_cfg = RunConfig::load(base.join("config.toml"))
        .with_context(|| format!("{} is not a FLAME run directory (train the base model first)", base.display()))?;
    let tok_path = run_dir.join("tokenizer.json");
    if !tok_path.exists() {
        std::fs::copy(resolve_tokenizer(&base, &base_cfg.data.tokenizer)?, &tok_path)?;
    }
    let tok = Tokenizer::load(&tok_path)?;
    anyhow::ensure!(tok.vocab_size() == base_cfg.model.vocab_size, "tokenizer vocab does not match the base model");
    let max_len = base_cfg.model.max_seq_len;

    // --- data ---
    let records = read_jsonl(Path::new(&cfg.train_file))?;
    let (val_recs, train_recs): (Vec<_>, Vec<_>) = records.into_iter().partition(is_val);
    let (train, dropped) = encode_all(&tok, &train_recs, max_len);
    let (val, _) = encode_all(&tok, &val_recs, max_len);
    anyhow::ensure!(!train.is_empty(), "no training examples fit into the base model's context ({max_len} tokens)");
    let avg_len = train.iter().map(|e| e.ids.len()).sum::<usize>() as f64 / train.len() as f64;
    println!(
        "[lintless] {} train / {} val examples, avg {:.0} tokens{}",
        train.len(),
        val.len(),
        avg_len,
        if dropped > 0 { format!(" ({dropped} longer than the {max_len}-token context were skipped)") } else { String::new() }
    );
    let per_step = (cfg.micro_batch_size * cfg.grad_accum_steps) as f64;
    let max_steps = ((train.len() as f64 * cfg.epochs) / per_step).ceil().max(1.0) as u64;

    let train_cfg = TrainConfig {
        seed: cfg.seed,
        micro_batch_size: cfg.micro_batch_size,
        grad_accum_steps: cfg.grad_accum_steps,
        // only used for the tokens/step display; real batches are padded to their longest example
        seq_len: avg_len.round() as usize,
        max_steps,
        lr: cfg.lr,
        min_lr: cfg.min_lr,
        warmup_steps: cfg.warmup_steps,
        weight_decay: cfg.weight_decay,
        beta1: 0.9,
        beta2: 0.95,
        eps: 1e-8,
        grad_clip: 1.0,
        eval_every: cfg.eval_every,
        eval_batches: if val.is_empty() { 0 } else { cfg.eval_batches },
        log_every: cfg.log_every,
        checkpoint_every_minutes: cfg.checkpoint_every_minutes,
        sample_every: 0,
        init_from: None,
    };
    let run_cfg = RunConfig {
        model: base_cfg.model.clone(),
        train: train_cfg.clone(),
        data: DataConfig { tokenizer: tok_path.to_string_lossy().to_string(), dataset_dir: cfg.train_file.clone(), sources: vec![] },
    };
    flame::config::save_toml(&run_cfg, run_dir.join("config.toml"))?;
    flame::config::save_toml(&cfg, &frozen)?;

    // --- model: base weights (the trainer replaces them with the fine-tune checkpoint when resuming) ---
    let device = flame::select_device(cpu)?;
    let (mut varmap, model) = flame::build_transformer(&base_cfg.model, &device, cfg.seed)?;
    let from = flame::checkpoint::load_weights(&base, &mut varmap, true)?;
    println!("[lintless] base weights: {}", from.display());
    let mut data = SftData { train, val, micro_batch_size: cfg.micro_batch_size, grad_accum_steps: cfg.grad_accum_steps, seed: cfg.seed, pad: tok.pad_id() };
    let mut trainer = Trainer {
        model: &model,
        varmap: &mut varmap,
        cfg: &train_cfg,
        run_dir,
        device: &device,
        opts: TrainOptions { max_minutes, session_steps: steps, session_hours: 1.0, quiet: false },
        sampler: None,
    };
    if let flame::trainer::TrainOutcome::Finished { .. } = trainer.run(&mut data)? {
        println!("[lintless] fine-tune finished. Next: lintless eval --run {}", run_dir.display());
    }
    Ok(())
}

/// Loads a fine-tuned (or any FLAME) run: architecture, tokenizer and best weights.
pub fn load_run(run_dir: &Path, device: &Device) -> Result<(Transformer, Tokenizer)> {
    let cfg = RunConfig::load(run_dir.join("config.toml")).with_context(|| format!("{} is not a Lintless run", run_dir.display()))?;
    let tok_path = if run_dir.join("tokenizer.json").exists() { run_dir.join("tokenizer.json") } else { PathBuf::from(&cfg.data.tokenizer) };
    let tok = Tokenizer::load(tok_path)?;
    let (mut vm, model) = flame::build_transformer(&cfg.model, device, cfg.train.seed)?;
    flame::checkpoint::load_weights(run_dir, &mut vm, true)?;
    Ok((model, tok))
}
