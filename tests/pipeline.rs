//! End-to-end checks: data collection is correct, and a FLAME base model can be fine-tuned,
//! paused, resumed and used for evaluation. No GPU or downloads needed (uses `rustc` and a tiny model).

use flame::config::{DataConfig, ModelConfig, RunConfig, TrainConfig};
use flame::tokenizer::Tokenizer;
use lintless::collect::{seed_samples, split, write_jsonl, WindowCfg};
use lintless::diagnostics as dg;
use lintless::evaluate::splice;
use std::path::{Path, PathBuf};

fn seeds() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("seeds")
}

fn tmp(name: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("lintless_test_{name}_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

#[test]
fn seed_samples_are_real_errors_and_reference_fix_restores_the_file() {
    let path = seeds().join("04_struct.rs");
    let original = std::fs::read_to_string(&path).unwrap();
    let recs = seed_samples(&path, 3, WindowCfg::default()).unwrap();
    assert!(recs.len() >= 3);
    for r in &recs {
        assert!(r.code.starts_with('E'), "{}", r.code);
        assert_ne!(r.broken, r.fixed);
        assert!(!r.rendered.contains("lintless-"), "temp path leaked: {}", r.rendered);
        let broken_file = r.broken_file.as_ref().unwrap();
        assert!(!dg::errors(&dg::check_file(broken_file, "x.rs").unwrap()).is_empty());
        let restored = splice(broken_file, r.window, &r.fixed);
        assert_eq!(restored, original);
    }
}

#[test]
fn split_never_shares_files() {
    let dir = tmp("split");
    let mut recs = vec![];
    for f in ["a", "b", "c", "d", "e", "f", "g", "h", "i", "j", "k", "l"] {
        for i in 0..3 {
            let path = seeds().join("01_counter.rs");
            let mut r = seed_samples(&path, 1, WindowCfg::default()).unwrap().remove(0);
            r.file = format!("{f}.rs");
            r.id = format!("{f}{i}");
            recs.push(r);
        }
    }
    write_jsonl(&dir.join("raw.jsonl"), &recs).unwrap();
    let (train, test) = split(&[dir.join("raw.jsonl")], &dir, 0.25).unwrap();
    assert!(train > 0 && test > 0);
    let files = |p: &str| -> std::collections::HashSet<String> {
        lintless::collect::read_jsonl(&dir.join(p)).unwrap().into_iter().map(|r| r.file).collect()
    };
    assert!(files("train.jsonl").is_disjoint(&files("test.jsonl")));
}

#[test]
fn finetune_pauses_resumes_and_evaluates() {
    let dir = tmp("finetune");
    // 1. a tiny "base model" FLAME run (byte tokenizer, random weights)
    let base = dir.join("base");
    std::fs::create_dir_all(&base).unwrap();
    Tokenizer::Byte.save(base.join("tok.json")).unwrap();
    let model = ModelConfig { vocab_size: 258, d_model: 32, n_layers: 1, n_heads: 2, mlp_hidden: 0, max_seq_len: 2048, rope_theta: 10_000.0, norm_eps: 1e-5, tie_embeddings: true };
    let train = TrainConfig { seed: 1, micro_batch_size: 1, grad_accum_steps: 1, seq_len: 8, max_steps: 1, lr: 1e-3, min_lr: 0.0, warmup_steps: 0, weight_decay: 0.0, beta1: 0.9, beta2: 0.95, eps: 1e-8, grad_clip: 1.0, eval_every: 1, eval_batches: 1, log_every: 1, checkpoint_every_minutes: 10.0, sample_every: 0, init_from: None };
    let cfg = RunConfig { model: model.clone(), train, data: DataConfig { tokenizer: base.join("tok.json").to_string_lossy().into(), dataset_dir: "unused".into(), sources: vec![] } };
    flame::config::save_toml(&cfg, base.join("config.toml")).unwrap();
    let (vm, _) = flame::build_transformer(&model, &candle_core::Device::Cpu, 1).unwrap();
    std::fs::create_dir_all(base.join("best")).unwrap();
    vm.save(base.join("best/model.safetensors")).unwrap();

    // 2. data
    let mut recs = seed_samples(&seeds().join("01_counter.rs"), 2, WindowCfg::default()).unwrap();
    recs.extend(seed_samples(&seeds().join("12_closures.rs"), 2, WindowCfg::default()).unwrap());
    write_jsonl(&dir.join("train.jsonl"), &recs).unwrap();
    let ft = format!(
        "base_run = {:?}\ntrain_file = {:?}\ntest_file = {:?}\nepochs = 1\nmicro_batch_size = 2\nlr = 1e-3\neval_every = 2\neval_batches = 1\nlog_every = 1\n",
        base.to_string_lossy(), dir.join("train.jsonl").to_string_lossy(), dir.join("train.jsonl").to_string_lossy()
    );
    std::fs::write(dir.join("ft.toml"), ft).unwrap();

    // 3. fine-tune in two sessions
    let run = dir.join("run");
    flame::control::StopControl::reset_interrupts();
    lintless::finetune::run(&dir.join("ft.toml"), &run, None, Some(1), false, true).unwrap();
    let state = |r: &Path| -> u64 {
        let s: flame::checkpoint::TrainState = serde_json::from_str(&std::fs::read_to_string(r.join("checkpoints/latest/state.json")).unwrap()).unwrap();
        s.step
    };
    assert_eq!(state(&run), 1);
    lintless::finetune::run(&dir.join("ft.toml"), &run, None, None, false, true).unwrap();
    assert!(state(&run) > 1);
    assert!(run.join("tokenizer.json").exists() && run.join("config.toml").exists());

    // 4. the run loads and generates
    let (model, tok) = lintless::finetune::load_run(&run, &candle_core::Device::Cpu).unwrap();
    let fixer = lintless::infer::Fixer { model, tok, device: candle_core::Device::Cpu, max_new_tokens: 4 };
    let (reply, _) = fixer.fix(&recs[0].rendered, &recs[0].broken, &recs[0].location).unwrap();
    assert!(reply.len() <= 4 * 16);
}
