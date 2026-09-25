//! # Lintless — a FLAME model fine-tuned to explain and fix Rust compiler errors
//!
//! Pipeline: [`collect`] verified (broken, diagnostic, fixed) samples by mutating compiling
//! code ([`mutations`], [`diagnostics`]) → encode them in the [`prompt`] format ([`sft`]) →
//! fine-tune a FLAME base model with FLAME's trainer ([`finetune`]) → [`evaluate`] by
//! compiling the model's fixes → use it with [`fix`].

pub mod collect;
pub mod diagnostics;
pub mod evaluate;
pub mod finetune;
pub mod fix;
pub mod infer;
pub mod mutations;
pub mod prompt;
pub mod sft;
