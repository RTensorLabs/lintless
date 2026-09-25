//! Generating a fix with a fine-tuned model (greedy decoding until `<|endoftext|>`).

use crate::prompt::{extract_code, prompt};
use anyhow::Result;
use candle_core::Device;
use flame::generate::{generate, SampleOptions};
use flame::model::{LanguageModel, Transformer};
use flame::tokenizer::Tokenizer;

pub struct Fixer {
    pub model: Transformer,
    pub tok: Tokenizer,
    pub device: Device,
    pub max_new_tokens: usize,
}

impl Fixer {
    /// Returns (full reply, extracted fixed code).
    pub fn fix(&self, rendered: &str, broken: &str, location: &str) -> Result<(String, Option<String>)> {
        let ids = self.tok.encode(&prompt(rendered, broken, location));
        let room = self.model.max_seq_len().saturating_sub(ids.len());
        let opts = SampleOptions { max_new_tokens: self.max_new_tokens.min(room.max(64)), temperature: 0.0, top_k: 0, seed: 0, stop_token: Some(self.tok.eos_id()) };
        let out = generate(&self.model, &ids, &opts, &self.device)?;
        let reply = self.tok.decode(&out);
        let code = extract_code(&reply);
        Ok((reply, code))
    }
}
