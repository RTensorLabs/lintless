//! Supervised fine-tuning data: records → token ids with a loss mask → FLAME batches.
//!
//! Each example is `prompt + answer + <|endoftext|>`. The mask is 1 only on answer tokens (and
//! the end token): the model learns to *write fixes*, not to predict compiler output.
//! Batches are padded to the longest example in the batch (not to the full context), which
//! saves a lot of compute because most samples are much shorter than 1024 tokens.
//!
//! Order: each epoch is a shuffle seeded by `(seed, epoch)`, and the examples of a micro-batch
//! are a pure function of `(step, micro)`. So, as in FLAME, pause/resume is exact.

use crate::collect::{fnv1a, Record};
use crate::prompt::{answer, prompt};
use anyhow::Result;
use candle_core::{Device, Tensor};
use flame::data::{Batch, BatchSource};
use flame::tokenizer::Tokenizer;
use rand::{rngs::StdRng, seq::SliceRandom, SeedableRng};

#[derive(Debug, Clone)]
pub struct Example {
    pub ids: Vec<u32>,
    /// Index of the first answer token in `ids`.
    pub answer_start: usize,
}

pub fn encode(tok: &Tokenizer, r: &Record) -> Example {
    let mut ids = tok.encode(&prompt(&r.rendered, &r.broken, &r.location));
    let answer_start = ids.len();
    ids.extend(tok.encode(&answer(&r.explanation, &r.fixed)));
    ids.push(tok.eos_id());
    Example { ids, answer_start }
}

/// Encodes records, dropping those longer than the model's context. Returns (examples, dropped).
pub fn encode_all(tok: &Tokenizer, records: &[Record], max_seq_len: usize) -> (Vec<Example>, usize) {
    let mut out = vec![];
    let mut dropped = 0;
    for r in records {
        let ex = encode(tok, r);
        if ex.ids.len() > max_seq_len + 1 {
            dropped += 1;
        } else {
            out.push(ex);
        }
    }
    (out, dropped)
}

/// Deterministic ~5% validation slice of the training records (by id), so the test set is
/// never used for choosing the best checkpoint.
pub fn is_val(r: &Record) -> bool {
    fnv1a(&r.id).is_multiple_of(20)
}

pub fn make_batch(examples: &[&Example], pad: u32, device: &Device) -> Result<Batch> {
    let t = examples.iter().map(|e| e.ids.len() - 1).max().unwrap_or(1);
    let b = examples.len();
    let mut inp = vec![pad; b * t];
    let mut tgt = vec![pad; b * t];
    let mut mask = vec![0f32; b * t];
    for (i, e) in examples.iter().enumerate() {
        for p in 0..e.ids.len() - 1 {
            inp[i * t + p] = e.ids[p];
            tgt[i * t + p] = e.ids[p + 1];
            if p + 1 >= e.answer_start {
                mask[i * t + p] = 1.0;
            }
        }
    }
    Ok(Batch {
        input: Tensor::from_vec(inp, (b, t), device)?,
        target: Tensor::from_vec(tgt, (b, t), device)?,
        mask: Some(Tensor::from_vec(mask, (b, t), device)?),
    })
}

pub struct SftData {
    pub train: Vec<Example>,
    pub val: Vec<Example>,
    pub micro_batch_size: usize,
    pub grad_accum_steps: usize,
    pub seed: u64,
    pub pad: u32,
}

impl SftData {
    fn permutation(&self, epoch: u64) -> Vec<usize> {
        let mut idx: Vec<usize> = (0..self.train.len()).collect();
        idx.shuffle(&mut StdRng::seed_from_u64(self.seed ^ epoch.wrapping_mul(0x9E37_79B9_7F4A_7C15)));
        idx
    }
}

impl BatchSource for SftData {
    fn train_batch(&mut self, step: u64, micro: usize, device: &Device) -> Result<Batch> {
        let n = self.train.len() as u64;
        let first = (step * self.grad_accum_steps as u64 + micro as u64) * self.micro_batch_size as u64;
        let mut cached: Option<(u64, Vec<usize>)> = None;
        let mut picked = Vec::with_capacity(self.micro_batch_size);
        for k in 0..self.micro_batch_size as u64 {
            let g = first + k;
            let epoch = g / n;
            if cached.as_ref().is_none_or(|(e, _)| *e != epoch) {
                cached = Some((epoch, self.permutation(epoch)));
            }
            picked.push(&self.train[cached.as_ref().unwrap().1[(g % n) as usize]]);
        }
        make_batch(&picked, self.pad, device)
    }

    fn val_batches(&mut self, n: usize, device: &Device) -> Result<Vec<Batch>> {
        let refs: Vec<&Example> = self.val.iter().collect();
        refs.chunks(self.micro_batch_size).take(n).map(|c| make_batch(c, self.pad, device)).collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mask_covers_answer_only() {
        let ex = Example { ids: vec![10, 11, 12, 20, 21, 256], answer_start: 3 };
        let b = make_batch(&[&ex], 257, &Device::Cpu).unwrap();
        let mask: Vec<f32> = b.mask.unwrap().flatten_all().unwrap().to_vec1().unwrap();
        // position p predicts ids[p+1]; answer tokens are ids[3..] → positions 2, 3, 4
        assert_eq!(mask, vec![0., 0., 1., 1., 1.]);
    }

    #[test]
    fn batches_are_deterministic_and_cover_epochs() {
        let train: Vec<Example> = (0..10).map(|i| Example { ids: vec![i, i + 1, 256], answer_start: 1 }).collect();
        let mut d = SftData { train, val: vec![], micro_batch_size: 2, grad_accum_steps: 1, seed: 1, pad: 257 };
        let first: Vec<u32> = (0..5).flat_map(|s| d.train_batch(s, 0, &Device::Cpu).unwrap().input.flatten_all().unwrap().to_vec1::<u32>().unwrap()).collect();
        let again: Vec<u32> = (0..5).flat_map(|s| d.train_batch(s, 0, &Device::Cpu).unwrap().input.flatten_all().unwrap().to_vec1::<u32>().unwrap()).collect();
        assert_eq!(first, again);
        // 5 steps × 2 = one full epoch: every example exactly once
        let mut starts: Vec<u32> = first.chunks(2).map(|c| c[0]).collect();
        starts.sort();
        assert_eq!(starts, (0..10).collect::<Vec<u32>>());
    }
}
