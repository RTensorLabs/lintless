//! The text format Lintless is fine-tuned on. Training, evaluation and `fix` all use these
//! functions: a prompt that differs between training and use silently ruins a fine-tune.
//!
//! FLAME's tokenizer only has `<|endoftext|>` as a special token, so the section markers below
//! are plain text; BPE learns them quickly. One sample looks like:
//!
//! ~~~text
//! <|diagnostic|>
//! error[E0384]: cannot assign twice to immutable variable `count`
//!  --> main.rs:5:13
//! …
//! <|code|> main.rs, lines 1-9
//! ```rust
//! fn main() {
//!     let count = 0;
//! …
//! ```
//! <|fix|>
//! error[E0384]: … Fix: `count` is modified later, so it must be declared mutable …
//! ```rust
//! fn main() {
//!     let mut count = 0;
//! …
//! ```
//! <|endoftext|>
//! ~~~
//!
//! The loss is computed only on the part after `<|fix|>` (the answer) plus the end token.

pub const MAX_DIAGNOSTIC_LINES: usize = 30;

/// Keeps the first `MAX_DIAGNOSTIC_LINES` lines of a compiler message (long notes add little).
pub fn trim_diagnostic(rendered: &str) -> String {
    let lines: Vec<&str> = rendered.lines().collect();
    if lines.len() <= MAX_DIAGNOSTIC_LINES {
        rendered.trim_end().to_string()
    } else {
        format!("{}\n…", lines[..MAX_DIAGNOSTIC_LINES].join("\n"))
    }
}

pub fn prompt(rendered: &str, broken: &str, location: &str) -> String {
    format!("<|diagnostic|>\n{}\n<|code|> {}\n```rust\n{}\n```\n<|fix|>\n", trim_diagnostic(rendered), location, broken.trim_end_matches('\n'))
}

pub fn answer(explanation: &str, fixed: &str) -> String {
    format!("{}\n```rust\n{}\n```\n", explanation.trim(), fixed.trim_end_matches('\n'))
}

/// The first ```rust block of a reply.
pub fn extract_code(reply: &str) -> Option<String> {
    let start = reply.find("```rust\n")? + "```rust\n".len();
    let end = reply[start..].find("```")? + start;
    Some(reply[start..end].trim_end_matches('\n').to_string())
}

pub fn build_explanation(code: &str, message: &str, hint: &str, explain: &str) -> String {
    let mut s = if code.is_empty() { format!("error: {message}.") } else { format!("error[{code}]: {message}.") };
    if !explain.is_empty() {
        s.push(' ');
        s.push_str(explain);
    }
    s.push_str(" Fix: ");
    s.push_str(hint);
    s
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn answer_roundtrip() {
        let a = answer("E0384 because…", "let mut x = 1;\n");
        assert_eq!(extract_code(&a).unwrap(), "let mut x = 1;");
        let p = prompt("error[E0384]: x", "let x = 1;", "a.rs, lines 1-1");
        assert!(p.ends_with("<|fix|>\n"));
        assert!(extract_code(&p).is_some());
    }
}
