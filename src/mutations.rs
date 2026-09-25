//! Mutation operators: turn *correct* Rust into code with a realistic mistake.
//!
//! This is how Lintless gets training data without labelling: break compiling code the way
//! people really break it, let rustc produce the diagnostic, and the original code is the fix.
//! Every operator changes exactly one line and never adds or removes lines, so the broken and
//! fixed code line up (evaluation relies on that to splice a fix back in and compile it).

use regex::Regex;
use std::sync::OnceLock;

#[derive(Debug, Clone)]
pub struct Mutation {
    pub name: &'static str,
    pub line: usize,
    pub new_line: String,
    /// How to fix it, in words; becomes the "Fix:" part of the training explanation.
    pub hint: String,
}

type Operator = fn(&[String]) -> Vec<Mutation>;

/// All operators, by name.
pub const OPERATORS: &[(&str, Operator)] = &[
    ("remove_mut", remove_mut),
    ("remove_mut_self", remove_mut_self),
    ("mut_borrow_to_shared", mut_borrow_to_shared),
    ("drop_borrow_in_call", drop_borrow_in_call),
    ("drop_clone", drop_clone),
    ("string_from_to_literal", string_from_to_literal),
    ("drop_to_string", drop_to_string),
    ("remove_question_mark", remove_question_mark),
    ("typo_identifier", typo_identifier),
    ("remove_use", remove_use),
    ("int_type_swap", int_type_swap),
    ("iterate_by_value", iterate_by_value),
    ("remove_ok_wrapper", remove_ok_wrapper),
];

fn re(cell: &'static OnceLock<Regex>, pattern: &str) -> &'static Regex {
    cell.get_or_init(|| Regex::new(pattern).unwrap())
}

/// Lines that are code (not blank, comments or attributes).
fn code_lines(lines: &[String]) -> impl Iterator<Item = (usize, &String)> {
    lines.iter().enumerate().filter(|(_, l)| {
        let s = l.trim();
        !(s.is_empty() || s.starts_with("//") || s.starts_with("#["))
    })
}

fn m(name: &'static str, line: usize, new_line: String, hint: String) -> Mutation {
    Mutation { name, line, new_line, hint }
}

fn remove_mut(lines: &[String]) -> Vec<Mutation> {
    static R: OnceLock<Regex> = OnceLock::new();
    code_lines(lines)
        .filter_map(|(i, l)| {
            let c = re(&R, r"\blet mut (\w+)").captures(l)?;
            Some(m("remove_mut", i, l.replacen("let mut ", "let ", 1),
                format!("`{0}` is modified later, so it must be declared mutable: `let mut {0}`.", &c[1])))
        })
        .collect()
}

fn remove_mut_self(lines: &[String]) -> Vec<Mutation> {
    code_lines(lines)
        .filter(|(_, l)| l.contains("&mut self"))
        .map(|(i, l)| m("remove_mut_self", i, l.replacen("&mut self", "&self", 1),
            "this method modifies the value, so it must take `&mut self` instead of `&self`.".into()))
        .collect()
}

fn mut_borrow_to_shared(lines: &[String]) -> Vec<Mutation> {
    static R: OnceLock<Regex> = OnceLock::new();
    code_lines(lines)
        .filter_map(|(i, l)| {
            let c = re(&R, r"&mut (\w+)").captures_iter(l).find(|c| &c[1] != "self")?;
            let whole = c.get(0).unwrap();
            let new = format!("{}&{}{}", &l[..whole.start()], &c[1], &l[whole.end()..]);
            Some(m("mut_borrow_to_shared", i, new,
                format!("the callee needs to modify `{0}`, so pass a mutable reference: `&mut {0}`.", &c[1])))
        })
        .collect()
}

fn drop_borrow_in_call(lines: &[String]) -> Vec<Mutation> {
    static R: OnceLock<Regex> = OnceLock::new();
    code_lines(lines)
        .filter(|(_, l)| !l.trim_start().starts_with("fn ") && !l.trim_start().starts_with("pub fn "))
        .filter_map(|(i, l)| {
            let c = re(&R, r"(\w+)\(&(\w+)\)").captures(l)?;
            let whole = c.get(0).unwrap();
            let new = format!("{}{}({}){}", &l[..whole.start()], &c[1], &c[2], &l[whole.end()..]);
            Some(m("drop_borrow_in_call", i, new,
                format!("`{0}` expects a reference, so borrow the argument: `{0}(&{1})`.", &c[1], &c[2])))
        })
        .collect()
}

fn drop_clone(lines: &[String]) -> Vec<Mutation> {
    code_lines(lines)
        .filter(|(_, l)| l.contains(".clone()"))
        .map(|(i, l)| m("drop_clone", i, l.replacen(".clone()", "", 1),
            "the value is used again after this point, so pass a copy with `.clone()` (or borrow it) instead of moving it.".into()))
        .collect()
}

fn string_from_to_literal(lines: &[String]) -> Vec<Mutation> {
    static R: OnceLock<Regex> = OnceLock::new();
    code_lines(lines)
        .filter_map(|(i, l)| {
            let c = re(&R, r#"String::from\(("[^"]*")\)"#).captures(l)?;
            let whole = c.get(0).unwrap();
            let new = format!("{}{}{}", &l[..whole.start()], &c[1], &l[whole.end()..]);
            Some(m("string_from_to_literal", i, new,
                format!("a `String` is expected but {0} is a `&str`; convert it with `String::from({0})` or `.to_string()`.", &c[1])))
        })
        .collect()
}

fn drop_to_string(lines: &[String]) -> Vec<Mutation> {
    code_lines(lines)
        .filter(|(_, l)| l.contains(".to_string()"))
        .map(|(i, l)| m("drop_to_string", i, l.replacen(".to_string()", "", 1),
            "the types do not match; convert the value with `.to_string()`.".into()))
        .collect()
}

fn remove_question_mark(lines: &[String]) -> Vec<Mutation> {
    code_lines(lines)
        .filter(|(_, l)| l.contains(")?"))
        .map(|(i, l)| m("remove_question_mark", i, l.replacen(")?", ")", 1),
            "the call returns a `Result`; use `?` to propagate the error and get the inner value.".into()))
        .collect()
}

fn typo_identifier(lines: &[String]) -> Vec<Mutation> {
    static DECL: OnceLock<Regex> = OnceLock::new();
    let mut out = vec![];
    for (decl_line, l) in code_lines(lines) {
        for c in re(&DECL, r"\blet (?:mut )?(\w+)").captures_iter(l) {
            let name = &c[1];
            if name.len() < 3 || name.starts_with('_') {
                continue;
            }
            let use_re = Regex::new(&format!(r"\b{}\b", regex::escape(name))).unwrap();
            for (i, line) in lines.iter().enumerate().skip(decl_line + 1) {
                if line.trim_start().starts_with("//") {
                    continue;
                }
                if let Some(found) = use_re.find(line) {
                    let typo = if name.len() > 3 { name[..name.len() - 1].to_string() } else { format!("{name}s") };
                    let new = format!("{}{}{}", &line[..found.start()], typo, &line[found.end()..]);
                    out.push(m("typo_identifier", i, new, format!("`{typo}` is not defined here; the variable is called `{name}`.")));
                    break;
                }
            }
        }
    }
    out
}

fn remove_use(lines: &[String]) -> Vec<Mutation> {
    code_lines(lines)
        .filter(|(_, l)| l.starts_with("use ") && l.trim_end().ends_with(';'))
        .map(|(i, l)| m("remove_use", i, String::new(), format!("the item is not in scope; add the import `{}`.", l.trim())))
        .collect()
}

fn int_type_swap(lines: &[String]) -> Vec<Mutation> {
    static R: OnceLock<Regex> = OnceLock::new();
    code_lines(lines)
        .filter_map(|(i, l)| {
            let c = re(&R, r":\s*(i32|i64|u32|usize|f64)\b").captures(l)?;
            let ty = c.get(1).unwrap();
            let other = match ty.as_str() {
                "i32" => "u64",
                "i64" => "i32",
                "u32" => "i64",
                "usize" => "u32",
                _ => "i32",
            };
            let new = format!("{}{}{}", &l[..ty.start()], other, &l[ty.end()..]);
            Some(m("int_type_swap", i, new,
                format!("the value has type `{0}` elsewhere, so the annotation must be `{0}`, not `{1}`.", ty.as_str(), other)))
        })
        .collect()
}

fn iterate_by_value(lines: &[String]) -> Vec<Mutation> {
    static R: OnceLock<Regex> = OnceLock::new();
    code_lines(lines)
        .filter(|(_, l)| l.contains("for "))
        .filter_map(|(i, l)| {
            let c = re(&R, r"\bin &(\w+)").captures(l)?;
            let whole = c.get(0).unwrap();
            let new = format!("{}in {}{}", &l[..whole.start()], &c[1], &l[whole.end()..]);
            Some(m("iterate_by_value", i, new,
                format!("`for x in {0}` moves `{0}` into the loop; iterate over a reference (`&{0}`) to keep using it.", &c[1])))
        })
        .collect()
}

fn remove_ok_wrapper(lines: &[String]) -> Vec<Mutation> {
    static R: OnceLock<Regex> = OnceLock::new();
    code_lines(lines)
        .filter_map(|(i, l)| {
            let c = re(&R, r"^(\s*)Ok\((.+)\)\s*$").captures(l)?;
            Some(m("remove_ok_wrapper", i, format!("{}{}", &c[1], &c[2]),
                "the function returns a `Result`, so the success value must be wrapped: `Ok(...)`.".into()))
        })
        .collect()
}

/// Every mutation of `lines`, at most `per_operator` per operator, skipping no-op changes.
pub fn all_mutations(lines: &[String], per_operator: usize) -> Vec<Mutation> {
    let mut out = vec![];
    for (_, op) in OPERATORS {
        out.extend(op(lines).into_iter().filter(|mu| mu.new_line != lines[mu.line]).take(per_operator));
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn lines(s: &str) -> Vec<String> {
        s.split('\n').map(String::from).collect()
    }

    #[test]
    fn operators_are_single_line() {
        let src = lines("use std::fmt;\nfn main() {\n    let mut count = 0;\n    count += 1;\n    let s = String::from(\"a\");\n    f(&s);\n    for x in &v {}\n}");
        let muts = all_mutations(&src, 10);
        assert!(muts.len() >= 5);
        for mu in &muts {
            assert!(!mu.new_line.contains('\n'));
            assert!(mu.line < src.len());
        }
        assert!(muts.iter().any(|m| m.name == "remove_mut" && m.new_line.trim() == "let count = 0;"));
        assert!(muts.iter().any(|m| m.name == "typo_identifier" && m.new_line.contains("coun ")));
    }
}
