use std::num::ParseIntError;

fn parse_and_double(input: &str) -> Result<i64, ParseIntError> {
    let value: i64 = input.trim().parse()?;
    Ok(value * 2)
}

fn sum_all(inputs: &[&str]) -> Result<i64, ParseIntError> {
    let mut total = 0;
    for s in inputs {
        total += parse_and_double(s)?;
    }
    Ok(total)
}

fn main() {
    let inputs = vec!["1", " 2", "3 "];
    match sum_all(&inputs) {
        Ok(total) => println!("total = {}", total),
        Err(e) => println!("error: {}", e),
    }
}
