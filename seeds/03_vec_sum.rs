fn sum(values: &Vec<i32>) -> i32 {
    let mut total = 0;
    for v in values {
        total += v;
    }
    total
}

fn main() {
    let mut numbers = Vec::new();
    numbers.push(3);
    numbers.push(4);
    numbers.push(5);
    let total = sum(&numbers);
    println!("sum = {}", total);
    println!("len = {}", numbers.len());
}
