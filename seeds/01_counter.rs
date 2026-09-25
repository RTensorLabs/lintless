fn main() {
    let mut count = 0;
    for i in 0..10 {
        if i % 2 == 0 {
            count += 1;
        }
    }
    println!("even numbers: {}", count);
}
