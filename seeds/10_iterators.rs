fn main() {
    let numbers: Vec<u32> = (1..=20).collect();
    let evens: Vec<u32> = numbers.iter().filter(|n| *n % 2 == 0).cloned().collect();
    let squares: Vec<u32> = evens.iter().map(|n| n * n).collect();
    let total: u32 = squares.iter().sum();
    let words = vec!["alpha", "beta", "gamma"];
    let joined = words.iter().map(|w| w.to_uppercase()).collect::<Vec<String>>().join("-");
    println!("{:?}", squares);
    println!("total = {}", total);
    println!("{}", joined);
}
