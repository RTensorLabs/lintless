fn find_first_negative(values: &[i32]) -> Option<usize> {
    for (i, v) in values.iter().enumerate() {
        if *v < 0 {
            return Some(i);
        }
    }
    None
}

fn main() {
    let data = vec![4, 8, -2, 7];
    match find_first_negative(&data) {
        Some(index) => println!("first negative at {}", index),
        None => println!("no negatives"),
    }
    let empty: Vec<i32> = Vec::new();
    let result = find_first_negative(&empty);
    println!("{:?}", result);
}
