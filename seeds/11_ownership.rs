fn take_ownership(s: String) -> usize {
    s.len()
}

fn borrow(s: &String) -> usize {
    s.len()
}

fn main() {
    let first = String::from("ownership");
    let second = first.clone();
    let n1 = take_ownership(second);
    let n2 = borrow(&first);
    println!("{} {} {}", first, n1, n2);
    let mut list = vec![String::from("a"), String::from("b")];
    list.push(first.clone());
    for item in &list {
        println!("{}", item);
    }
    println!("{}", list.len());
}
