fn greet(name: &str) -> String {
    let mut message = String::from("Hello, ");
    message.push_str(name);
    message.push('!');
    message
}

fn main() {
    let name = String::from("Ferris");
    let greeting = greet(&name);
    println!("{}", greeting);
    println!("{} has {} bytes", name, name.len());
}
