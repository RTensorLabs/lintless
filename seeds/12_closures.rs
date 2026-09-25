fn apply<F: Fn(i32) -> i32>(f: F, value: i32) -> i32 {
    f(value)
}

fn main() {
    let offset = 10;
    let add_offset = |x: i32| x + offset;
    let mut calls = 0;
    let mut counter = || {
        calls += 1;
        calls
    };
    counter();
    counter();
    println!("{}", apply(add_offset, 5));
    println!("calls = {}", calls);
}
