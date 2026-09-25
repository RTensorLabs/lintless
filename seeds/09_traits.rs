trait Describe {
    fn describe(&self) -> String;
}

struct Dog {
    name: String,
}

struct Robot {
    id: u32,
}

impl Describe for Dog {
    fn describe(&self) -> String {
        format!("a dog called {}", self.name)
    }
}

impl Describe for Robot {
    fn describe(&self) -> String {
        format!("robot #{}", self.id)
    }
}

fn print_all(items: &[Box<dyn Describe>]) {
    for item in items {
        println!("{}", item.describe());
    }
}

fn main() {
    let items: Vec<Box<dyn Describe>> = vec![
        Box::new(Dog { name: String::from("Rex") }),
        Box::new(Robot { id: 7 }),
    ];
    print_all(&items);
}
