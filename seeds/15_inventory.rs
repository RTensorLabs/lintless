use std::collections::HashMap;

#[derive(Debug)]
struct Item {
    name: String,
    quantity: u32,
    price: f64,
}

fn total_value(items: &HashMap<String, Item>) -> f64 {
    let mut total = 0.0;
    for item in items.values() {
        total += item.quantity as f64 * item.price;
    }
    total
}

fn restock(items: &mut HashMap<String, Item>, name: &str, amount: u32) -> Result<u32, String> {
    match items.get_mut(name) {
        Some(item) => {
            item.quantity += amount;
            Ok(item.quantity)
        }
        None => Err(format!("unknown item: {}", name)),
    }
}

fn main() {
    let mut items = HashMap::new();
    let apple = Item { name: String::from("apple"), quantity: 3, price: 0.5 };
    items.insert(apple.name.clone(), apple);
    let pear = Item { name: String::from("pear"), quantity: 2, price: 0.75 };
    items.insert(pear.name.clone(), pear);
    println!("value = {:.2}", total_value(&items));
    match restock(&mut items, "apple", 5) {
        Ok(q) => println!("apples now {}", q),
        Err(e) => println!("{}", e),
    }
    let missing = restock(&mut items, "kiwi", 1);
    println!("{:?}", missing);
}
