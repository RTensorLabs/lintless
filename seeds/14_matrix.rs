fn transpose(m: &Vec<Vec<i64>>) -> Vec<Vec<i64>> {
    let rows = m.len();
    let cols = m[0].len();
    let mut out = vec![vec![0; rows]; cols];
    for i in 0..rows {
        for j in 0..cols {
            out[j][i] = m[i][j];
        }
    }
    out
}

fn main() {
    let matrix: Vec<Vec<i64>> = vec![vec![1, 2, 3], vec![4, 5, 6]];
    let t = transpose(&matrix);
    for row in &t {
        let line: Vec<String> = row.iter().map(|v| v.to_string()).collect();
        println!("{}", line.join(" "));
    }
}
