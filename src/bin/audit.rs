use poker_sim::{deck::Deck, rng::PRNG, eval::{best_rank, HandCat}};
use std::collections::HashMap;

fn main() {
    let n: usize = std::env::args().nth(1).and_then(|s| s.parse().ok()).unwrap_or(200_000);
    let mut rng = PRNG::from_seed(777);
    let mut deck = Deck::standard();
    let mut counts: HashMap<HandCat, usize> = HashMap::new();

    for _ in 0..n {
        deck.shuffle(&mut rng);
        let seven = [deck.deal(), deck.deal(), deck.deal(), deck.deal(), deck.deal(), deck.deal(), deck.deal()];
        let hr = best_rank(&seven);
        *counts.entry(hr.cat).or_insert(0) += 1;
    }

    let mut cats: Vec<_> = counts.keys().cloned().collect();
    cats.sort();
    println!("Sampled {n} random 7-card hands");
    for c in cats {
        let pct = (counts[&c] as f64) * 100.0 / (n as f64);
        println!("{c:?}: {pct:.3}%");
    }
}
