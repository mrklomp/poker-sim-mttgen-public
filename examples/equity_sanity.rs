// src/bin/equity_sanity.rs
use poker_sim::cards::{Card, Rank, Suit};
use poker_sim::equity::estimate_equity_naive;

#[derive(Clone, Copy)]
struct PfCase {
    name: &'static str,
    c1: Card,
    c2: Card,
    // bornes attendues (vs vilain HU random)
    lo: f32,
    hi: f32,
}

// Petit helper
fn c(r: Rank, s: Suit) -> Card { Card { rank: r, suit: s } }

fn main() {
    // Références (approx) HU vs random, issues d’outils connus (PokerStove/Equilab).
    // On autorise ±0.03 de marge (méthode naive/MC).
    let cases: &[PfCase] = &[
        PfCase { name:"AA",  c1: c(Rank::Ace,  Suit::Spades),   c2: c(Rank::Ace,  Suit::Hearts),   lo: 0.83, hi: 0.87 },
        PfCase { name:"KK",  c1: c(Rank::King, Suit::Spades),   c2: c(Rank::King, Suit::Hearts),   lo: 0.80, hi: 0.84 },
        PfCase { name:"QQ",  c1: c(Rank::Queen,Suit::Spades),   c2: c(Rank::Queen,Suit::Hearts),   lo: 0.78, hi: 0.82 },
        PfCase { name:"AKs", c1: c(Rank::Ace,  Suit::Spades),   c2: c(Rank::King, Suit::Spades),   lo: 0.65, hi: 0.69 },
        PfCase { name:"AKo", c1: c(Rank::Ace,  Suit::Spades),   c2: c(Rank::King, Suit::Hearts),   lo: 0.63, hi: 0.67 },
        PfCase { name:"AQs", c1: c(Rank::Ace,  Suit::Spades),   c2: c(Rank::Queen,Suit::Spades),   lo: 0.63, hi: 0.67 },
        PfCase { name:"AQo", c1: c(Rank::Ace,  Suit::Spades),   c2: c(Rank::Queen,Suit::Hearts),   lo: 0.61, hi: 0.66 },
        PfCase { name:"KQs", c1: c(Rank::King, Suit::Spades),   c2: c(Rank::Queen,Suit::Spades),   lo: 0.61, hi: 0.65 },
        PfCase { name:"98s", c1: c(Rank::Nine, Suit::Spades),   c2: c(Rank::Eight,Suit::Spades),   lo: 0.48, hi: 0.52 },
        PfCase { name:"72o", c1: c(Rank::Seven,Suit::Spades),   c2: c(Rank::Two,  Suit::Hearts),   lo: 0.33, hi: 0.38 },
    ];

    let mut n_bad = 0usize;
    println!("=== Sanity check: preflop equity HU vs random ===");
    for pf in cases {
        let eq = estimate_equity_naive([pf.c1, pf.c2], &[]);
        let ok = eq >= pf.lo && eq <= pf.hi;
        if ok {
            println!("{:>3}: eq={:.3}  ✅ in [{:.2},{:.2}]", pf.name, eq, pf.lo, pf.hi);
        } else {
            println!("{:>3}: eq={:.3}  ❌ out of [{:.2},{:.2}]", pf.name, eq, pf.lo, pf.hi);
            n_bad += 1;
        }
    }
    if n_bad > 0 {
        eprintln!("Sanity check FAILED: {} / {} out of range", n_bad, cases.len());
        std::process::exit(1);
    } else {
        println!("All preflop cases within expected ranges. 🎉");
    }
}
