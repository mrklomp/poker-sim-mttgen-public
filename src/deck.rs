use crate::cards::{Card, Suit};
use crate::rng::PRNG;

pub struct Deck { cards: Vec<Card>, top: usize }

impl Deck {
    pub fn standard() -> Self {
        let mut v = Vec::with_capacity(52);
        for s in [Suit::Clubs, Suit::Diamonds, Suit::Hearts, Suit::Spades] {
            for r in 2..=14 {
                let rank = match r {
                    2..=10 => unsafe { std::mem::transmute::<u8, crate::cards::Rank>(r as u8) },
                    11 => crate::cards::Rank::Jack,
                    12 => crate::cards::Rank::Queen,
                    13 => crate::cards::Rank::King,
                    14 => crate::cards::Rank::Ace,
                    _ => unreachable!()
                };
                v.push(Card { rank, suit: s });
            }
        }
        Self { cards: v, top: 0 }
    }
    pub fn shuffle(&mut self, rng: &mut PRNG) {
        rng.shuffle(&mut self.cards);
        self.top = 0;
    }
    pub fn deal(&mut self) -> Card {
        let c = self.cards[self.top];
        self.top += 1;
        c
    }
}
