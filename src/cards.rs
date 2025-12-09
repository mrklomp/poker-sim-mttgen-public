#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub enum Suit { Clubs, Diamonds, Hearts, Spades }

#[derive(Copy, Clone, Debug, Eq, PartialEq, Ord, PartialOrd)]
pub enum Rank {
    Two=2, Three, Four, Five, Six, Seven, Eight, Nine, Ten, Jack, Queen, King, Ace
}

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub struct Card { pub rank: Rank, pub suit: Suit }

impl Card {
    /// ID unique 0..51 (utile pour vérifier l'unicité).
    pub fn id(&self) -> u8 {
        let s = match self.suit { Suit::Clubs=>0, Suit::Diamonds=>1, Suit::Hearts=>2, Suit::Spades=>3 };
        let r = (self.rank as u8) - 2; // 0..12
        s*13 + r
    }
}
