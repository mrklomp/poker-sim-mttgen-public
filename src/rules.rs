#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub enum Street { Preflop, Flop, Turn, River, Showdown }

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub struct NlStructure { pub sb: i64, pub bb: i64 }

// (Optionnel) Limit si tu gardes d’anciens tests
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub struct LimitStructure {
    pub small_blind: i64,
    pub big_blind: i64,
    pub small_bet:  i64,
    pub big_bet:    i64,
    pub cap_per_street: u8,
}
impl LimitStructure {
    pub fn bet_size(self, street: Street) -> i64 {
        match street {
            Street::Preflop|Street::Flop => self.small_bet,
            Street::Turn|Street::River   => self.big_bet,
            Street::Showdown             => 0,
        }
    }
}
