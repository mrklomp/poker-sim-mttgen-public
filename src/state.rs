use crate::cards::Card;
use crate::rules::Street;

#[derive(Clone, Debug)]
pub struct PlayerState {
    pub stack: i64,
    pub hole: [Option<Card>; 2],
    pub has_folded: bool,
    pub all_in: bool,
    pub sitting_out: bool,
}

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub enum Action {
    Fold, Check, Call(i64), Bet(i64), RaiseTo(i64),
}

#[derive(Clone, Debug)]
pub struct HandState {
    pub dealer: usize,
    pub to_act: usize,
    pub street: Street,
    pub board: Vec<Card>,
    pub pot: i64,

    pub put_in_street: Vec<i64>,
    pub current_bet: i64,
    pub last_raise_incr: i64,
    pub consecutive_checks: u8,

    pub total_contrib: Vec<i64>, // pour side-pots
}

#[derive(Clone, Debug)]
pub struct TableState {
    pub players: Vec<PlayerState>,
    pub hand: HandState,
}
