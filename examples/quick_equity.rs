use poker_sim::state::Action;
use poker_sim::cards::{Card, Rank, Suit};
use poker_sim::equity::estimate_equity_naive;

/// Copie locale des helpers (ou importe-les de equity_pot.rs si tu préfères)
fn hole_to_array(hole_opt: [Option<Card>; 2]) -> Option<[Card; 2]> {
    match (hole_opt[0], hole_opt[1]) {
        (Some(a), Some(b)) => Some([a, b]),
        _ => None,
    }
}
fn compact_board(board_opt: &[Option<Card>]) -> Vec<Card> {
    board_opt.iter().copied().flatten().collect()
}

/// Décision simplifiée pour tester le wiring (pas ton agent complet) :
/// - si hole incomplet: Check si to_call==0 sinon Fold
/// - sinon calcule eq et utilise une règle jouet (call si pot_odds < eq)
fn decide_sandbox(
    hole: [Option<Card>; 2],
    board: Vec<Option<Card>>,
    pot: i64,
    to_call: i64,
) -> (Action, Option<f32>) {
    let hole2 = match hole_to_array(hole) {
        Some(h) => h,
        None => {
            return if to_call == 0 {
                (Action::Check, None)
            } else {
                (Action::Fold, None)
            };
        }
    };
    let board2 = compact_board(&board);
    let eq = estimate_equity_naive(hole2, &board2); // 0.0..1.0

    // Règle jouet : call si équité > pot_odds (à peaufiner dans ton agent)
    // pot_odds = to_call / (pot + to_call)
    let pot_odds = if pot + to_call > 0 {
        (to_call as f32) / ((pot + to_call) as f32)
    } else {
        0.0
    };

        let action = if to_call == 0 {
            Action::Check
        } else if eq > pot_odds {
            // Call du montant à payer (signature Call(i64))
            Action::Call(to_call)
        } else {
            Action::Fold
        };

    (action, Some(eq))
}

fn main() {
    // ===== Cas A: to_call = 0, hole incomplet → Check (fallback) =====
    let hole_a = [None, Some(dummy_card("A", "spades"))];
    let board_a: Vec<Option<Card>> = vec![None, None, None]; // preflop inconnu
    let (act_a, eq_a) = decide_sandbox(hole_a, board_a, 100, 0);
    println!("[A] action={act_a:?}, eq={eq_a:?} (attendu: Check, None)");

    // ===== Cas B: pot=500, to_call=250, hole connu, board partiel =====
    let hole_b = [Some(dummy_card("A", "spades")), Some(dummy_card("A", "hearts"))];
    let board_b: Vec<Option<Card>> = vec![
        Some(dummy_card("K", "spades")),
        Some(dummy_card("7", "clubs")),
        None, // turn/river inconnus
    ];
    let (act_b, eq_b) = decide_sandbox(hole_b, board_b, 500, 250);
    println!("[B] action={act_b:?}, eq={eq_b:?}");
}

fn dummy_card(rank: &str, suit: &str) -> Card {
    let r = match rank.to_ascii_uppercase().as_str() {
        "A" | "ACE"      => Rank::Ace,
        "K" | "KING"     => Rank::King,
        "Q" | "QUEEN"    => Rank::Queen,
        "J" | "JACK"     => Rank::Jack,
        "T" | "10"       => Rank::Ten,
        "9"              => Rank::Nine,
        "8"              => Rank::Eight,
        "7"              => Rank::Seven,
        "6"              => Rank::Six,
        "5"              => Rank::Five,
        "4"              => Rank::Four,
        "3"              => Rank::Three,
        "2"              => Rank::Two,
        _ => panic!("rank inconnu: {rank}"),
    };
    let s = match suit.to_ascii_lowercase().as_str() {
        "s" | "spade" | "spades"       => Suit::Spades,
        "h" | "heart" | "hearts"       => Suit::Hearts,
        "d" | "diamond" | "diamonds"   => Suit::Diamonds,
        "c" | "club" | "clubs"         => Suit::Clubs,
        _ => panic!("suit inconnu: {suit}"),
    };
    Card { rank: r, suit: s }
}

