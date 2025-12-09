// src/logging/cards_fmt.rs (par ex.)

#[derive(Clone, Copy, Debug)]
pub enum CardsLogMode {
    None,
    HoleAbbrev,
    HoleFull,
    HoleAndBoardAbbrev,
    HoleAndBoardFull,
}

fn rank_value(ch: char) -> i32 {
    match ch {
        '2' => 2, '3' => 3, '4' => 4, '5' => 5, '6' => 6, '7' => 7, '8' => 8, '9' => 9,
        'T' => 10, 'J' => 11, 'Q' => 12, 'K' => 13, 'A' => 14,
        _ => 0,
    }
}

// Si `Card` implémente Display -> "As", "Td" etc.
// Sinon adapte `fmt_card` selon ton type (rank/suit).
fn fmt_card<C: std::fmt::Display>(c: &C) -> String {
    // Normalise "10h" -> "Th" si jamais
    let s = format!("{c}");
    if s.starts_with("10") {
        format!("T{}", &s[2..])
    } else {
        s
    }
}

fn parse_rank_suit(cs: &str) -> (char, char) {
    // attend "As", "Th", "9d", etc.
    let bytes = cs.as_bytes();
    if bytes.len() >= 2 {
        let rank = bytes[0] as char;
        let suit = bytes[bytes.len()-1] as char;
        (rank, suit)
    } else {
        ('?', '?')
    }
}

pub fn fmt_hole_full<C: std::fmt::Display>(a: &C, b: &C) -> String {
    format!("{}{}", fmt_card(a), fmt_card(b))
}

pub fn fmt_hole_abbrev<C: std::fmt::Display>(a: &C, b: &C) -> String {
    let sa = fmt_card(a);
    let sb = fmt_card(b);
    let (ra, sa_suit) = parse_rank_suit(&sa);
    let (rb, sb_suit) = parse_rank_suit(&sb);

    // trie par rang décroissant
    let (hi_r, hi_s, lo_r, lo_s) = if rank_value(ra) > rank_value(rb) {
        (ra, sa_suit, rb, sb_suit)
    } else {
        (rb, sb_suit, ra, sa_suit)
    };

    if hi_r == lo_r {
        // paire : "88"
        return format!("{hi_r}{lo_r}");
    }
    let suited = if hi_s == lo_s { 's' } else { 'o' };
    format!("{hi_r}{lo_r}{suited}")
}

pub fn fmt_board_full<C: std::fmt::Display>(board: &[C]) -> String {
    board.iter().map(fmt_card).collect::<Vec<_>>().join("")
}

pub fn fmt_board_abbrev<C: std::fmt::Display>(board: &[C]) -> String {
    // même rendu que full ici (les cartes sont déjà compactes)
    fmt_board_full(board)
}

/// Petit helper: construit l’append pour action_human selon le mode choisi.
/// `hole`: (Option<Card>, Option<Card>) ; `board`: slice des cartes board.
pub fn render_cards_for_log<C: std::fmt::Display>(
    mode: CardsLogMode,
    hole: (Option<C>, Option<C>),
    board: &[C],
) -> String {
    match (mode, hole.0.as_ref(), hole.1.as_ref()) {
        (CardsLogMode::None, _, _) => String::new(),
        (CardsLogMode::HoleAbbrev, Some(a), Some(b)) => format!(" hole={}", fmt_hole_abbrev(a,b)),
        (CardsLogMode::HoleFull,   Some(a), Some(b)) => format!(" hole={}", fmt_hole_full(a,b)),
        (CardsLogMode::HoleAndBoardAbbrev, Some(a), Some(b)) => {
            let hb = fmt_hole_abbrev(a,b);
            let bd = fmt_board_abbrev(board);
            if bd.is_empty() { format!(" hole={hb}") } else { format!(" hole={hb} board={bd}") }
        }
        (CardsLogMode::HoleAndBoardFull,   Some(a), Some(b)) => {
            let hb = fmt_hole_full(a,b);
            let bd = fmt_board_full(board);
            if bd.is_empty() { format!(" hole={hb}") } else { format!(" hole={hb} board={bd}") }
        }
        // si on n’a pas les deux cartes
        (CardsLogMode::HoleAbbrev, ..) |
        (CardsLogMode::HoleFull, ..) |
        (CardsLogMode::HoleAndBoardAbbrev, ..) |
        (CardsLogMode::HoleAndBoardFull, ..) => {
            let bd = fmt_board_full(board);
            if bd.is_empty() { String::new() } else { format!(" board={bd}") }
        }
    }
}
