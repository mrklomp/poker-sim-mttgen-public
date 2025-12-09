// src/bin/equity_board_sanity.rs
// Vérifie postflop/turn/river en comparant estimate_equity_naive (MC) à une ENU exacte.
// ENU exacte = somme sur toutes les complétions de board et toutes les mains vilaines.

use poker_sim::cards::{Card, Rank, Suit};
use poker_sim::equity::estimate_equity_naive;

// -------- Helpers cartes ----------
#[inline]
fn idx52(c: Card) -> usize {
    let s = c.suit as usize;
    let r = (c.rank as usize) - (Rank::Two as usize);
    s * 13 + r
}

fn all52() -> [Card; 52] {
    let mut v = [Card { rank: Rank::Two, suit: Suit::Clubs }; 52];
    let mut k = 0usize;
    for &s in &[Suit::Clubs, Suit::Diamonds, Suit::Hearts, Suit::Spades] {
        for &r in &[
            Rank::Two, Rank::Three, Rank::Four, Rank::Five, Rank::Six, Rank::Seven,
            Rank::Eight, Rank::Nine, Rank::Ten, Rank::Jack, Rank::Queen, Rank::King, Rank::Ace
        ] {
            v[k] = Card { rank: r, suit: s };
            k += 1;
        }
    }
    v
}

// -------- Évaluateur 7 cartes (copie locale, identique logique à equity.rs) --------
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
struct HandScore(u64);

#[inline] fn pack(cat:u8, ks:&[u8]) -> HandScore {
    let mut x: u64 = (cat as u64) & 0xF;
    for &k in ks { x = (x << 4) | ((k as u64) & 0xF); }
    HandScore(x)
}
#[inline] fn score_sf(h:u8)                  -> HandScore { pack(8, &[h, 0,0,0,0]) }
#[inline] fn score_four(r:u8,k:u8)           -> HandScore { pack(7, &[r,k,0,0,0]) }
#[inline] fn score_full(t:u8,p:u8)           -> HandScore { pack(6, &[t,p,0,0,0]) }
#[inline] fn score_flush(fs:&[u8])           -> HandScore { pack(5, &[fs[0],fs[1],fs[2],fs[3],fs[4]]) }
#[inline] fn score_straight(h:u8)            -> HandScore { pack(4, &[h,0,0,0,0]) }
#[inline] fn score_trips(t:u8,k1:u8,k2:u8)   -> HandScore { pack(3, &[t,k1,k2,0,0]) }
#[inline] fn score_twopair(p1:u8,p2:u8,k:u8) -> HandScore { pack(2, &[p1,p2,k,0,0]) }
#[inline] fn score_onepair(p:u8,k1:u8,k2:u8,k3:u8)->HandScore { pack(1, &[p,k1,k2,k3,0]) }
#[inline] fn score_high(k1:u8,k2:u8,k3:u8,k4:u8,k5:u8)->HandScore { pack(0, &[k1,k2,k3,k4,k5]) }

#[inline]
fn find_straight_high(bits: u16) -> Option<u8> {
    let has = |r: u8| -> bool { (bits & (1u16 << (r as u16))) != 0 };
    if has(14) && has(5) && has(4) && has(3) && has(2) { return Some(5); }
    let mut best: Option<u8> = None;
    let mut cur = 0;
    for r in 2..=14 {
        if has(r) { cur += 1; if cur >= 5 { best = Some(r); } } else { cur = 0; }
    }
    best
}

fn eval7(cards: &[Card; 7]) -> HandScore {
    let mut rc = [0u8; 15];
    let mut suit_lists: [u16; 4] = [0; 4];
    let mut ranks_present = 0u16;
    for &c in cards {
        let r = c.rank as usize;
        rc[r] += 1;
        let s = c.suit as usize;
        suit_lists[s] |= 1u16 << r;
        ranks_present |= 1u16 << r;
    }

    // straight flush ?
    if let Some(s) = (0..4).find(|&s| suit_lists[s].count_ones() >= 5) {
        if let Some(h) = find_straight_high(suit_lists[s]) { return score_sf(h); }
    }

    let mut fours:  Vec<u8> = Vec::new();
    let mut trips:  Vec<u8> = Vec::new();
    let mut pairs:  Vec<u8> = Vec::new();
    let mut singles: Vec<u8> = Vec::new();
    for r in (2..=14).rev() {
        match rc[r] { 4 => fours.push(r as u8), 3 => trips.push(r as u8), 2 => pairs.push(r as u8), 1 => singles.push(r as u8), _ => {} }
    }
    if let Some(&r4) = fours.first() {
        let kicker = singles.first().copied().unwrap_or_else(|| pairs.first().copied().unwrap_or(2));
        return score_four(r4, kicker);
    }
    if !trips.is_empty() && (!pairs.is_empty() || trips.len() >= 2) {
        let t = trips[0];
        let p = if trips.len() >= 2 { trips[1] } else { pairs[0] };
        return score_full(t, p);
    }
    if let Some(s) = (0..4).find(|&s| suit_lists[s].count_ones() >= 5) {
        let mut fs: Vec<u8> = Vec::with_capacity(5);
        for r in (2..=14).rev() { if suit_lists[s] & (1u16 << r) != 0 { fs.push(r as u8); if fs.len()==5 {break;} } }
        return score_flush(&fs);
    }
    if let Some(h) = find_straight_high(ranks_present) { return score_straight(h); }
    if let Some(&t) = trips.first() {
        let k1 = singles.first().copied().unwrap_or(2);
        let k2 = singles.get(1).copied().unwrap_or(2);
        return score_trips(t, k1, k2);
    }
    if pairs.len() >= 2 {
        let p1 = pairs[0]; let p2 = pairs[1];
        let k  = singles.first().copied().unwrap_or(2);
        return score_twopair(p1, p2, k);
    }
    if let Some(&p) = pairs.first() {
        let k1 = singles.first().copied().unwrap_or(2);
        let k2 = singles.get(1).copied().unwrap_or(2);
        let k3 = singles.get(2).copied().unwrap_or(2);
        return score_onepair(p, k1, k2, k3);
    }
    // high
    let mut uniq_desc: [u8; 13] = [0; 13]; let mut ulen=0usize;
    for r in (2..=14).rev() { if rc[r] > 0 { uniq_desc[ulen]=r as u8; ulen+=1; } }
    let k1 = uniq_desc.first().copied().unwrap_or(2);
    let k2 = uniq_desc.get(1).copied().unwrap_or(2);
    let k3 = uniq_desc.get(2).copied().unwrap_or(2);
    let k4 = uniq_desc.get(3).copied().unwrap_or(2);
    let k5 = uniq_desc.get(4).copied().unwrap_or(2);
    score_high(k1,k2,k3,k4,k5)
}

// -------- Enumeration exacte ----------
fn exact_equity_vs_random(hole: [Card;2], board: &[Card]) -> f32 {
    // Construire deck résiduel
    let mut dead = [false; 52];
    dead[idx52(hole[0])] = true; dead[idx52(hole[1])] = true;
    for &c in board { dead[idx52(c)] = true; }
    let deck: Vec<Card> = all52().into_iter().filter(|c| !dead[idx52(*c)]).collect();

    // Construit toutes les complétions de board (flop→turn→river / turn→river / river=0)
    let need = 5usize.saturating_sub(board.len());
    let mut total = 0u64;
    let mut win = 0u64;
    let mut tie = 0u64;

    // Pré-alloc
    let mut hero7 = [Card { rank: Rank::Two, suit: Suit::Clubs }; 7];
    let mut vil7  = [Card { rank: Rank::Two, suit: Suit::Clubs }; 7];
    let mut board5 = [Card { rank: Rank::Two, suit: Suit::Clubs }; 5];
    hero7[0]=hole[0]; hero7[1]=hole[1];

    board5[..board.len()].copy_from_slice(board);

    // Itère toutes mains vilaines (a<b)
    for a in 0..deck.len() {
        for b in (a+1)..deck.len() {
            // marquer pris
            let ca = deck[a]; let cb = deck[b];
            // choisir compléments board parmi les cartes restantes
            if need == 0 {
                // board complet
                fill_players(&mut hero7, &mut vil7, &board5, ca, cb);
                let h = eval7(&hero7); let v = eval7(&vil7);
                total += 1;
                if h > v { win += 1; } else if h == v { tie += 1; }
            } else if need == 1 {
                for (i1, _) in deck.iter().enumerate() {
                    if i1==a || i1==b { continue; }
                    board5[5-1] = deck[i1];
                    fill_players(&mut hero7, &mut vil7, &board5, ca, cb);
                    let h = eval7(&hero7); let v = eval7(&vil7);
                    total += 1;
                    if h > v { win += 1; } else if h == v { tie += 1; }
                }
            } else if need == 2 {
                for i1 in 0..deck.len() {
                    if i1==a || i1==b { continue; }
                    for i2 in (i1+1)..deck.len() {
                        if i2==a || i2==b { continue; }
                        board5[5-2] = deck[i1];
                        board5[5-1] = deck[i2];
                        fill_players(&mut hero7, &mut vil7, &board5, ca, cb);
                        let h = eval7(&hero7); let v = eval7(&vil7);
                        total += 1;
                        if h > v { win += 1; } else if h == v { tie += 1; }
                    }
                }
            } else {
                // Flop manquant >2 cartes: pas censé arriver (board.len()<=5).
                unreachable!();
            }
        }
    }

    (win as f32 + 0.5 * tie as f32) / (total as f32)
}

#[inline]
fn fill_players(hero7: &mut [Card;7], vil7: &mut [Card;7], board5:&[Card;5], ca:Card, cb:Card) {
    hero7[2]=board5[0]; hero7[3]=board5[1]; hero7[4]=board5[2]; hero7[5]=board5[3]; hero7[6]=board5[4];
    vil7 [0]=ca;        vil7 [1]=cb;
    vil7 [2]=board5[0]; vil7 [3]=board5[1]; vil7 [4]=board5[2]; vil7 [5]=board5[3]; vil7 [6]=board5[4];
}

// --------- Cas tests ----------
fn c(r: Rank, s: Suit) -> Card { Card { rank: r, suit: s } }

struct Case {
    name: &'static str,
    hole: [Card;2],
    board: Vec<Card>,
    tol: f32, // tolérance max |mc - exact|
}

fn main() {
    // Un petit panel: flop/turn/river variés.
    let cases = vec![
        Case {
            name: "Flop top pair (AQo) on AhKd7c",
            hole: [c(Rank::Ace, Suit::Hearts), c(Rank::Queen, Suit::Clubs)],
            board: vec![c(Rank::Ace, Suit::Hearts), c(Rank::King, Suit::Diamonds), c(Rank::Seven, Suit::Clubs)],
            tol: 0.02,
        },
        Case {
            name: "Turn nut flush draw (AsQs) on Ts9s2d | 3h",
            hole: [c(Rank::Ace, Suit::Spades), c(Rank::Queen, Suit::Spades)],
            board: vec![c(Rank::Ten, Suit::Spades), c(Rank::Nine, Suit::Spades), c(Rank::Two, Suit::Diamonds), c(Rank::Three, Suit::Hearts)],
            tol: 0.02,
        },
        Case {
            name: "River set under straight board (77) on QJTx9",
            hole: [c(Rank::Seven, Suit::Hearts), c(Rank::Seven, Suit::Clubs)],
            board: vec![
                c(Rank::Queen, Suit::Diamonds), c(Rank::Jack, Suit::Clubs), c(Rank::Ten, Suit::Hearts),
                c(Rank::Nine, Suit::Spades),     c(Rank::Nine, Suit::Hearts)
            ],
            tol: 0.005, // river = exact vs exact, MC devrait être très proche
        },
        Case {
            name: "Flop low pair (72o) on 7c5d2h",
            hole: [c(Rank::Seven, Suit::Spades), c(Rank::Two, Suit::Clubs)],
            board: vec![c(Rank::Seven, Suit::Clubs), c(Rank::Five, Suit::Diamonds), c(Rank::Two, Suit::Hearts)],
            tol: 0.02,
        },
    ];

    let mut n_bad = 0usize;
    println!("=== Equity sanity: MC vs EXACT (vs random villain) ===");
    for cs in cases {
        let mc = estimate_equity_naive(cs.hole, &cs.board);
        let ex = exact_equity_vs_random(cs.hole, &cs.board);
        let diff = (mc - ex).abs();
        let ok = diff <= cs.tol;
        println!(
            "{:45}  mc={:.4}  exact={:.4}  diff={:.4}  {}",
            cs.name, mc, ex, diff, if ok {"✅"} else {"❌"}
        );
        if !ok { n_bad += 1; }
    }

    if n_bad > 0 {
        eprintln!("FAILED: {n_bad} case(s) exceeded tolerance.");
        std::process::exit(1);
    } else {
        println!("All cases within tolerance. 🔒");
    }
}
