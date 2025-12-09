// src/equity.rs
use crate::cards::{Card, Rank, Suit};

// ---- 1) NAÏF (inchangé, conservé pour compat & tests rapides) ----

fn rank_val(r: Rank) -> i32 { (r as u8) as i32 }

/// Estimation naïve d’équité entre 0.0 et 1.0 (préflop+heuristiques postflop)
pub fn estimate_equity_naive(hole: [Card; 2], board: &[Card]) -> f32 {
    // ---------- Préflop ----------
    let r1 = rank_val(hole[0].rank);
    let r2 = rank_val(hole[1].rank);
    let (hi, lo) = if r1 >= r2 { (r1, r2) } else { (r2, r1) };

    let mut eq = (hi as f32 + lo as f32) / 30.0; // ~ 0.13..0.93
    if hole[0].rank == hole[1].rank { eq += 0.15; }     // paire
    if hole[0].suit == hole[1].suit { eq += 0.03; }     // suited
    let gap = (hi - lo - 1).max(0) as f32;              // connectivité
    eq -= 0.02 * gap.min(3.0);                          // pénalité modérée

    // ---------- Postflop heuristics ----------
    if !board.is_empty() {
        let mut rank_count = [0u8; 15]; // 2..14
        let mut suit_count = [0u8; 4];
        for c in board {
            let rv = rank_val(c.rank).clamp(2, 14) as usize;
            rank_count[rv] += 1;
            suit_count[c.suit as usize] += 1;
        }

        // paires / two-pair / set grossiers
        let r1u = r1.clamp(2, 14) as usize;
        let r2u = r2.clamp(2, 14) as usize;
        let h1_on_board = rank_count[r1u] > 0;
        let h2_on_board = rank_count[r2u] > 0;

        if hole[0].rank == hole[1].rank {
            eq += if h1_on_board { 0.18 } else { 0.08 };
        } else if h1_on_board && h2_on_board { eq += 0.20; }
        else if h1_on_board || h2_on_board { eq += 0.12; }

        // flush (made/draw)
        let mut best_flush_tally = 0u8;
        for (s, _) in suit_count.iter().enumerate() {
            let mut tally = suit_count[s];
            if hole[0].suit as usize == s { tally += 1; }
            if hole[1].suit as usize == s { tally += 1; }
            best_flush_tally = best_flush_tally.max(tally);
        }
        if best_flush_tally >= 5 { eq += 0.22; }
        else if best_flush_tally == 4 { eq += 0.08; }

        // straight “span” approximatif
        let mut all_ranks = vec![r1, r2];
        for c in board { all_ranks.push(rank_val(c.rank)); }
        all_ranks.sort_unstable();
        all_ranks.dedup();
        if all_ranks.len() >= 5 {
            let mut made_like = false;
            let mut draw_like = false;
            for w in 0..=all_ranks.len()-2 {
                let start = all_ranks[w];
                let end   = start + 4;
                let cnt = all_ranks.iter().filter(|&&r| r >= start && r <= end).count();
                if cnt >= 5 { made_like = true; break; }
                if cnt == 4 { draw_like = true; }
            }
            if made_like { eq += 0.18; }
            else if draw_like { eq += 0.06; }
        }
    }

    eq.clamp(0.02, 0.98)
}

// ---- 2) EXACT 5-cartes (catégories + kicker encoding) ----

#[derive(Copy, Clone, Eq, PartialEq, Ord, PartialOrd, Debug)]
enum Cat {
    High = 0,
    Pair = 1,
    TwoPair = 2,
    Trips = 3,
    Straight = 4,
    Flush = 5,
    FullHouse = 6,
    Quads = 7,
    StraightFlush = 8,
}

/// Encode un rang 5-cartes en u32 croissant (plus grand = plus fort)
fn rank5(c: &[Card;5]) -> u32 {
    use Cat::*;
    // compte par rang et par couleur
    let mut rc = [0u8; 15]; // 2..14
    let mut sc = [0u8; 4];
    let mut ranks: [u8;5] = [0;5];
    for (i,&x) in c.iter().enumerate() {
        let r = (x.rank as u8).max(2);
        rc[r as usize] += 1;
        sc[x.suit as usize] += 1;
        ranks[i] = r;
    }
    // tri décroissant des rangs
    ranks.sort_unstable();
    ranks.reverse();

    // flush ?
    let is_flush = sc.contains(&5);

    // straight ? (A-5 géré)
    let mut uniq = ranks.to_vec();
    uniq.dedup();
    // pour A-5: remplace Ace(14) par 1 au besoin
    let mut straight_high = 0u8;
    {
        let mut v = uniq.clone();
        if v[0] == 14 { // Ace présent
            let mut v2 = v.clone();
            if !v2.contains(&1) { v2.push(1); }
            v2.sort_unstable();
            v2.dedup();
            // check séquences contiguës de longueur >=5
            let mut run = 1;
            for w in 1..v2.len() {
                if v2[w] == v2[w-1] + 1 { run += 1; } else { run = 1; }
                if run >= 5 { straight_high = v2[w]; }
            }
        }
        if straight_high == 0 {
            v.sort_unstable();
            let mut run = 1;
            for w in 1..v.len() {
                if v[w] == v[w-1] + 1 { run += 1; } else { run = 1; }
                if run >= 5 { straight_high = v[w]; }
            }
        }
    }
    let is_straight = straight_high > 0;

    if is_flush && is_straight {
        return pack(StraightFlush, &[straight_high]);
    }

    // fréquences pour quads/full/trips/pairs
    // (ranks triés déjà décroissants; on reconstruit par compte)
    let mut quads = 0u8;
    let mut trips = 0u8;
    let mut pairs: Vec<u8> = Vec::new();
    let mut singles: Vec<u8> = Vec::new();

    // parcourir du plus grand au plus petit
    let mut seen = [false; 15];
    for &r in &ranks {
        let ru = r as usize;
        if seen[ru] { continue; }
        seen[ru] = true;
        match rc[ru] {
            4 => { quads = r; }
            3 => { trips = trips.max(r); }
            2 => { pairs.push(r); }
            1 => { singles.push(r); }
            _ => {}
        }
    }
    pairs.sort_unstable();
    pairs.reverse();
    singles.sort_unstable();
    singles.reverse();

    if quads > 0 {
        // kicker le plus haut
        let k = singles.first().copied().unwrap_or(0);
        return pack(Quads, &[quads, k]);
    }
    if trips > 0 && !pairs.is_empty() {
        return pack(FullHouse, &[trips, pairs[0]]);
    }
    if is_flush {
        // top 5 ranks
        return pack(Flush, &top5(&ranks));
    }
    if is_straight {
        return pack(Straight, &[straight_high]);
    }
    if trips > 0 {
        // deux meilleurs kickers
        let k1 = singles.first().copied().unwrap_or(0);
        let k2 = singles.get(1).copied().unwrap_or(0);
        return pack(Trips, &[trips, k1, k2]);
    }
    if pairs.len() >= 2 {
        let p1 = pairs[0];
        let p2 = pairs[1];
        let k  = singles.first().copied().unwrap_or(0);
        return pack(TwoPair, &[p1, p2, k]);
    }
    if pairs.len() == 1 {
        let p = pairs[0];
        let k1 = singles.first().copied().unwrap_or(0);
        let k2 = singles.get(1).copied().unwrap_or(0);
        let k3 = singles.get(2).copied().unwrap_or(0);
        return pack(Pair, &[p, k1, k2, k3]);
    }
    // High card: top5
    pack(High, &top5(&ranks))
}

#[inline]
fn pack(cat: Cat, ks: &[u8]) -> u32 {
    // Cat sur 4 bits (0..8) puis les kickers/rangs sur 4 bits chacun (2..14)
    let mut v = (cat as u32) << 28;
    for (i, &k) in ks.iter().enumerate() {
        let sh = 24 - (i as u32)*4;
        v |= (k as u32) << sh;
    }
    v
}

#[inline]
fn top5(ranks_desc: &[u8;5]) -> [u8;5] { *ranks_desc }

// Meilleur rang 5 cartes sur 7: on teste les 21 combinaisons
fn best5_of_7(cards7: &[Card;7]) -> u32 {
    let idxs = [
        [0,1,2,3,4],[0,1,2,3,5],[0,1,2,3,6],[0,1,2,4,5],[0,1,2,4,6],[0,1,2,5,6],
        [0,1,3,4,5],[0,1,3,4,6],[0,1,3,5,6],[0,1,4,5,6],[0,2,3,4,5],[0,2,3,4,6],
        [0,2,3,5,6],[0,2,4,5,6],[0,3,4,5,6],[1,2,3,4,5],[1,2,3,4,6],[1,2,3,5,6],
        [1,2,4,5,6],[1,3,4,5,6],[2,3,4,5,6],
    ];
    let mut best = 0u32;
    for id in &idxs {
        let five = [cards7[id[0]], cards7[id[1]], cards7[id[2]], cards7[id[3]], cards7[id[4]]];
        let r = rank5(&five);
        if r > best { best = r; }
    }
    best
}

// ---- 3) Monte-Carlo multiway exact (évalue showdown 7-cartes) ----

use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha20Rng;

/// Equity vs N vilains (random) pour la street courante.
/// - `hole`: 2 cartes connues du héros
/// - `board`: 0..5 cartes communes connues
/// - `n_villains`: nombre d’adversaires encore en jeu (≥1)
/// - `samples`: nombre d’itérations MC (ex: 50_000 préflop, 20_000 flop, 10_000 turn, 2_000 river)
/// - `seed`: pour reproductibilité
pub fn estimate_equity_mc(
    hole: [Card;2],
    board: &[Card],
    n_villains: usize,
    samples: usize,
    seed: u64,
) -> f32 {
    assert!(n_villains >= 1, "need at least one villain");
    assert!(board.len() <= 5, "board length must be ≤ 5");

    // Construire le paquet restant (52 - cartes connues)
    let mut deck: Vec<Card> = Vec::with_capacity(52);
    for &s in &[Suit::Spades, Suit::Hearts, Suit::Diamonds, Suit::Clubs] {
        for &r in &[
            Rank::Two, Rank::Three, Rank::Four, Rank::Five, Rank::Six, Rank::Seven,
            Rank::Eight, Rank::Nine, Rank::Ten, Rank::Jack, Rank::Queen, Rank::King, Rank::Ace
        ] {
            deck.push(Card{ rank: r, suit: s });
        }
    }
    // retirer hole & board
    let mut used = vec![hole[0], hole[1]];
    used.extend_from_slice(board);
    // enlève de deck (O(n^2) mais 52 → négligeable)
    deck.retain(|c| !used.contains(c));

    let mut rng = ChaCha20Rng::seed_from_u64(seed);

    let need_board = 5usize.saturating_sub(board.len());
    let need_vill = 2 * n_villains;

    let mut hero_equity_sum = 0.0f64;

    // buffers
    let mut draw = Vec::with_capacity(need_board + need_vill);

    for _ in 0..samples {
        // tirage sans remise : on mélange partiellement par swaps aléatoires
        draw.clear();
        // on va piocher need = need_board + need_vill cartes aléatoires distinctes
        let need = need_board + need_vill;
        if need > deck.len() { break; }

        // Variant “Fisher-Yates” partiel
        // Copie indices [0..deck.len()), et on sélectionne les `need` premiers par swaps
        // Pour éviter d’allouer, on fait les swaps directement sur deck puis on les remettra.
        // Comme c’est petit, on choisit plus simple: on sample indices uniques par swap.
        // Implémentation:
        for i in 0..need {
            let j = rng.gen_range(i..deck.len());
            deck.swap(i, j);
            draw.push(deck[i]);
        }

        // Reconstituer board complet et mains vilains
        let mut full_board: [Card;5] = [Card{rank: Rank::Two, suit: Suit::Clubs};5];
        full_board[..board.len()].copy_from_slice(board);
        for i in 0..need_board { full_board[board.len() + i] = draw[i]; }

        // mains vilains
        let mut offs = need_board;
        let mut villains: Vec<[Card;2]> = Vec::with_capacity(n_villains);
        for _ in 0..n_villains {
            villains.push([draw[offs], draw[offs+1]]);
            offs += 2;
        }

        // Évaluer héros
        let hero7 = [
            hole[0], hole[1],
            full_board[0], full_board[1], full_board[2],
            full_board[3], full_board[4],
        ];
        let hero_rank = best5_of_7(&hero7);

        // Évaluer vilains
        let mut best_overall = hero_rank;
        let mut ties = 0usize;
        let mut hero_best = true;

        for v in &villains {
            let v7 = [
                v[0], v[1],
                full_board[0], full_board[1], full_board[2],
                full_board[3], full_board[4],
            ];
            let vr = best5_of_7(&v7);
            if vr > best_overall {
                best_overall = vr;
                hero_best = false;
                ties = 0;
            } else if vr == best_overall && hero_best { ties += 1; }
        }

        if hero_best {
            // si personne ne dépasse, mais certains égalent:
            // partage entre (1 + ties) joueurs
            let split = 1.0 / (1 + ties) as f64;
            hero_equity_sum += split;
        } else {
            // héros battu → 0
        }

        // Remettre en place (annuler les swaps) — on re-swap en sens inverse
        // (mais comme on n’a utilisé que les `need` premiers slots, on peut juste re-shuffle au prochain tour
        // en swapant une autre tranche; pour propreté on remet)
        for i in (0..need).rev() {
            let j = rng.gen_range(i..deck.len());
            deck.swap(i, j); // ré-randomise de toute façon
        }
    }

    (hero_equity_sum / samples as f64) as f32
}

// ---- 4) Helper “auto” selon la street (pratique pour l’agent) ----

/// Choix d’échantillons par street (rapide & précis pour l’agent)
pub fn estimate_equity_auto(
    hole: [Card;2],
    board: &[Card],
    n_villains: usize,
    seed: u64,
) -> f32 {
    let samples = match board.len() {
        0 => 50_000,   // préflop
        3 => 20_000,   // flop
        4 => 10_000,   // turn
        5 => 2_000,    // river
        _ => 10_000,
    };
    estimate_equity_mc(hole, board, n_villains.max(1), samples, seed)
}
