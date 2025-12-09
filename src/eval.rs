use crate::cards::Card;
use std::collections::HashMap;

#[derive(Copy, Clone, Eq, PartialEq, Ord, PartialOrd, Debug, Hash)]
pub enum HandCat {
    HighCard=1, Pair=2, TwoPair=3, Trips=4, Straight=5, Flush=6, FullHouse=7, Quads=8, StraightFlush=9,
}

#[derive(Copy, Clone, Eq, PartialEq, Ord, PartialOrd, Debug)]
pub struct HandRank { pub cat: HandCat, pub kickers: [u8; 5] }

fn sort_desc(v: &mut [u8]) { v.sort_unstable_by(|a,b| b.cmp(a)); }
fn unique_desc(mut v: Vec<u8>) -> Vec<u8> { v.sort_unstable_by(|a,b| b.cmp(a)); v.dedup(); v }

fn best_straight_high(distinct_desc: &[u8]) -> Option<u8> {
    if distinct_desc.len() < 5 { return None; }
    let mut ranks = distinct_desc.to_vec();
    if ranks.contains(&14) { ranks.push(1); }
    ranks.sort_unstable(); ranks.dedup();
    let mut run = 1; let mut best_high = None;
    for w in ranks.windows(2) {
        if w[1] == w[0] + 1 {
            run += 1; if run >= 5 { best_high = Some(w[1].max(5)); }
        } else { run = 1; }
    }
    best_high
}

pub fn best_rank(seven: &[Card; 7]) -> HandRank {
    // Comptes par rang et par couleur
    let mut counts: HashMap<u8, u8> = HashMap::with_capacity(7);
    let mut by_suit: [Vec<u8>; 4] = [vec![], vec![], vec![], vec![]];
    let mut all_ranks: Vec<u8> = Vec::with_capacity(7);

    for c in seven.iter() {
        let r = c.rank as u8;
        all_ranks.push(r);
        *counts.entry(r).or_insert(0) += 1;
        let s_idx = match c.suit as usize { x if x<4 => x, _=>0 };
        by_suit[s_idx].push(r);
    }
    sort_desc(&mut all_ranks);
    let distinct_desc = unique_desc(all_ranks.clone());

    // Flush / Straight Flush
    if let Some(fr) = by_suit.iter_mut().find(|v| v.len() >= 5) {
        sort_desc(fr);
        let frd = unique_desc(fr.clone());
        if let Some(h) = best_straight_high(&frd) {
            return HandRank { cat: HandCat::StraightFlush, kickers: [h,0,0,0,0] };
        }
        let mut ks = [0u8;5];
        ks.copy_from_slice(&fr[..5]);
        return HandRank { cat: HandCat::Flush, kickers: ks };
    }

    // Groupes par multiplicité
    let mut by4: Vec<u8> = vec![]; let mut by3: Vec<u8> = vec![]; let mut by2: Vec<u8> = vec![]; let mut by1: Vec<u8> = vec![];
    for (&r, &cnt) in counts.iter() {
        match cnt { 4=>by4.push(r), 3=>by3.push(r), 2=>by2.push(r), _=>by1.push(r) }
    }
    sort_desc(&mut by4); sort_desc(&mut by3); sort_desc(&mut by2); sort_desc(&mut by1);

    // Quads
    if let Some(&q) = by4.first() {
        let mut cand: Vec<u8> = distinct_desc.iter().copied().filter(|&x| x != q).collect();
        sort_desc(&mut cand);
        let k = *cand.first().unwrap_or(&0);
        return HandRank { cat: HandCat::Quads, kickers: [q,q,q,q,k] };
    }
    // Full House
    if let Some(&t) = by3.first() {
        if by3.len() >= 2 {
            let p = by3[1];
            return HandRank { cat: HandCat::FullHouse, kickers: [t,t,p,p,0] };
        }
        if let Some(&p) = by2.first() {
            return HandRank { cat: HandCat::FullHouse, kickers: [t,t,p,p,0] };
        }
    }
    // Straight
    if let Some(h) = best_straight_high(&distinct_desc) {
        return HandRank { cat: HandCat::Straight, kickers: [h,0,0,0,0] };
    }
    // Trips
    if let Some(&t) = by3.first() {
        let mut cand: Vec<u8> = distinct_desc.iter().copied().filter(|&x| x != t).collect();
        sort_desc(&mut cand);
        return HandRank { cat: HandCat::Trips, kickers: [t,t,t, *cand.first().unwrap_or(&0), *cand.get(1).unwrap_or(&0)] };
    }
    // Two Pair
    if by2.len() >= 2 {
        let (hi, lo) = if by2[0] > by2[1] { (by2[0], by2[1]) } else { (by2[1], by2[0]) };
        let mut cand: Vec<u8> = distinct_desc.iter().copied().filter(|&x| x != hi && x != lo).collect();
        sort_desc(&mut cand);
        return HandRank { cat: HandCat::TwoPair, kickers: [hi,hi,lo,lo,*cand.first().unwrap_or(&0)] };
    }
    // Pair
    if let Some(&p) = by2.first() {
        let mut cand: Vec<u8> = distinct_desc.iter().copied().filter(|&x| x != p).collect();
        sort_desc(&mut cand);
        return HandRank { cat: HandCat::Pair, kickers: [p,p, *cand.first().unwrap_or(&0), *cand.get(1).unwrap_or(&0), *cand.get(2).unwrap_or(&0)] };
    }
    // High Card
    let mut top5 = [0u8; 5];
    top5.copy_from_slice(&all_ranks[..5]);
    HandRank { cat: HandCat::HighCard, kickers: top5 }
}
