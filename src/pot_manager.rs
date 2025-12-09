#[derive(Clone, Debug)]
pub struct Pot { pub amount: i64, pub eligible: Vec<usize> }

/// Construit les side-pots à partir des contributions TOTALES (depuis le début de la main)
/// et d'un masque d'éligibilité de base (non-fold, non-sitout).
pub fn build_side_pots(total: &[i64], eligible_base: &[bool]) -> Vec<Pot> {
    let mut levels: Vec<i64> = total.iter().copied().filter(|&c| c > 0).collect();
    if levels.is_empty() { return vec![]; }
    levels.sort_unstable(); levels.dedup();

    let mut pots = Vec::new();
    let mut prev = 0;
    for &lvl in &levels {
        let slice = lvl - prev;
        if slice <= 0 { continue; }
        let mut amount = 0i64;
        let mut eligible = Vec::new();
        for (seat, &c) in total.iter().enumerate() {
            if c >= lvl {
                amount += slice;
                if eligible_base[seat] { eligible.push(seat); }
            }
        }
        if amount > 0 && !eligible.is_empty() {
            pots.push(Pot { amount, eligible });
        }
        prev = lvl;
    }
    pots
}
