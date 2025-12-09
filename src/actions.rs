use crate::state::{TableState, Action};
use crate::rules::NlStructure;

/// Construit un set d’actions NLHE:
/// - Fold (toujours)
/// - Check si to_call==0 sinon Call(to_call)
/// - 3 tailles de mise/relance (min, ~3x, all-in)
///   * si to_call==0  -> Bet(to_amt)
///   * si to_call>0   -> RaiseTo(to_amt)
pub fn legal_actions_nl(ts: &TableState, rules: NlStructure) -> Vec<Action> {
    let seat = ts.hand.to_act;

    // Joueur inactif → aucune action
    if ts.players[seat].sitting_out || ts.players[seat].has_folded || ts.players[seat].all_in {
        return vec![];
    }

    let me_stack = ts.players[seat].stack;
    let to_call   = (ts.hand.current_bet - ts.hand.put_in_street[seat]).max(0);

    let mut actions: Vec<Action> = Vec::with_capacity(8);

    // Toujours possible
    actions.push(Action::Fold);

    // Check vs Call
    if to_call == 0 {
        actions.push(Action::Check);
    } else {
        let call_amt = to_call.min(me_stack);
        if call_amt > 0 {
            actions.push(Action::Call(call_amt));
        }
    }

    // Construction des tailles
    if me_stack > 0 {
        // min incrément si déjà une relance, sinon = BB
        let min_raise_incr = if ts.hand.last_raise_incr > 0 { ts.hand.last_raise_incr } else { rules.bb };

        // cible "min_to" (en valeur absolue de mise courante sur la table)
        let mut min_to = ts.hand.current_bet + min_raise_incr;
        if ts.hand.current_bet == 0 {
            // pas de mise encore : la plus petite mise cible ≈ BB
            min_to = rules.bb.max(1);
        }

        // cible "pot-like" ~ 3× (raisonnable, simple)
        let pot_like_to = if to_call > 0 {
            // current_bet + 2*to_call (= 3-bet au sens *to amount*)
            (ts.hand.current_bet + 2 * to_call).max(min_to)
        } else {
            // préflop sans mise : ~3BB
            (rules.bb * 3).max(min_to)
        };

        // cible all-in (to amount) = ce qu'on a déjà mis + tout notre stack
        let allin_to = ts.hand.put_in_street[seat] + me_stack;

        // helper pour vérifier qu'on peut atteindre la cible (besoin <= stack)
        let mut maybe_push_to = |to_amt: i64| {
            if to_amt > ts.hand.current_bet {
                let need = to_amt - ts.hand.put_in_street[seat];
                if need > 0 && need <= me_stack {
                    if to_call == 0 {
                        // Pas de mise à payer → c'est un Bet
                        actions.push(Action::Bet(to_amt));
                    } else {
                        // Il y a une mise à payer → c'est une RaiseTo
                        actions.push(Action::RaiseTo(to_amt));
                    }
                }
            }
        };

        maybe_push_to(min_to);
        maybe_push_to(pot_like_to);
        maybe_push_to(allin_to);
    }

    // Ordre stable: Fold < Check < Call < Bet(<petit..grand>) < RaiseTo(<petit..grand>)
    actions.sort_by_key(|a| match *a {
        Action::Fold          => (0, 0i64),
        Action::Check         => (1, 0),
        Action::Call(x)       => (2, x),
        Action::Bet(x)        => (3, x),
        Action::RaiseTo(x)    => (4, x),
    });

    // Déduplication **exacte** (garde plusieurs tailles distinctes)
    actions.dedup();

    actions
}
