// poker-bots/src/random.rs
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha20Rng;

/// Bot aléatoire agnostique du simulateur.
/// Il choisit un index dans [0, n_actions).
#[derive(Debug)]
pub struct RandomBot {
    rng: ChaCha20Rng,
}

impl RandomBot {
    pub fn new() -> Self {
        Self { rng: ChaCha20Rng::from_seed([7; 32]) }
    }

    /// Choisit un index d'action parmi les `n_actions` proposées.
    pub fn pick(&mut self, n_actions: usize) -> usize {
        assert!(n_actions > 0, "pick() requires n_actions > 0");
        self.rng.gen_range(0..n_actions)
    }
}
