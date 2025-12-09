use rand::{SeedableRng, Rng};
use rand_chacha::ChaCha20Rng;

pub struct PRNG(pub ChaCha20Rng);

impl PRNG {
    pub fn from_seed(seed: u64) -> Self {
        let mut b = [0u8;32];
        b[..8].copy_from_slice(&seed.to_le_bytes());
        Self(ChaCha20Rng::from_seed(b))
    }
    pub fn shuffle<T>(&mut self, v: &mut [T]) {
        use rand::seq::SliceRandom;
        v.shuffle(&mut self.0);
    }
    pub fn gen_range_usize(&mut self, r: std::ops::Range<usize>) -> usize { self.0.gen_range(r) }
}
