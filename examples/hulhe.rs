use clap::Parser;

#[derive(Parser, Debug)]
#[command(name="hulhe", about="Quick NLHE HU self-play (random policy)")]
struct Args {
    #[arg(long, default_value_t=10_000)] hands: usize,
    #[arg(long, default_value_t=42)] seed: u64,
}

fn main() {
    let args = Args::parse();
    let ev = poker_sim::selfplay::play_match(args.seed, args.hands);
    println!("Hands:{}  Seed:{}  Net EV(P0-P1):{}",
             args.hands, args.seed, ev);
}
