use clap::Parser;

#[derive(Parser, Debug)]
#[command(name="tourney", about="NLHE 9-max elimination until last winner")]
struct Args {
    #[arg(long, default_value_t=100_000)] stack: i64,
    #[arg(long, default_value_t=42)] seed: u64,
}

fn main() {
    let args = Args::parse();
    let winner = poker_sim::selfplay::run_tournament_9max(args.seed, args.stack);
    println!("Vainqueur (seat index): {winner}");
}
