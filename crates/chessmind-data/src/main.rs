mod cmd_b2;
mod cmd_c;
mod cmd_eval;
mod cmd_merge_b1;
mod cmd_vocab_puzzle;
mod schema;
mod sf;

use std::env;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = env::args().collect();
    let cmd = args.get(1).map(String::as_str).unwrap_or("help");

    match cmd {
        "build-vocab" => cmd_vocab_puzzle::run_build_vocab(),
        "build-puzzle" => cmd_vocab_puzzle::run_build_puzzle(),
        "build-c" => cmd_c::run_build_c(),
        "build-eval" => {
            let max_lines = args.get(2).and_then(|s| s.parse::<usize>().ok());
            let target_rows = args.get(3).and_then(|s| s.parse::<usize>().ok()).unwrap_or(1_750_000);
            cmd_eval::run_build_eval(max_lines, target_rows)
        }
        "merge-split" => cmd_merge_b1::run_merge_split(),
        "audit" => cmd_merge_b1::run_audit(),
        "gen-b1" => {
            let target = args.get(2).and_then(|s| s.parse::<usize>().ok()).unwrap_or(50_000);
            cmd_merge_b1::run_gen_b1(target)
        }
        "gen-b2" => {
            let target = args.get(2).and_then(|s| s.parse::<usize>().ok()).unwrap_or(1_000);
            cmd_b2::run_gen_b2(target)
        }
        _ => {
            println!("Usage: chessmind-data <build-vocab|build-puzzle|build-c|build-eval|merge-split|audit|gen-b1|gen-b2>");
            Ok(())
        }
    }
}
