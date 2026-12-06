use std::collections::HashSet;
use std::fs::{create_dir_all, File};
use std::io::{BufRead, BufReader, BufWriter, Write};

use chessmind_core::canonical::{
    canonicalize_position, compute_phase, compute_pk_hash, fen_to_canonical_string,
    parse_fen_chess960, split_bucket, split_name,
};
use chessmind_core::features::{compute_state_diff, extract_facts};
use chessmind_core::vocab::ActionVocab;
use serde::Deserialize;
use sha2::{Digest, Sha256};
use shakmaty::{san::San, uci::UciMove, Position};

use crate::sf::SfWorker;

#[derive(Deserialize)]
struct EvalLine {
    fen: String,
    evals: Vec<EvalEntry>,
}

#[derive(Deserialize)]
struct EvalEntry {
    depth: u32,
}

#[derive(Deserialize)]
struct PuzzleCandidate {
    puzzle_id: String,
    game_id: String,
    fen_canonical: String,
    rating: u16,
    motif_mask: u32,
    policy_ids: Vec<i16>,
    pk_hash: u64,
}

fn sha256_file(path: &str) -> Result<String, Box<dyn std::error::Error>> {
    let mut f = File::open(path)?;
    let mut hasher = Sha256::new();
    std::io::copy(&mut f, &mut hasher)?;
    Ok(hex::encode(hasher.finalize()))
}

pub fn run_build_c() -> Result<(), Box<dyn std::error::Error>> {
    create_dir_all("output/chessmind_benchmark_v1")?;
    let vocab = ActionVocab::build();

    let mut c_fens: HashSet<String> = HashSet::new();
    let mut c_game_ids: HashSet<String> = HashSet::new();

    // 1. bench_puzzles (900 = 18 motifs x 50) from output/puzzle_test_candidates.jsonl
    let cand_file = File::open("output/puzzle_test_candidates.jsonl")?;
    let mut cands: Vec<PuzzleCandidate> = Vec::new();
    for line in BufReader::new(cand_file).lines() {
        let l = line?;
        if let Ok(c) = serde_json::from_str::<PuzzleCandidate>(&l) {
            cands.push(c);
        }
    }

    let mut bench_puzzles = Vec::new();
    let mut used_puz: HashSet<String> = HashSet::new();
    for m_idx in 0..18u32 {
        let bit = 1u32 << m_idx;
        let mut count = 0usize;
        for c in &cands {
            if count >= 50 {
                break;
            }
            if (c.motif_mask & bit) != 0 && !used_puz.contains(&c.puzzle_id) {
                used_puz.insert(c.puzzle_id.clone());
                c_fens.insert(c.fen_canonical.clone());
                if !c.game_id.is_empty() {
                    c_game_ids.insert(c.game_id.clone());
                }
                bench_puzzles.push(serde_json::json!({
                    "puzzle_id": c.puzzle_id,
                    "fen_canonical": c.fen_canonical,
                    "rating": c.rating,
                    "motif_mask": c.motif_mask,
                    "policy_ids": c.policy_ids,
                    "pk_hash": c.pk_hash,
                }));
                count += 1;
            }
        }
        println!("bench_puzzles motif[{}]: {} samples", m_idx, count);
    }

    let mut bp_w = BufWriter::new(File::create("output/chessmind_benchmark_v1/bench_puzzles.jsonl")?);
    for item in &bench_puzzles {
        writeln!(bp_w, "{}", item)?;
    }
    bp_w.flush()?;

    // 2. Collect 1,500 test-bucket FENs from eval stream (500 bench_eval + 500 bench_strategic + 500 bench_counterfactual)
    let eval_url = "https://database.lichess.org/lichess_db_eval.jsonl.zst";
    println!("Streaming {} to collect 1,500 test-bucket FENs for Dataset C...", eval_url);
    let resp = ureq::get(eval_url).call()?;
    let decoder = zstd::stream::read::Decoder::new(resp.into_reader())?;
    let reader = BufReader::with_capacity(2 * 1024 * 1024, decoder);

    let mut test_fens: Vec<(String, u8)> = Vec::new();
    let mut seen_pk: HashSet<u64> = HashSet::new();

    for line_res in reader.lines() {
        if test_fens.len() >= 1500 {
            break;
        }
        let line = line_res?;
        let Ok(rec) = serde_json::from_str::<EvalLine>(&line) else {
            continue;
        };
        if !rec.evals.iter().any(|e| e.depth >= 20) {
            continue;
        }
        let Ok(pos) = parse_fen_chess960(&rec.fen) else {
            continue;
        };
        if pos.is_game_over() || pos.legal_moves().len() < 2 {
            continue;
        }
        let (canon, _) = canonicalize_position(&pos);
        let pk_hash = compute_pk_hash(&canon);
        let bucket = split_bucket("chessmind-v3", pk_hash);
        if split_name(bucket) != "test" {
            continue;
        }
        if !seen_pk.insert(pk_hash) {
            continue;
        }
        let fen_c = fen_to_canonical_string(&canon);
        if c_fens.contains(&fen_c) {
            continue;
        }
        c_fens.insert(fen_c.clone());
        let (phase, _, _) = compute_phase(&canon);
        test_fens.push((fen_c, phase));
    }

    let mut sf = SfWorker::spawn(64);

    // 2a. bench_eval (500) -> SF19 WDL (nodes=50000) + best move
    let mut be_w = BufWriter::new(File::create("output/chessmind_benchmark_v1/bench_eval.jsonl")?);
    for (fen, phase) in test_fens.iter().take(500) {
        if let Some((cp, wdl, best_uci)) = sf.eval_nodes_wdl(fen, 50_000) {
            let best_id = vocab.get_id(&best_uci);
            writeln!(
                be_w,
                "{}",
                serde_json::json!({
                    "fen_canonical": fen,
                    "phase": phase,
                    "sf19_cp": cp,
                    "sf19_wdl": wdl,
                    "best_uci": best_uci,
                    "best_action_id": best_id,
                    "engine": "stockfish-19",
                    "nnue": "nn-1a298aa575a0.nnue",
                    "nodes": 50000
                })
            )?;
        }
    }
    be_w.flush()?;

    // 2b. bench_strategic (500) -> deterministic shakmaty facts
    let mut bs_w = BufWriter::new(File::create("output/chessmind_benchmark_v1/bench_strategic.jsonl")?);
    for (fen, phase) in test_fens.iter().skip(500).take(500) {
        let pos = parse_fen_chess960(fen)?;
        let facts = extract_facts(&pos);
        writeln!(
            bs_w,
            "{}",
            serde_json::json!({
                "fen_canonical": fen,
                "phase": phase,
                "facts": facts
            })
        )?;
    }
    bs_w.flush()?;

    // 2c. bench_counterfactual (500) -> SF19 depth=16/20 counterfactual tool output
    let mut bc_w = BufWriter::new(File::create("output/chessmind_benchmark_v1/bench_counterfactual.jsonl")?);
    for (fen, phase) in test_fens.iter().skip(1000).take(500) {
        let pos = parse_fen_chess960(fen)?;
        let mpv = sf.eval_depth_multipv(fen, &[], 16, 2, None);
        if mpv.len() < 2 || mpv[0].1.is_empty() || mpv[1].1.is_empty() {
            continue;
        }
        let best_uci = &mpv[0].1[0];
        let alt_uci = &mpv[1].1[0];
        let Ok(u_best) = best_uci.parse::<UciMove>() else { continue };
        let Ok(m_best) = u_best.to_move(&pos) else { continue };
        let Ok(u_alt) = alt_uci.parse::<UciMove>() else { continue };
        let Ok(m_alt) = u_alt.to_move(&pos) else { continue };

        let best_san = San::from_move(&pos, &m_best).to_string();
        let alt_san = San::from_move(&pos, &m_alt).to_string();

        // Convert alt PV to SAN
        let mut cur = pos.clone();
        let mut pv_san = Vec::new();
        for u_str in mpv[1].1.iter().take(8) {
            if let Ok(u) = u_str.parse::<UciMove>() {
                if let Ok(mv) = u.to_move(&cur) {
                    pv_san.push(San::from_move(&cur, &mv).to_string());
                    cur.play_unchecked(&mv);
                    continue;
                }
            }
            break;
        }
        let (diff, delta) = compute_state_diff(&pos, &pv_san).unwrap_or_default();

        writeln!(
            bc_w,
            "{}",
            serde_json::json!({
                "fen_canonical": fen,
                "phase": phase,
                "engine": "stockfish-19",
                "nnue": "nn-1a298aa575a0.nnue",
                "depth": 16,
                "best": {"san": best_san, "eval_cp": mpv[0].0},
                "hypothetical": {"san": alt_san, "eval_cp": mpv[1].0, "pv_san": pv_san, "material_delta_pawns": delta},
                "state_diff": diff
            })
        )?;
    }
    bc_w.flush()?;

    // Save exclusion lists & SHA-256 lock
    let mut cf_w = BufWriter::new(File::create("output/c_fens.txt")?);
    for f in &c_fens {
        writeln!(cf_w, "{}", f)?;
    }
    cf_w.flush()?;

    let mut cg_w = BufWriter::new(File::create("output/c_game_ids.txt")?);
    for g in &c_game_ids {
        writeln!(cg_w, "{}", g)?;
    }
    cg_w.flush()?;

    let mut sha_w = BufWriter::new(File::create("output/dataset_c_sha256.txt")?);
    for fname in [
        "output/chessmind_benchmark_v1/bench_puzzles.jsonl",
        "output/chessmind_benchmark_v1/bench_eval.jsonl",
        "output/chessmind_benchmark_v1/bench_strategic.jsonl",
        "output/chessmind_benchmark_v1/bench_counterfactual.jsonl",
    ] {
        let h = sha256_file(fname)?;
        writeln!(sha_w, "{}  {}", h, fname)?;
        println!("SHA-256 {} -> {}", fname, h);
    }
    sha_w.flush()?;
    println!("Dataset C locked! Total excluded FENs={}, GameIds={}", c_fens.len(), c_game_ids.len());
    Ok(())
}
