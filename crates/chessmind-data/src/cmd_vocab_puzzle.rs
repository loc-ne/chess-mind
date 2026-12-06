use std::collections::HashSet;
use std::fs::{create_dir_all, File};
use std::io::{BufReader, BufWriter, Write};

use chessmind_core::canonical::{
    board_tokens, canonicalize_position, castling_ep_byte, compute_phase, compute_pk_hash,
    fen_to_canonical_string, move_to_standard_uci, parse_fen_chess960, split_bucket, split_name,
};
use chessmind_core::vocab::{encode_motif_mask, ActionVocab, MOTIFS};
use shakmaty::{uci::UciMove, Chess, Position};

use crate::schema::{write_parquet_rows, DatasetARow};

pub fn run_build_vocab() -> Result<(), Box<dyn std::error::Error>> {
    create_dir_all("vocab")?;
    let vocab = ActionVocab::build();
    std::fs::write("vocab/actions_1858.json", serde_json::to_string_pretty(&vocab.actions)?)?;
    std::fs::write("vocab/motifs_18.json", serde_json::to_string_pretty(&MOTIFS.to_vec())?)?;
    println!("Exported vocab/actions_1858.json ({} actions) and vocab/motifs_18.json ({} motifs)", vocab.actions.len(), MOTIFS.len());
    Ok(())
}

fn parse_mate_in(themes: &str) -> u8 {
    for tok in themes.split_whitespace() {
        match tok {
            "mateIn1" => return 1,
            "mateIn2" => return 2,
            "mateIn3" => return 3,
            "mateIn4" => return 4,
            "mateIn5" => return 5,
            _ => {}
        }
    }
    0
}

fn extract_game_id(game_url: &str) -> String {
    // Handles both "https://lichess.org/<id>/black#48" and "https://lichess.org/game/export/<id>#48"
    let base = game_url.split('#').next().unwrap_or("");
    let parts: Vec<&str> = base.split('/').collect();
    if parts.get(3).copied() == Some("game") {
        if parts.get(4).copied() == Some("export") {
            parts.get(5).copied().unwrap_or("").to_string()
        } else {
            parts.get(4).copied().unwrap_or("").to_string()
        }
    } else {
        parts.get(3).copied().unwrap_or("").to_string()
    }
}

pub fn run_build_puzzle() -> Result<(), Box<dyn std::error::Error>> {
    create_dir_all("output")?;
    let vocab = ActionVocab::build();
    let url = "https://database.lichess.org/lichess_db_puzzle.csv.zst";
    println!("Streaming {} ...", url);

    let resp = ureq::get(url).call()?;
    let decoder = zstd::stream::read::Decoder::new(resp.into_reader())?;
    let mut rdr = csv::ReaderBuilder::new()
        .has_headers(true)
        .from_reader(BufReader::with_capacity(2 * 1024 * 1024, decoder));

    let headers = rdr.headers()?.clone();
    let idx_id = headers.iter().position(|h| h == "PuzzleId").unwrap();
    let idx_fen = headers.iter().position(|h| h == "FEN").unwrap();
    let idx_moves = headers.iter().position(|h| h == "Moves").unwrap();
    let idx_rating = headers.iter().position(|h| h == "Rating").unwrap();
    let idx_rd = headers.iter().position(|h| h == "RatingDeviation").unwrap();
    let idx_pop = headers.iter().position(|h| h == "Popularity").unwrap();
    let idx_plays = headers.iter().position(|h| h == "NbPlays").unwrap();
    let idx_themes = headers.iter().position(|h| h == "Themes").unwrap();
    let idx_url = headers.iter().position(|h| h == "GameUrl").unwrap();

    // Rare motif bitmask (interference=8, xRayAttack=11, doubleCheck=4, zugzwang=16, backRankMate=17)
    let rare_mask: u32 = (1 << 8) | (1 << 11) | (1 << 4) | (1 << 16) | (1 << 17);

    let mut rare_rows: Vec<(DatasetARow, String)> = Vec::new();
    let mut bucket_rows: Vec<Vec<(DatasetARow, String)>> = vec![Vec::new(); 9];
    let mut test_c_candidates: Vec<String> = Vec::new();

    let mut total_filtered = 0usize;
    let mut replay_ok = 0usize;
    let mut replay_fail = 0usize;

    for result in rdr.records() {
        let rec = result?;
        let rd: i32 = rec.get(idx_rd).unwrap_or("999").parse().unwrap_or(999);
        let plays: i32 = rec.get(idx_plays).unwrap_or("0").parse().unwrap_or(0);
        let pop: i32 = rec.get(idx_pop).unwrap_or("-999").parse().unwrap_or(-999);
        if rd > 100 || plays < 100 || pop < 60 {
            continue;
        }
        total_filtered += 1;

        let puzzle_id = rec.get(idx_id).unwrap_or("").to_string();
        let fen_str = rec.get(idx_fen).unwrap_or("");
        let moves_str = rec.get(idx_moves).unwrap_or("");
        let rating: u16 = rec.get(idx_rating).unwrap_or("1500").parse().unwrap_or(1500);
        let themes = rec.get(idx_themes).unwrap_or("");
        let game_id = extract_game_id(rec.get(idx_url).unwrap_or(""));

        let moves: Vec<&str> = moves_str.split_whitespace().collect();
        if moves.len() < 2 {
            replay_fail += 1;
            continue;
        }

        let Ok(mut pos) = parse_fen_chess960(fen_str) else {
            replay_fail += 1;
            continue;
        };

        // Apply Moves[0]
        let Ok(uci0) = moves[0].parse::<UciMove>() else {
            replay_fail += 1;
            continue;
        };
        let Ok(mv0) = uci0.to_move(&pos) else {
            replay_fail += 1;
            continue;
        };
        pos.play_unchecked(&mv0);
        let solver_pos: Chess = pos.clone();

        // Replay remaining Moves[1..] to ensure 100% validity
        let mut valid_seq = true;
        for m_str in &moves[1..] {
            if let Ok(u) = m_str.parse::<UciMove>() {
                if let Ok(mv) = u.to_move(&pos) {
                    pos.play_unchecked(&mv);
                    continue;
                }
            }
            valid_seq = false;
            break;
        }
        if !valid_seq {
            replay_fail += 1;
            continue;
        }
        replay_ok += 1;

        let (canon, flipped) = canonicalize_position(&solver_pos);
        let pk_hash = compute_pk_hash(&canon);
        let bucket = split_bucket("chessmind-v3", pk_hash);
        let split = split_name(bucket).to_string();
        let (phase, _, _) = compute_phase(&canon);
        let mate_in = parse_mate_in(themes);
        let motif_mask = encode_motif_mask(themes);

        // Policy
        let mut policy_ids = Vec::new();
        let mut policy_probs = Vec::new();
        let mut policy_is_hard = true;

        if mate_in == 1 {
            // Find all legal checkmates
            let legals = solver_pos.legal_moves();
            for m in legals {
                let mut next = solver_pos.clone();
                next.play_unchecked(&m);
                if next.is_checkmate() {
                    let uci_std = move_to_standard_uci(&m, flipped).to_string();
                    if let Some(id) = vocab.get_id(&uci_std) {
                        if !policy_ids.contains(&id) {
                            policy_ids.push(id);
                        }
                    }
                }
            }
            if !policy_ids.is_empty() {
                let p = 1.0 / policy_ids.len() as f32;
                policy_probs = vec![p; policy_ids.len()];
                policy_is_hard = policy_ids.len() == 1;
            }
        }

        if policy_ids.is_empty() {
            let uci1 = moves[1].parse::<UciMove>().unwrap();
            let mv1 = uci1.to_move(&solver_pos).unwrap();
            let uci_std = move_to_standard_uci(&mv1, flipped).to_string();
            let Some(id) = vocab.get_id(&uci_std) else {
                continue;
            };
            policy_ids.push(id);
            policy_probs.push(1.0);
            policy_is_hard = true;
        }

        let fen_canonical = fen_to_canonical_string(&canon);

        // Collect test-bucket puzzles with motifs for Dataset C (bench_puzzles)
        if split == "test" && motif_mask != 0 && test_c_candidates.len() < 20_000 {
            let line = serde_json::json!({
                "puzzle_id": puzzle_id,
                "game_id": game_id,
                "fen_canonical": fen_canonical,
                "rating": rating,
                "motif_mask": motif_mask,
                "policy_ids": policy_ids,
                "pk_hash": pk_hash,
            })
            .to_string();
            test_c_candidates.push(line);
        }

        let row = DatasetARow {
            fen_canonical,
            board_tokens: board_tokens(&canon),
            castling_ep: castling_ep_byte(&canon),
            source: "puzzle".to_string(),
            wdl: vec![0.0, 0.0, 0.0],
            has_wdl: false,
            policy_ids,
            policy_probs,
            policy_is_hard,
            has_policy: true,
            motif_mask,
            has_motif: true,
            mate_in,
            phase,
            src_depth: 0,
            src_npv: 1,
            puzzle_id,
            puzzle_rating: rating,
            pk_hash,
            split,
        };

        if (motif_mask & rare_mask) != 0 {
            rare_rows.push((row, game_id));
        } else {
            let r_bucket = if rating < 1000 {
                0
            } else if rating >= 2400 {
                8
            } else {
                ((rating - 1000) / 200 + 1) as usize
            };
            if bucket_rows[r_bucket].len() < 60_000 {
                bucket_rows[r_bucket].push((row, game_id));
            }
        }
    }

    println!(
        "Filtered puzzles: {} | Replay OK: {} | Replay Fail: {} | Rare rows: {}",
        total_filtered,
        replay_ok,
        replay_fail,
        rare_rows.len()
    );

    // Combine up to 400,000 rows: keep all rare_rows (up to 150k) + stratified rating buckets
    let target = 400_000usize;
    let mut final_rows = Vec::with_capacity(target);
    let mut game_id_writer = BufWriter::new(File::create("output/puzzle_game_ids.tsv")?);
    let mut seen_fens: HashSet<String> = HashSet::with_capacity(target);

    for (r, gid) in rare_rows.into_iter().take(150_000) {
        if seen_fens.insert(r.fen_canonical.clone()) {
            writeln!(game_id_writer, "{}\t{}\t{}\t{}", r.puzzle_id, gid, r.pk_hash, r.split)?;
            final_rows.push(r);
        }
    }

    let rem = target.saturating_sub(final_rows.len());
    let per_bucket = rem / 9 + 1;
    for b in bucket_rows {
        for (r, gid) in b.into_iter().take(per_bucket) {
            if final_rows.len() >= target {
                break;
            }
            if seen_fens.insert(r.fen_canonical.clone()) {
                writeln!(game_id_writer, "{}\t{}\t{}\t{}", r.puzzle_id, gid, r.pk_hash, r.split)?;
                final_rows.push(r);
            }
        }
    }
    game_id_writer.flush()?;

    // Write test candidates for M2
    let mut tc_writer = BufWriter::new(File::create("output/puzzle_test_candidates.jsonl")?);
    for l in test_c_candidates {
        writeln!(tc_writer, "{}", l)?;
    }
    tc_writer.flush()?;

    write_parquet_rows("output/a_puzzle.parquet", &final_rows)?;
    println!("Wrote {} rows to output/a_puzzle.parquet", final_rows.len());
    Ok(())
}
