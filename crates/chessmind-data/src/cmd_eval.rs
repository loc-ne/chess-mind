use std::fs::{create_dir_all, File};
use std::io::{BufRead, BufReader};

use chessmind_core::canonical::{
    board_tokens, canonicalize_position, castling_ep_byte, compute_phase, compute_pk_hash,
    fen_to_canonical_string, fnv1a_64, move_to_standard_uci, parse_fen_chess960, split_bucket,
    split_name,
};
use chessmind_core::vocab::ActionVocab;
use chessmind_core::wdl::{cp_to_wdl, mate_to_wdl};
use serde::Deserialize;
use shakmaty::{uci::UciMove, CastlingMode, Color, Position};

use crate::schema::{write_parquet_rows, DatasetARow};

#[derive(Deserialize)]
struct EvalLine {
    fen: String,
    evals: Vec<EvalEntry>,
}

#[derive(Deserialize)]
struct EvalEntry {
    depth: u32,
    knodes: Option<u64>,
    pvs: Vec<PvEntry>,
}

#[derive(Deserialize)]
struct PvEntry {
    cp: Option<i32>,
    mate: Option<i32>,
    line: Option<String>,
}

pub fn run_build_eval(max_lines: Option<usize>, target_rows: usize) -> Result<(), Box<dyn std::error::Error>> {
    create_dir_all("output")?;
    let vocab = ActionVocab::build();
    let url = "https://database.lichess.org/lichess_db_eval.jsonl.zst";
    println!(
        "Streaming {} (max_lines={:?}, target_rows={}) ...",
        url, max_lines, target_rows
    );

    let resp = ureq::get(url).call()?;
    let decoder = zstd::stream::read::Decoder::new(resp.into_reader())?;
    let reader = BufReader::with_capacity(2 * 1024 * 1024, decoder);

    // Phase 1 pool organized by phase [0, 1, 2]
    let mut pools: [Vec<DatasetARow>; 3] = [Vec::new(), Vec::new(), Vec::new()];
    let pool_cap_per_phase = [
        (target_rows as f64 * 0.30 * 1.5) as usize,
        (target_rows as f64 * 0.45 * 1.5) as usize,
        (target_rows as f64 * 0.25 * 1.5) as usize,
    ];

    let mut scanned = 0usize;
    let mut kept_pool = 0usize;

    for line_res in reader.lines() {
        if let Some(limit) = max_lines {
            if scanned >= limit {
                break;
            }
        }
        scanned += 1;
        let line = line_res?;
        let Ok(rec) = serde_json::from_str::<EvalLine>(&line) else {
            continue;
        };

        // Filter depth >= 20
        let d20: Vec<&EvalEntry> = rec.evals.iter().filter(|e| e.depth >= 20 && !e.pvs.is_empty()).collect();
        if d20.is_empty() {
            continue;
        }

        // WDL source: max depth (tie-break knodes)
        let wdl_src = *d20.iter().max_by_key(|e| (e.depth, e.knodes.unwrap_or(0))).unwrap();
        // Policy source: deepest with len(pvs) >= 3, else == 2, else fallback to wdl_src
        let pol_src = d20
            .iter()
            .filter(|e| e.pvs.len() >= 3)
            .max_by_key(|e| (e.depth, e.knodes.unwrap_or(0)))
            .or_else(|| d20.iter().filter(|e| e.pvs.len() == 2).max_by_key(|e| (e.depth, e.knodes.unwrap_or(0))))
            .copied()
            .unwrap_or(wdl_src);

        let Ok(pos) = parse_fen_chess960(&rec.fen) else {
            continue;
        };
        if pos.is_game_over() {
            continue;
        }

        let is_black = pos.turn() == Color::Black;
        let pv0_wdl = &wdl_src.pvs[0];

        let (wdl, is_mate, mate_in) = if let Some(m) = pv0_wdl.mate {
            let m_stm = if is_black { -m } else { m };
            // Keep 5% of mates deterministically
            if fnv1a_64(rec.fen.as_bytes()) % 100 >= 5 {
                continue;
            }
            let mi = m_stm.unsigned_abs().min(255) as u8;
            (mate_to_wdl(m_stm), true, mi)
        } else if let Some(cp) = pv0_wdl.cp {
            let cp_stm = if is_black { -cp } else { cp };
            if cp_stm.abs() > 1000 {
                continue;
            }
            (cp_to_wdl(cp_stm), false, 0)
        } else {
            continue;
        };

        let (canon, flipped) = canonicalize_position(&pos);
        let fen_canonical = fen_to_canonical_string(&canon);

        // Phase 1 hash sampling (if full stream, 200/10000 = 2%; if capped sample, keep higher rate so pool fills)
        if max_lines.is_none() && (fnv1a_64(fen_canonical.as_bytes()) % 10_000) >= 200 {
            continue;
        }

        let (phase, _, _) = compute_phase(&canon);
        if pools[phase as usize].len() >= pool_cap_per_phase[phase as usize] {
            if pools.iter().enumerate().all(|(i, p)| p.len() >= pool_cap_per_phase[i]) {
                break;
            }
            continue;
        }

        // Build soft policy from pol_src
        let mut raw_moves: Vec<(i16, i32)> = Vec::new();
        let mut best_cp_stm: Option<i32> = None;

        for pv in pol_src.pvs.iter().take(5) {
            let Some(line_str) = pv.line.as_deref() else { continue };
            let Some(first_uci) = line_str.split_whitespace().next() else { continue };
            let Ok(uci) = first_uci.parse::<UciMove>() else { continue };
            let Ok(mv) = uci.to_move(&pos) else { continue };
            let std_uci = move_to_standard_uci(&mv, flipped).to_string();
            let Some(id) = vocab.get_id(&std_uci) else { continue };

            let score = if let Some(cp) = pv.cp {
                if is_black { -cp } else { cp }
            } else if let Some(m) = pv.mate {
                let m_stm = if is_black { -m } else { m };
                if m_stm > 0 { 10000 - m_stm } else { -10000 - m_stm }
            } else {
                continue;
            };

            if best_cp_stm.is_none() {
                best_cp_stm = Some(score);
            }
            if !raw_moves.iter().any(|(eid, _)| *eid == id) {
                raw_moves.push((id, score));
            }
        }

        if raw_moves.is_empty() {
            continue;
        }

        let best_s = best_cp_stm.unwrap();
        let filtered_moves: Vec<(i16, i32)> = raw_moves
            .into_iter()
            .filter(|(_, s)| best_s - *s <= 60)
            .collect();

        let mut policy_ids = Vec::with_capacity(filtered_moves.len());
        let mut policy_probs = Vec::with_capacity(filtered_moves.len());
        let mut sum_exp = 0.0f64;
        let mut exps = Vec::with_capacity(filtered_moves.len());
        for (id, s) in &filtered_moves {
            let e = ((*s - best_s) as f64 / 40.0).exp();
            sum_exp += e;
            exps.push(e);
            policy_ids.push(*id);
        }
        for e in exps {
            policy_probs.push((e / sum_exp) as f32);
        }

        let policy_is_hard = policy_ids.len() == 1;
        let pk_hash = compute_pk_hash(&canon);
        let bucket = split_bucket("chessmind-v3", pk_hash);
        let split = split_name(bucket).to_string();
        let _ = is_mate;

        pools[phase as usize].push(DatasetARow {
            fen_canonical,
            board_tokens: board_tokens(&canon),
            castling_ep: castling_ep_byte(&canon),
            source: "eval".to_string(),
            wdl: wdl.to_vec(),
            has_wdl: true,
            policy_ids,
            policy_probs,
            policy_is_hard,
            has_policy: true,
            motif_mask: 0,
            has_motif: false,
            mate_in,
            phase,
            src_depth: wdl_src.depth.min(255) as u8,
            src_npv: pol_src.pvs.len().min(255) as u8,
            puzzle_id: String::new(),
            puzzle_rating: 0,
            pk_hash,
            split,
        });
        kept_pool += 1;
    }

    // Phase 2: quota [30%, 45%, 25%]
    let quotas = [
        (target_rows as f64 * 0.30) as usize,
        (target_rows as f64 * 0.45) as usize,
        (target_rows as f64 * 0.25) as usize,
    ];
    let mut final_rows = Vec::with_capacity(target_rows);
    for (p_idx, pool) in pools.into_iter().enumerate() {
        let take_n = quotas[p_idx].min(pool.len());
        println!("Phase {} pool={} -> taking {}", p_idx, pool.len(), take_n);
        final_rows.extend(pool.into_iter().take(take_n));
    }

    write_parquet_rows("output/a_eval.parquet", &final_rows)?;
    println!(
        "Scanned {} lines (kept {} in pool), wrote {} rows to output/a_eval.parquet",
        scanned,
        kept_pool,
        final_rows.len()
    );
    Ok(())
}
