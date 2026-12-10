//! Chess World Model v4.1 Final — 2-Pass Multi-PV + 1-Ply Human Blunder Mining Builder
//!
//! Usage:
//!   zstd -dc -T0 lichess_db_eval.jsonl.zst | chess_wm_builder -raw /content/shards_v4_1_20m 20
//!
//! Pass 1 (Streaming Lichess JSONL -> Staging Shards + Compact Zobrist->Eval Map ~450MB RAM):
//!   1. Exact Zobrist deduplication (AHashSet / AHashMap<u64, i16>).
//!   2. Preserves short Mate-in-1..5 sequences (`pv_len` in 1..6 when terminal after pv_len).
//!   3. Stratified game-phase quotas (15% opening, 55% middlegame, 30% endgame) via piece count.
//!   4. Extracts Multi-PV Soft-Q candidates (`pvs[0..5]`), `cliff_delta_v = |V(PV1)-V(PV2)|`,
//!      and sharpest Multi-PV refutation trajectory (`offpv_moves[0..6]`).
//!   5. Deterministically routes `zhash % 200 == 0` (up to 100k rows) to `val_wm.parquet`.
//!
//! Pass 2 (Staging Shards -> Final Zero-Leakage `train/shard_XXX.parquet` + Blunder Enrichment):
//!   1. 0% Train/Val Leakage Guard: drops any train position with a 1-ply neighbor in `val_zobrist`.
//!   2. 1-Ply Human Blunder Mining: looks up non-PV legal moves in `all_eval_map` (20M table).
//!      When a real human blunder (Delta V >= 0.15) is found:
//!        - Appends it to `soft_q_moves` / `soft_q_winp` (for Soft-Q Policy Distillation).
//!        - Upgrades `offpv` when sharper than Multi-PV (or when Single-PV had no refutation).

use ahash::{AHashMap, AHashSet};
use arrow::array::{
    Array, ArrayRef, BooleanArray, BooleanBuilder, Float32Array, Float32Builder, Int32Array,
    Int32Builder, Int8Array, Int8Builder, StringArray, StringBuilder,
};
use arrow::datatypes::{DataType, Field, Schema};
use arrow::record_batch::RecordBatch;
use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;
use parquet::arrow::ArrowWriter;
use parquet::basic::{Compression, ZstdLevel};
use parquet::file::properties::WriterProperties;
use rand::rngs::SmallRng;
use rand::seq::SliceRandom;
use rand::SeedableRng;
use serde::Deserialize;
use shakmaty::fen::Fen;
use shakmaty::uci::UciMove;
use shakmaty::zobrist::{Zobrist64, ZobristHash};
use shakmaty::{CastlingMode, Chess, Color, EnPassantMode, Position, Role};
use std::env;
use std::fs::{self, File};
use std::io::{self, BufRead, BufReader};
use std::path::PathBuf;
use std::sync::Arc;

const ROWS_PER_SHARD: usize = 1_000_000;
const ROW_GROUP_SIZE: usize = 50_000;
const MAX_VAL_ROWS: usize = 100_000;
const MAX_PV_LEN: usize = 6;
const MAX_OFFPV_LEN: usize = 6;
const MAX_SOFT_Q: usize = 6;
const MIN_DEPTH: i32 = 18;

// Pack (eval_cp_white, is_mate) into i16 (2 bytes/entry -> ~450MB for 20M entries!)
// Mate encodings: +30000 (White mates), -30000 (Black mates). Regular cp clamped to [-10000, 10000].
#[inline]
fn pack_white_eval(cp_white: i32, is_mate: bool) -> i16 {
    if is_mate {
        if cp_white >= 0 { 30000 } else { -30000 }
    } else {
        cp_white.clamp(-10000, 10000) as i16
    }
}

#[inline]
fn unpack_eval_for_side(packed: i16, side: Color) -> (i32, bool) {
    let sign = if side == Color::White { 1 } else { -1 };
    if packed.abs() >= 25000 {
        let mate_w = if packed > 0 { 10000 } else { -10000 };
        (mate_w * sign, true)
    } else {
        ((packed as i32) * sign, false)
    }
}

#[derive(Deserialize)]
struct LichessLine {
    fen: String,
    evals: Vec<EvalBlock>,
}

#[derive(Deserialize)]
struct EvalBlock {
    #[serde(default)]
    depth: i32,
    #[serde(default)]
    pvs: Vec<PvEntry>,
}

#[derive(Deserialize)]
struct PvEntry {
    cp: Option<i32>,
    mate: Option<i32>,
    #[serde(default)]
    line: String,
}

fn eval_to_cp_and_mate(pv: &PvEntry, side: Color) -> Option<(i32, bool, i16)> {
    let sign = if side == Color::White { 1 } else { -1 };
    if let Some(m) = pv.mate {
        let white_cp = if m >= 0 { 10000 } else { -10000 };
        let oriented = white_cp * sign;
        return Some((oriented, true, pack_white_eval(white_cp, true)));
    }
    if let Some(cp) = pv.cp {
        let white_cp = cp.clamp(-10000, 10000);
        return Some((white_cp * sign, false, pack_white_eval(white_cp, false)));
    }
    None
}

#[inline]
fn cp_to_win_prob(eval_cp: i32, is_mate: bool) -> f32 {
    if is_mate {
        return if eval_cp >= 0 { 0.995 } else { 0.005 };
    }
    1.0 / (1.0 + (-(eval_cp as f32) / 400.0).exp())
}

/// Returns (valid_uci_moves, ends_in_game_over)
fn validate_uci_line(pos: &Chess, line: &str, max_plies: usize) -> (Vec<String>, bool) {
    let mut cur = pos.clone();
    let mut out = Vec::with_capacity(max_plies);
    for tok in line.split_whitespace().take(max_plies) {
        let parsed = match tok.parse::<UciMove>() {
            Ok(u) => u,
            Err(_) => break,
        };
        let mv = match parsed.to_move(&cur) {
            Ok(m) => m,
            Err(_) => break,
        };
        if !cur.is_legal(&mv) {
            break;
        }
        cur.play_unchecked(&mv);
        out.push(tok.to_string());
        if cur.is_game_over() {
            return (out, true);
        }
    }
    let ended = cur.is_game_over();
    (out, ended)
}

/// Stage classifier for stratified sampling: 0=Opening, 1=Middlegame, 2=Endgame
fn classify_stage(pos: &Chess) -> usize {
    let board = pos.board();
    let total_pieces = board.occupied().count();
    let non_pawns = (board.occupied() & !board.pawns() & !board.kings()).count();
    if non_pawns <= 6 || total_pieces <= 14 {
        2 // Endgame
    } else if total_pieces >= 28 && non_pawns >= 12 {
        0 // Opening
    } else {
        1 // Middlegame
    }
}

fn build_schema() -> Arc<Schema> {
    Arc::new(Schema::new(vec![
        Field::new("fen", DataType::Utf8, false),
        Field::new("eval_cp", DataType::Int32, false),
        Field::new("is_mate", DataType::Boolean, false),
        Field::new("pv_moves", DataType::Utf8, false),
        Field::new("pv_len", DataType::Int8, false),
        Field::new("offpv_moves", DataType::Utf8, false),
        Field::new("offpv_len", DataType::Int8, false),
        Field::new("offpv_eval_cp", DataType::Int32, false),
        Field::new("offpv_is_mate", DataType::Boolean, false),
        Field::new("has_offpv_eval", DataType::Boolean, false),
        Field::new("cliff_delta_v", DataType::Float32, false),
        Field::new("soft_q_moves", DataType::Utf8, false),
        Field::new("soft_q_winp", DataType::Utf8, false),
    ]))
}

struct ShardBuffer {
    fens: Vec<String>,
    eval_cps: Vec<i32>,
    is_mates: Vec<bool>,
    pv_moves: Vec<String>,
    pv_lens: Vec<i8>,
    offpv_moves: Vec<String>,
    offpv_lens: Vec<i8>,
    offpv_eval_cps: Vec<i32>,
    offpv_is_mates: Vec<bool>,
    has_offpv_evals: Vec<bool>,
    cliff_delta_vs: Vec<f32>,
    soft_q_moves: Vec<String>,
    soft_q_winps: Vec<String>,
}

impl ShardBuffer {
    fn with_capacity(cap: usize) -> Self {
        Self {
            fens: Vec::with_capacity(cap),
            eval_cps: Vec::with_capacity(cap),
            is_mates: Vec::with_capacity(cap),
            pv_moves: Vec::with_capacity(cap),
            pv_lens: Vec::with_capacity(cap),
            offpv_moves: Vec::with_capacity(cap),
            offpv_lens: Vec::with_capacity(cap),
            offpv_eval_cps: Vec::with_capacity(cap),
            offpv_is_mates: Vec::with_capacity(cap),
            has_offpv_evals: Vec::with_capacity(cap),
            cliff_delta_vs: Vec::with_capacity(cap),
            soft_q_moves: Vec::with_capacity(cap),
            soft_q_winps: Vec::with_capacity(cap),
        }
    }

    fn len(&self) -> usize {
        self.fens.len()
    }

    fn clear(&mut self) {
        self.fens.clear();
        self.eval_cps.clear();
        self.is_mates.clear();
        self.pv_moves.clear();
        self.pv_lens.clear();
        self.offpv_moves.clear();
        self.offpv_lens.clear();
        self.offpv_eval_cps.clear();
        self.offpv_is_mates.clear();
        self.has_offpv_evals.clear();
        self.cliff_delta_vs.clear();
        self.soft_q_moves.clear();
        self.soft_q_winps.clear();
    }

    #[allow(clippy::too_many_arguments)]
    fn push(
        &mut self,
        fen: String,
        eval_cp: i32,
        is_mate: bool,
        pv_moves: String,
        pv_len: i8,
        offpv_moves: String,
        offpv_len: i8,
        offpv_eval_cp: i32,
        offpv_is_mate: bool,
        has_offpv_eval: bool,
        cliff_delta_v: f32,
        soft_q_moves: String,
        soft_q_winp: String,
    ) {
        self.fens.push(fen);
        self.eval_cps.push(eval_cp);
        self.is_mates.push(is_mate);
        self.pv_moves.push(pv_moves);
        self.pv_lens.push(pv_len);
        self.offpv_moves.push(offpv_moves);
        self.offpv_lens.push(offpv_len);
        self.offpv_eval_cps.push(offpv_eval_cp);
        self.offpv_is_mates.push(offpv_is_mate);
        self.has_offpv_evals.push(has_offpv_eval);
        self.cliff_delta_vs.push(cliff_delta_v);
        self.soft_q_moves.push(soft_q_moves);
        self.soft_q_winps.push(soft_q_winp);
    }

    fn write_parquet(&self, path: &PathBuf) -> io::Result<()> {
        let schema = build_schema();
        let file = File::create(path)?;
        let props = WriterProperties::builder()
            .set_compression(Compression::ZSTD(ZstdLevel::try_new(3).unwrap()))
            .set_max_row_group_size(ROW_GROUP_SIZE)
            .build();
        let mut writer = ArrowWriter::try_new(file, schema.clone(), Some(props))
            .map_err(|e| io::Error::new(io::ErrorKind::Other, e))?;

        let n = self.len();
        for start in (0..n).step_by(ROW_GROUP_SIZE) {
            let end = (start + ROW_GROUP_SIZE).min(n);

            let mut b_fen = StringBuilder::new();
            let mut b_cp = Int32Builder::new();
            let mut b_mate = BooleanBuilder::new();
            let mut b_pv = StringBuilder::new();
            let mut b_pv_len = Int8Builder::new();
            let mut b_off = StringBuilder::new();
            let mut b_off_len = Int8Builder::new();
            let mut b_off_cp = Int32Builder::new();
            let mut b_off_mate = BooleanBuilder::new();
            let mut b_has_off = BooleanBuilder::new();
            let mut b_cliff = Float32Builder::new();
            let mut b_sq_m = StringBuilder::new();
            let mut b_sq_w = StringBuilder::new();

            for i in start..end {
                b_fen.append_value(&self.fens[i]);
                b_cp.append_value(self.eval_cps[i]);
                b_mate.append_value(self.is_mates[i]);
                b_pv.append_value(&self.pv_moves[i]);
                b_pv_len.append_value(self.pv_lens[i]);
                b_off.append_value(&self.offpv_moves[i]);
                b_off_len.append_value(self.offpv_lens[i]);
                b_off_cp.append_value(self.offpv_eval_cps[i]);
                b_off_mate.append_value(self.offpv_is_mates[i]);
                b_has_off.append_value(self.has_offpv_evals[i]);
                b_cliff.append_value(self.cliff_delta_vs[i]);
                b_sq_m.append_value(&self.soft_q_moves[i]);
                b_sq_w.append_value(&self.soft_q_winps[i]);
            }

            let cols: Vec<ArrayRef> = vec![
                Arc::new(b_fen.finish()),
                Arc::new(b_cp.finish()),
                Arc::new(b_mate.finish()),
                Arc::new(b_pv.finish()),
                Arc::new(b_pv_len.finish()),
                Arc::new(b_off.finish()),
                Arc::new(b_off_len.finish()),
                Arc::new(b_off_cp.finish()),
                Arc::new(b_off_mate.finish()),
                Arc::new(b_has_off.finish()),
                Arc::new(b_cliff.finish()),
                Arc::new(b_sq_m.finish()),
                Arc::new(b_sq_w.finish()),
            ];
            let batch = RecordBatch::try_new(schema.clone(), cols)
                .map_err(|e| io::Error::new(io::ErrorKind::Other, e))?;
            writer
                .write(&batch)
                .map_err(|e| io::Error::new(io::ErrorKind::Other, e))?;
        }

        writer
            .close()
            .map_err(|e| io::Error::new(io::ErrorKind::Other, e))?;
        Ok(())
    }
}

fn run_pass2_enrich(
    staging_paths: &[PathBuf],
    train_dir: &PathBuf,
    all_eval_map: &AHashMap<u64, i16>,
    val_zobrist: &AHashSet<u64>,
    max_shards: usize,
) -> io::Result<()> {
    fs::create_dir_all(train_dir)?;
    let mut out_buf = ShardBuffer::with_capacity(ROWS_PER_SHARD);
    let mut shard_idx: usize = 0;
    let mut leaked_dropped: u64 = 0;
    let mut blunders_mined: u64 = 0;
    let mut blunders_upgraded_offpv: u64 = 0;

    for st_path in staging_paths {
        if shard_idx >= max_shards {
            break;
        }
        let file = File::open(st_path)?;
        let reader = ParquetRecordBatchReaderBuilder::try_new(file)
            .map_err(|e| io::Error::new(io::ErrorKind::Other, e))?
            .with_batch_size(16_384)
            .build()
            .map_err(|e| io::Error::new(io::ErrorKind::Other, e))?;

        for batch_res in reader {
            let batch = batch_res.map_err(|e| io::Error::new(io::ErrorKind::Other, e))?;
            let c_fen = batch.column(0).as_any().downcast_ref::<StringArray>().unwrap();
            let c_cp = batch.column(1).as_any().downcast_ref::<Int32Array>().unwrap();
            let c_mate = batch.column(2).as_any().downcast_ref::<BooleanArray>().unwrap();
            let c_pv = batch.column(3).as_any().downcast_ref::<StringArray>().unwrap();
            let c_pv_len = batch.column(4).as_any().downcast_ref::<Int8Array>().unwrap();
            let c_off = batch.column(5).as_any().downcast_ref::<StringArray>().unwrap();
            let c_off_len = batch.column(6).as_any().downcast_ref::<Int8Array>().unwrap();
            let c_off_cp = batch.column(7).as_any().downcast_ref::<Int32Array>().unwrap();
            let c_off_mate = batch.column(8).as_any().downcast_ref::<BooleanArray>().unwrap();
            let c_has_off = batch.column(9).as_any().downcast_ref::<BooleanArray>().unwrap();
            let c_cliff = batch.column(10).as_any().downcast_ref::<Float32Array>().unwrap();
            let c_sq_m = batch.column(11).as_any().downcast_ref::<StringArray>().unwrap();
            let c_sq_w = batch.column(12).as_any().downcast_ref::<StringArray>().unwrap();

            for i in 0..batch.num_rows() {
                let fen_str = c_fen.value(i);
                let pos: Chess = match fen_str.parse::<Fen>().ok().and_then(|f| f.into_position(CastlingMode::Standard).ok()) {
                    Some(p) => p,
                    None => continue,
                };

                let eval_cp = c_cp.value(i);
                let is_mate = c_mate.value(i);
                let p0 = cp_to_win_prob(eval_cp, is_mate);
                let side = pos.turn();

                let mut sq_moves: Vec<String> = c_sq_m.value(i).split_whitespace().map(|s| s.to_string()).collect();
                let mut sq_winps: Vec<String> = c_sq_w.value(i).split_whitespace().map(|s| s.to_string()).collect();

                let mut off_moves = c_off.value(i).to_string();
                let mut off_len = c_off_len.value(i);
                let mut off_cp = c_off_cp.value(i);
                let mut off_mate = c_off_mate.value(i);
                let mut has_off = c_has_off.value(i);

                // Scan legal 1-ply neighbors:
                //  (a) Leakage guard: drop if ANY 1-ply neighbor is inside val_zobrist.
                //  (b) Blunder mining: find sharpest non-PV neighbor in all_eval_map (Delta V >= 0.15).
                let mut touches_val = false;
                let mut best_blunder: Option<(String, i32, bool, f32)> = None;

                for mv in pos.legal_moves() {
                    let mut next_pos = pos.clone();
                    next_pos.play_unchecked(&mv);
                    let next_hash = next_pos.zobrist_hash::<Zobrist64>(EnPassantMode::Legal).0;

                    if val_zobrist.contains(&next_hash) {
                        touches_val = true;
                        break;
                    }

                    if let Some(&packed_next) = all_eval_map.get(&next_hash) {
                        let uci_str = mv.to_uci(CastlingMode::Standard).to_string();
                        if sq_moves.iter().any(|m| m == &uci_str) {
                            continue;
                        }
                        // Unpack neighbor eval from ROOT side's perspective!
                        let (cp_root, mate_root) = unpack_eval_for_side(packed_next, side);
                        let p_after = cp_to_win_prob(cp_root, mate_root);
                        let dv = p0 - p_after;
                        if dv >= 0.15 {
                            let replace = match &best_blunder {
                                None => true,
                                Some((_, _, _, prev_dv)) => dv > *prev_dv,
                            };
                            if replace {
                                best_blunder = Some((uci_str, cp_root, mate_root, dv));
                            }
                        }
                    }
                }

                if touches_val {
                    leaked_dropped += 1;
                    continue;
                }

                if let Some((b_uci, b_cp, b_mate, b_dv)) = best_blunder {
                    blunders_mined += 1;
                    if sq_moves.len() < MAX_SOFT_Q {
                        let b_winp = cp_to_win_prob(b_cp, b_mate);
                        sq_moves.push(b_uci.clone());
                        sq_winps.push(format!("{:.4}", b_winp));
                    }
                    // Upgrade Off-PV if Single-PV lacked eval OR mined blunder is dramatically sharper
                    let cur_off_dv = if has_off { (p0 - cp_to_win_prob(off_cp, off_mate)).max(0.0) } else { -1.0 };
                    if !has_off || (b_dv >= 0.25 && cur_off_dv < 0.15) {
                        off_moves = b_uci;
                        off_len = 1;
                        off_cp = b_cp;
                        off_mate = b_mate;
                        has_off = true;
                        blunders_upgraded_offpv += 1;
                    }
                }

                out_buf.push(
                    fen_str.to_string(),
                    eval_cp,
                    is_mate,
                    c_pv.value(i).to_string(),
                    c_pv_len.value(i),
                    off_moves,
                    off_len,
                    off_cp,
                    off_mate,
                    has_off,
                    c_cliff.value(i),
                    sq_moves.join(" "),
                    sq_winps.join(" "),
                );

                if out_buf.len() >= ROWS_PER_SHARD {
                    let shard_path = train_dir.join(format!("shard_{:03}.parquet", shard_idx));
                    out_buf.write_parquet(&shard_path)?;
                    eprintln!(
                        "[Pass 2] Wrote {:?} (1M rows) | mined_blunders={} (upgraded={}) | leaked_dropped={}",
                        shard_path, blunders_mined, blunders_upgraded_offpv, leaked_dropped
                    );
                    out_buf.clear();
                    shard_idx += 1;
                    if shard_idx >= max_shards {
                        break;
                    }
                }
            }
        }
    }

    if shard_idx < max_shards && out_buf.len() > 0 {
        let shard_path = train_dir.join(format!("shard_{:03}.parquet", shard_idx));
        out_buf.write_parquet(&shard_path)?;
        eprintln!("[Pass 2] Flushed final partial {:?} ({} rows)", shard_path, out_buf.len());
    }
    Ok(())
}

fn main() -> io::Result<()> {
    let args: Vec<String> = env::args().collect();
    let (out_dir, max_shards) = if args.len() >= 4 && args[1] == "-raw" {
        (PathBuf::from(&args[2]), args[3].parse::<usize>().unwrap_or(20))
    } else if args.len() >= 3 {
        (PathBuf::from(&args[1]), args[2].parse::<usize>().unwrap_or(20))
    } else {
        eprintln!("Usage: zstd -dc lichess_db_eval.jsonl.zst | chess_wm_builder -raw <out_dir> <max_shards>");
        std::process::exit(1);
    };

    let staging_dir = out_dir.join("_staging");
    let train_dir = out_dir.join("train");
    fs::create_dir_all(&staging_dir)?;

    let target_train_rows = max_shards * ROWS_PER_SHARD;
    // Soft stratified ceilings: ~15% opening, ~55% middlegame, ~30% endgame (with 5% buffer)
    let stage_caps: [usize; 3] = [
        ((target_train_rows as f64) * 0.16) as usize,
        ((target_train_rows as f64) * 0.58) as usize,
        ((target_train_rows as f64) * 0.35) as usize,
    ];
    let mut stage_counts: [usize; 3] = [0, 0, 0];

    let stdin = io::stdin();
    let reader = BufReader::with_capacity(4 * 1024 * 1024, stdin.lock());

    let mut all_eval_map: AHashMap<u64, i16> = AHashMap::with_capacity(target_train_rows + MAX_VAL_ROWS);
    let mut val_zobrist: AHashSet<u64> = AHashSet::with_capacity(MAX_VAL_ROWS);

    let mut stage_buf = ShardBuffer::with_capacity(ROWS_PER_SHARD);
    let mut val_buf = ShardBuffer::with_capacity(MAX_VAL_ROWS);
    let mut staging_paths: Vec<PathBuf> = Vec::new();
    let mut rng = SmallRng::seed_from_u64(42);

    let mut total_staged: usize = 0;
    let mut short_mates_kept: u64 = 0;
    // Stage 2% extra rows to compensate for zero-leakage filtering in Pass 2
    let staging_target = target_train_rows + (target_train_rows / 50).max(20_000);

    for line_res in reader.lines() {
        let line = match line_res {
            Ok(l) => l,
            Err(_) => break,
        };
        let entry: LichessLine = match serde_json::from_str(&line) {
            Ok(v) => v,
            Err(_) => continue,
        };

        let block = match entry
            .evals
            .iter()
            .filter(|eb| eb.depth >= MIN_DEPTH && !eb.pvs.is_empty())
            .max_by_key(|eb| (eb.pvs.len() >= 2, eb.depth))
        {
            Some(b) => b,
            None => continue,
        };

        let pos: Chess = match entry.fen.parse::<Fen>().ok().and_then(|f| f.into_position(CastlingMode::Standard).ok()) {
            Some(p) => p,
            None => continue,
        };

        let zhash: u64 = pos.zobrist_hash::<Zobrist64>(EnPassantMode::Legal).0;
        if all_eval_map.contains_key(&zhash) {
            continue;
        }

        let side = pos.turn();
        let (eval_cp, is_mate, packed_white) = match eval_to_cp_and_mate(&block.pvs[0], side) {
            Some(v) => v,
            None => continue,
        };

        let (pv0_valid, ended_in_term) = validate_uci_line(&pos, &block.pvs[0].line, MAX_PV_LEN);
        if pv0_valid.is_empty() {
            continue;
        }
        // Keep full 6-ply PVs AND short Mate-in-1..5 / forced terminal sequences!
        if pv0_valid.len() < MAX_PV_LEN && !ended_in_term {
            continue;
        }
        if pv0_valid.len() < MAX_PV_LEN {
            short_mates_kept += 1;
        }

        // Always index in all_eval_map for Pass 2 neighbor blunder mining
        all_eval_map.insert(zhash, packed_white);

        let stage = classify_stage(&pos);
        let is_val = (zhash % 200 == 0) && (val_buf.len() < MAX_VAL_ROWS);
        if !is_val && stage_counts[stage] >= stage_caps[stage] {
            continue;
        }

        let p0 = cp_to_win_prob(eval_cp, is_mate);

        // Build Multi-PV Soft-Q candidate vectors (up to 5 Stockfish PVs; slot 6 reserved for Pass 2 blunder)
        let mut sq_moves: Vec<String> = vec![pv0_valid[0].clone()];
        let mut sq_winps: Vec<String> = vec![format!("{:.4}", p0)];

        let mut best_off_moves: Vec<String> = Vec::new();
        let mut best_off_cp: i32 = 0;
        let mut best_off_mate: bool = false;
        let mut has_off_eval: bool = false;
        let mut cliff_dv: f32 = 0.0;
        let mut best_score: f32 = -1.0;

        if block.pvs.len() >= 2 {
            if let Some((cp2, m2, _)) = eval_to_cp_and_mate(&block.pvs[1], side) {
                cliff_dv = (p0 - cp_to_win_prob(cp2, m2)).abs();
            }
            for alt in &block.pvs[1..] {
                let (alt_cp, alt_mate, _) = match eval_to_cp_and_mate(alt, side) {
                    Some(v) => v,
                    None => continue,
                };
                let (alt_valid, _) = validate_uci_line(&pos, &alt.line, MAX_OFFPV_LEN);
                if alt_valid.is_empty() || alt_valid[0] == pv0_valid[0] {
                    continue;
                }
                let p_alt = cp_to_win_prob(alt_cp, alt_mate);
                if sq_moves.len() < 5 && !sq_moves.iter().any(|m| m == &alt_valid[0]) {
                    sq_moves.push(alt_valid[0].clone());
                    sq_winps.push(format!("{:.4}", p_alt));
                }
                let delta_v = (p0 - p_alt).max(0.0);
                let trap_bonus = if delta_v >= 0.15 { 1.0 } else { 0.0 };
                let score = trap_bonus + 2.0 * delta_v + 0.08 * (alt_valid.len() as f32);
                if score > best_score {
                    best_score = score;
                    best_off_moves = alt_valid;
                    best_off_cp = alt_cp;
                    best_off_mate = alt_mate;
                    has_off_eval = true;
                }
            }
        }

        if !has_off_eval {
            let legals = pos.legal_moves();
            let pv0_first = &pv0_valid[0];
            let others: Vec<String> = legals
                .iter()
                .map(|m| m.to_uci(CastlingMode::Standard).to_string())
                .filter(|u| u != pv0_first)
                .collect();
            if let Some(chosen) = others.choose(&mut rng) {
                best_off_moves.push(chosen.clone());
            } else {
                best_off_moves.push(pv0_first.clone());
            }
        }

        let pv_len_i8 = pv0_valid.len() as i8;
        let off_len_i8 = best_off_moves.len() as i8;

        if is_val {
            val_zobrist.insert(zhash);
            val_buf.push(
                entry.fen,
                eval_cp,
                is_mate,
                pv0_valid.join(" "),
                pv_len_i8,
                best_off_moves.join(" "),
                off_len_i8,
                best_off_cp,
                best_off_mate,
                has_off_eval,
                cliff_dv,
                sq_moves.join(" "),
                sq_winps.join(" "),
            );
        } else {
            stage_counts[stage] += 1;
            total_staged += 1;
            stage_buf.push(
                entry.fen,
                eval_cp,
                is_mate,
                pv0_valid.join(" "),
                pv_len_i8,
                best_off_moves.join(" "),
                off_len_i8,
                best_off_cp,
                best_off_mate,
                has_off_eval,
                cliff_dv,
                sq_moves.join(" "),
                sq_winps.join(" "),
            );

            if stage_buf.len() >= ROWS_PER_SHARD {
                let sp = staging_dir.join(format!("stage_{:03}.parquet", staging_paths.len()));
                stage_buf.write_parquet(&sp)?;
                eprintln!(
                    "[Pass 1] Staged {:?} | total={} | stages={:?} | short_mates={} | val={}",
                    sp, total_staged, stage_counts, short_mates_kept, val_buf.len()
                );
                staging_paths.push(sp);
                stage_buf.clear();
            }

            if total_staged >= staging_target && val_buf.len() >= MAX_VAL_ROWS / 2 {
                break;
            }
        }
    }

    if stage_buf.len() > 0 {
        let sp = staging_dir.join(format!("stage_{:03}.parquet", staging_paths.len()));
        stage_buf.write_parquet(&sp)?;
        staging_paths.push(sp);
        stage_buf.clear();
    }

    let val_path = out_dir.join("val_wm.parquet");
    if val_buf.len() > 0 {
        val_buf.write_parquet(&val_path)?;
        eprintln!("[Pass 1] Wrote leakage-free validation set {:?} ({} rows)", val_path, val_buf.len());
    }

    eprintln!(
        "[Pass 2] Starting 1-Ply Human Blunder Mining & Zero-Leakage Filter over {} indexed positions...",
        all_eval_map.len()
    );
    run_pass2_enrich(&staging_paths, &train_dir, &all_eval_map, &val_zobrist, max_shards)?;

    let _ = fs::remove_dir_all(&staging_dir);
    eprintln!("[DONE] Chess World Model v4.1 Final dataset ready at {:?}", out_dir);
    Ok(())
}
