use std::collections::HashSet;
use std::env;
use std::fs::{self, File};
use std::io::{self, BufRead, BufReader, Read};
use std::sync::Arc;
use std::time::Instant;

use arrow::array::{BooleanArray, Int16Array, StringArray, UInt8Array};
use arrow::datatypes::{DataType, Field, Schema};
use arrow::record_batch::RecordBatch;
use parquet::arrow::ArrowWriter;
use parquet::basic::{Compression, ZstdLevel};
use parquet::file::properties::WriterProperties;
use rayon::prelude::*;
use serde::Deserialize;
use shakmaty::fen::Fen;
use shakmaty::uci::UciMove;
use shakmaty::zobrist::Zobrist64;
use shakmaty::{CastlingMode, Chess, Color, EnPassantMode, Move, Position};

// ================= CẤU HÌNH VÀNG RÒNG =================
const TARGET_SAMPLES: usize = 10_000_000;
const K_STEPS: usize = 6;              // Chuỗi chuẩn 6 nửa nước
const MIN_DEPTH: u32 = 20;             // Depth >= 20 với Multi-PV = 2 (nhanh & rất nhiều mẫu)
const MIN_KNODES: u64 = 500;           // Tối thiểu 500k nodes
const MIN_PIECES: u8 = 4;              // Mở xuống 4 quân để hứng trọn tàn cuộc & phong cấp
const MAX_ABS_CP: i32 = 900;           // Thế cờ thường: |cp| <= 900
const MAX_PROMO_CP: i32 = 1500;        // Thế cờ có phong cấp: nới lên 1500 để không bị lọc mất
const MATE_CP: i16 = 10_000;

// QUAN TRỌNG: Lichess JSONL lưu cp/mate theo góc nhìn TRẮNG (White-centric).
// - true  : Đổi sang Side-to-Move (+ = người tới lượt ưu thế) ngay khi tạo Parquet.
// - false : Giữ nguyên White-centric (chỉ chọn false nếu chess_wm_loader tự đảo dấu).
const CONVERT_TO_STM: bool = true;

const DEFAULT_SAMPLE_PERCENT: u64 = 20; // Quét 20% để nhanh đủ 10M Multi-PV sạch
const CHUNK_LINES: usize = 65_536;       // Tăng chunk để tối ưu Rayon
const BATCH_SIZE: usize = 250_000;
const SHARD_SIZE: usize = 1_000_000;

// Hạn mức phân phối (Tổng = TARGET_SAMPLES)
// Phase: [Opening 25..=32, Middlegame 15..=24, Endgame 4..=14]
const PHASE_QUOTAS: [usize; 3] = [2_800_000, 4_500_000, 2_700_000];
// Eval: [Balanced <=100, Advantage 101..=350, Decisive 351..=1500, Forced Mate]
const EVAL_QUOTAS: [usize; 4] = [3_500_000, 3_500_000, 2_000_000, 1_000_000];
// ======================================================

#[derive(Deserialize)]
struct LichessEvalLine {
    fen: String,
    evals: Vec<EvalBlock>,
}

#[derive(Deserialize)]
struct EvalBlock {
    depth: u32,
    knodes: u64,
    pvs: Vec<PvEntry>,
}

#[derive(Deserialize)]
struct PvEntry {
    cp: Option<i32>,
    mate: Option<i32>,
    line: String,
}

struct CleanSample {
    zobrist: u64,
    fen: String,
    moves_uci: String,
    eval_cp: i16,
    is_mate: bool,
    depth: u8,
    piece_count: u8,
    alt_move: Option<String>,
    alt_cp: Option<i16>,
    phase_idx: usize,
    eval_idx: usize,
    has_promo: bool,
    has_ep: bool,
}

struct SampleBuffer {
    cap: usize,
    fens: Vec<String>,
    moves: Vec<String>,
    eval_cps: Vec<i16>,
    is_mates: Vec<bool>,
    depths: Vec<u8>,
    piece_counts: Vec<u8>,
    alt_moves: Vec<Option<String>>,
    alt_cps: Vec<Option<i16>>,
}

impl SampleBuffer {
    fn new(cap: usize) -> Self {
        Self {
            cap,
            fens: Vec::with_capacity(cap),
            moves: Vec::with_capacity(cap),
            eval_cps: Vec::with_capacity(cap),
            is_mates: Vec::with_capacity(cap),
            depths: Vec::with_capacity(cap),
            piece_counts: Vec::with_capacity(cap),
            alt_moves: Vec::with_capacity(cap),
            alt_cps: Vec::with_capacity(cap),
        }
    }

    fn len(&self) -> usize {
        self.fens.len()
    }

    fn push(&mut self, s: CleanSample) {
        self.fens.push(s.fen);
        self.moves.push(s.moves_uci);
        self.eval_cps.push(s.eval_cp);
        self.is_mates.push(s.is_mate);
        self.depths.push(s.depth);
        self.piece_counts.push(s.piece_count);
        self.alt_moves.push(s.alt_move);
        self.alt_cps.push(s.alt_cp);
    }

    /// Zero-copy: dùng std::mem::take thay cho .clone()
    fn take_record_batch(&mut self, schema: &Arc<Schema>) -> RecordBatch {
        let cap = self.cap;
        let cols: Vec<Arc<dyn arrow::array::Array>> = vec![
            Arc::new(StringArray::from(std::mem::replace(&mut self.fens, Vec::with_capacity(cap)))),
            Arc::new(StringArray::from(std::mem::replace(&mut self.moves, Vec::with_capacity(cap)))),
            Arc::new(Int16Array::from(std::mem::replace(&mut self.eval_cps, Vec::with_capacity(cap)))),
            Arc::new(BooleanArray::from(std::mem::replace(&mut self.is_mates, Vec::with_capacity(cap)))),
            Arc::new(UInt8Array::from(std::mem::replace(&mut self.depths, Vec::with_capacity(cap)))),
            Arc::new(UInt8Array::from(std::mem::replace(&mut self.piece_counts, Vec::with_capacity(cap)))),
            Arc::new(StringArray::from(std::mem::replace(&mut self.alt_moves, Vec::with_capacity(cap)))),
            Arc::new(Int16Array::from(std::mem::replace(&mut self.alt_cps, Vec::with_capacity(cap)))),
        ];
        RecordBatch::try_new(schema.clone(), cols).expect("Tạo RecordBatch thất bại")
    }
}

#[inline]
fn should_sample(line_idx: u64, sample_percent: u64) -> bool {
    if sample_percent >= 100 {
        return true;
    }
    let mut z = line_idx.wrapping_add(0x9e3779b97f4a7c15);
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
    z = z ^ (z >> 31);
    (z % 100) < sample_percent
}

#[inline]
fn parse_lichess_uci(mv_str: &str, pos: &Chess) -> Option<Move> {
    if let Ok(uci) = mv_str.parse::<UciMove>() {
        if let Ok(m) = uci.to_move(pos) {
            return Some(m);
        }
    }
    let std_castle = match mv_str {
        "e1h1" => Some("e1g1"),
        "e1a1" => Some("e1c1"),
        "e8h8" => Some("e8g8"),
        "e8a8" => Some("e8c8"),
        _ => None,
    }?;
    std_castle.parse::<UciMove>().ok()?.to_move(pos).ok()
}

#[inline]
fn to_perspective(val: i16, turn: Color) -> i16 {
    if CONVERT_TO_STM && turn == Color::Black {
        val.saturating_neg()
    } else {
        val
    }
}

#[inline]
fn classify_eval(pv: &PvEntry, max_cp: i32, turn: Color) -> Option<(i16, bool, usize)> {
    if let Some(m) = pv.mate {
        if m == 0 {
            return None;
        }
        let raw = if m > 0 { MATE_CP } else { -MATE_CP };
        return Some((to_perspective(raw, turn), true, 3));
    }
    let cp = pv.cp?;
    let abs_cp = cp.abs();
    if abs_cp > max_cp {
        return None;
    }
    let bucket = if abs_cp <= 100 {
        0
    } else if abs_cp <= 350 {
        1
    } else {
        2
    };
    Some((to_perspective(cp as i16, turn), false, bucket))
}

fn process_line(line: &str) -> Option<CleanSample> {
    // Lọc thô siêu tốc trước khi gọi serde_json
    if !line.contains("\"pvs\"") {
        return None;
    }
    let parsed: LichessEvalLine = serde_json::from_str(line).ok()?;
    if parsed.evals.is_empty() {
        return None;
    }

    let fen_obj: Fen = parsed.fen.parse().ok()?;
    let root_pos: Chess = fen_obj.into_position(CastlingMode::Standard).ok()?;
    if root_pos.is_game_over() {
        return None;
    }

    let piece_count = root_pos.board().occupied().count() as u8;
    if piece_count < MIN_PIECES {
        return None;
    }

    let legal_count = root_pos.legal_moves().len();
    if legal_count == 0 {
        return None;
    }

    // CHỐT CHẤT LƯỢNG: Bắt buộc chọn EvalBlock có >= 2 PVs (trừ khi chỉ có 1 nước hợp lệ duy nhất)
    let chosen_eval = if legal_count >= 2 {
        parsed
            .evals
            .iter()
            .filter(|e| e.depth >= MIN_DEPTH && e.knodes >= MIN_KNODES && e.pvs.len() >= 2)
            .max_by_key(|e| (e.depth, e.knodes))?
    } else {
        parsed
            .evals
            .iter()
            .filter(|e| e.depth >= MIN_DEPTH && e.knodes >= MIN_KNODES && !e.pvs.is_empty())
            .max_by_key(|e| (e.depth, e.knodes))?
    };

    let pv0 = &chosen_eval.pvs[0];
    let raw_moves: Vec<&str> = pv0.line.split_whitespace().take(K_STEPS).collect();
    if raw_moves.len() < K_STEPS {
        return None;
    }

    let mut sim_pos = root_pos.clone();
    let mut std_moves = Vec::with_capacity(K_STEPS);
    let mut has_promo = false;
    for mv_str in raw_moves {
        let m = parse_lichess_uci(mv_str, &sim_pos)?;
        if m.promotion().is_some() {
            has_promo = true;
        }
        std_moves.push(UciMove::from_standard(m).to_string());
        sim_pos.play_unchecked(m);
    }

    let turn = root_pos.turn();
    let max_cp = if has_promo { MAX_PROMO_CP } else { MAX_ABS_CP };
    let (eval_cp, is_mate, eval_idx) = classify_eval(pv0, max_cp, turn)?;

    // Lấy alt_move & alt_cp từ CHÍNH chosen_eval để đảm bảo 100% cùng depth và cùng search tree
    let mut alt_move = None;
    let mut alt_cp = None;
    if chosen_eval.pvs.len() >= 2 {
        let pv1 = &chosen_eval.pvs[1];
        if let Some(first_alt) = pv1.line.split_whitespace().next() {
            if let Some(m_alt) = parse_lichess_uci(first_alt, &root_pos) {
                let alt_uci = UciMove::from_standard(m_alt).to_string();
                if alt_uci != std_moves[0] {
                    if let Some(m) = pv1.mate {
                        if m != 0 {
                            let raw = if m > 0 { MATE_CP } else { -MATE_CP };
                            alt_move = Some(alt_uci);
                            alt_cp = Some(to_perspective(raw, turn));
                        }
                    } else if let Some(c) = pv1.cp {
                        alt_move = Some(alt_uci);
                        alt_cp = Some(to_perspective(c.clamp(-9999, 9999) as i16, turn));
                    }
                }
            }
        }
        // Nếu thế cờ có >= 2 nước hợp lệ mà không lấy được alt_move hợp lệ -> loại bỏ
        if alt_move.is_none() {
            return None;
        }
    }

    let phase_idx = if piece_count >= 25 {
        0
    } else if piece_count >= 15 {
        1
    } else {
        2
    };

    let has_ep = root_pos.ep_square(EnPassantMode::Legal).is_some();
    let zobrist = root_pos.zobrist_hash::<Zobrist64>(EnPassantMode::Legal).0;
    let canonical_fen = Fen::from_position(&root_pos, EnPassantMode::Legal).to_string();

    Some(CleanSample {
        zobrist,
        fen: canonical_fen,
        moves_uci: std_moves.join(" "),
        eval_cp,
        is_mate,
        depth: chosen_eval.depth.min(255) as u8,
        piece_count,
        alt_move,
        alt_cp,
        phase_idx,
        eval_idx,
        has_promo,
        has_ep,
    })
}

fn build_schema() -> Arc<Schema> {
    Arc::new(Schema::new(vec![
        Field::new("fen", DataType::Utf8, false),
        Field::new("moves_uci", DataType::Utf8, false),
        Field::new("eval_cp", DataType::Int16, false),
        Field::new("is_mate", DataType::Boolean, false),
        Field::new("depth", DataType::UInt8, false),
        Field::new("piece_count", DataType::UInt8, false),
        Field::new("alt_move", DataType::Utf8, true),
        Field::new("alt_cp", DataType::Int16, true),
    ]))
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = env::args().collect();
    if args.len() < 3 {
        eprintln!(
            "Cách dùng:\n  {} <input.jsonl.zst | - | -raw> <out_dir> [sample_percent=100]\n  (-    = đọc zstd từ STDIN)\n  (-raw = đọc JSONL đã giải nén từ STDIN, dùng với pzstd -dc để max tốc độ)",
            args[0]
        );
        std::process::exit(1);
    }

    let input_arg = &args[1];
    let out_dir = args[2].trim_end_matches('/');
    let sample_percent: u64 = args
        .get(3)
        .and_then(|s| s.parse().ok())
        .unwrap_or(DEFAULT_SAMPLE_PERCENT);

    let mut reader: BufReader<Box<dyn Read>> = if input_arg == "-raw" {
        println!(">> Đọc JSONL thô từ STDIN (chế độ Max Speed với pzstd -dc)...");
        BufReader::with_capacity(8 << 20, Box::new(io::stdin()))
    } else if input_arg == "-" {
        println!(">> Đọc zstd từ STDIN...");
        let dec = zstd::stream::read::Decoder::new(BufReader::with_capacity(4 << 20, io::stdin()))?;
        BufReader::with_capacity(8 << 20, Box::new(dec))
    } else {
        println!(">> Đọc zstd từ file cục bộ: {}", input_arg);
        let dec = zstd::stream::read::Decoder::new(BufReader::with_capacity(4 << 20, File::open(input_arg)?))?;
        BufReader::with_capacity(8 << 20, Box::new(dec))
    };

    fs::create_dir_all(out_dir)?;
    let schema = build_schema();
    let props = WriterProperties::builder()
        .set_compression(Compression::ZSTD(ZstdLevel::try_new(3)?))
        .build();

    let mut shard_idx: usize = 0;
    let mut shard_rows: usize = 0;
    let make_paths = |idx: usize| {
        (
            format!("{}/shard_{:03}.parquet.tmp", out_dir, idx),
            format!("{}/shard_{:03}.parquet", out_dir, idx),
        )
    };
    let (mut tmp_path, mut final_path) = make_paths(shard_idx);
    let mut writer = ArrowWriter::try_new(File::create(&tmp_path)?, schema.clone(), Some(props.clone()))?;

    let mut buffer = SampleBuffer::new(BATCH_SIZE);
    let mut seen_zobrist: HashSet<u64> = HashSet::with_capacity(TARGET_SAMPLES);
    let mut phase_counts = [0usize; 3];
    let mut eval_counts = [0usize; 4];
    let mut total_kept: usize = 0;
    let mut alt_kept: usize = 0;
    let mut promo_kept: usize = 0;
    let mut ep_kept: usize = 0;
    let mut lines_scanned: u64 = 0;

    let mut chunk: Vec<String> = Vec::with_capacity(CHUNK_LINES);
    let mut line_buf = String::with_capacity(2048);
    let start = Instant::now();

    loop {
        chunk.clear();
        while chunk.len() < CHUNK_LINES {
            line_buf.clear();
            let n = reader.read_line(&mut line_buf)?;
            if n == 0 {
                break;
            }
            lines_scanned += 1;
            if should_sample(lines_scanned, sample_percent) {
                chunk.push(line_buf.clone());
            }
        }
        if chunk.is_empty() {
            break;
        }

        let valid_samples: Vec<CleanSample> = chunk
            .par_iter()
            .filter_map(|line| process_line(line))
            .collect();

        for s in valid_samples {
            if total_kept >= TARGET_SAMPLES {
                break;
            }
            // Khử trùng 100% bằng Zobrist64
            if !seen_zobrist.insert(s.zobrist) {
                continue;
            }
            // Ưu tiên giữ thế cờ phong cấp/EP ngay cả khi phase/eval gần đầy (chỉ chặn khi full tổng)
            if !s.has_promo && !s.has_ep {
                if phase_counts[s.phase_idx] >= PHASE_QUOTAS[s.phase_idx]
                    || eval_counts[s.eval_idx] >= EVAL_QUOTAS[s.eval_idx]
                {
                    continue;
                }
            }

            phase_counts[s.phase_idx] += 1;
            eval_counts[s.eval_idx] += 1;
            if s.alt_move.is_some() { alt_kept += 1; }
            if s.has_promo { promo_kept += 1; }
            if s.has_ep { ep_kept += 1; }

            buffer.push(s);
            total_kept += 1;

            if buffer.len() >= BATCH_SIZE {
                let n_batch = buffer.len();
                let batch = buffer.take_record_batch(&schema);
                writer.write(&batch)?;
                shard_rows += n_batch;

                let secs = start.elapsed().as_secs_f64().max(0.1);
                let tk = total_kept as f64;
                println!(
                    "Thu: {:>9}/{} | Quét: {:>10} | {:.0} pos/s | alt={:.1}% promo={:.2}% ep={:.2}% | Ph[O:{} M:{} E:{}]",
                    total_kept,
                    TARGET_SAMPLES,
                    lines_scanned,
                    tk / secs,
                    alt_kept as f64 * 100.0 / tk,
                    promo_kept as f64 * 100.0 / tk,
                    ep_kept as f64 * 100.0 / tk,
                    phase_counts[0], phase_counts[1], phase_counts[2],
                );

                if shard_rows >= SHARD_SIZE && total_kept < TARGET_SAMPLES {
                    writer.close()?;
                    fs::rename(&tmp_path, &final_path)?;
                    println!(">> [OK] Đóng shard nguyên tử: {} ({} mẫu)", final_path, shard_rows);
                    shard_idx += 1;
                    shard_rows = 0;
                    let paths = make_paths(shard_idx);
                    tmp_path = paths.0;
                    final_path = paths.1;
                    writer = ArrowWriter::try_new(File::create(&tmp_path)?, schema.clone(), Some(props.clone()))?;
                }
            }
        }

        if total_kept >= TARGET_SAMPLES {
            break;
        }
    }

    if buffer.len() > 0 {
        let batch = buffer.take_record_batch(&schema);
        writer.write(&batch)?;
    }

    writer.close()?;
    fs::rename(&tmp_path, &final_path)?;
    println!(
        "\nHOÀN TẤT! {} mẫu vàng ròng vào '{}' trong {:.1}s | Unique=100% | alt={:.2}% | promo={:.2}% | ep={:.2}%",
        total_kept,
        out_dir,
        start.elapsed().as_secs_f64(),
        alt_kept as f64 * 100.0 / total_kept.max(1) as f64,
        promo_kept as f64 * 100.0 / total_kept.max(1) as f64,
        ep_kept as f64 * 100.0 / total_kept.max(1) as f64,
    );
    Ok(())
}
