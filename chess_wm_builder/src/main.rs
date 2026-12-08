use std::env;
use std::fs::File;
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
use shakmaty::{CastlingMode, Chess, EnPassantMode, Move, Position};

// === CẤU HÌNH CHẤT LƯỢNG (CHỐNG GIGO) ===
const TARGET_SAMPLES: usize = 10_000_000;
const K_STEPS: usize = 6;            // 6 nửa nước (3 nước trọn vẹn)
const MIN_DEPTH: u32 = 22;           // Loại bỏ eval nông từ trình duyệt
const MIN_KNODES: u64 = 1_000;       // Tối thiểu 1M nodes
const MIN_PIECES: u8 = 6;            // Bỏ tàn cuộc < 6 quân (quá đơn giản / tablebase)
const MAX_ABS_CP: i32 = 900;         // Bỏ thế cờ thắng áp đảo > 9.0 điểm (trừ chiếu hết)
const MATE_CP: i16 = 10_000;         // Quy ước điểm chiếu hết

// Lấy mẫu rải đều ~15% trên 418M dòng để quét rộng toàn file, tránh gom cụm
const DEFAULT_SAMPLE_PERCENT: u64 = 50;
const CHUNK_LINES: usize = 32_768;   // Xử lý song song mỗi 32k dòng bằng rayon
const BATCH_SIZE: usize = 250_000;   // Ghi mỗi 250k mẫu để tiết kiệm RAM
const SHARD_SIZE: usize = 500_000;   // Đóng file Parquet hoàn chỉnh mỗi 500k mẫu

// Hạn mức phân phối (Tổng mỗi mảng = TARGET_SAMPLES)
// Phase: [Opening 25..=32, Middlegame 15..=24, Endgame 6..=14]
const PHASE_QUOTAS: [usize; 3] = [3_000_000, 4_500_000, 2_500_000];
// Eval: [Balanced <=100, Advantage 101..=350, Decisive 351..=900, Forced Mate]
const EVAL_QUOTAS: [usize; 4] = [3_500_000, 3_500_000, 2_000_000, 1_000_000];

// === JSON SCHEMA LICHESS EVAL ===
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

// === BẢN GHI SẠCH SAU KHI LỌC ===
struct CleanSample {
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
}

struct SampleBuffer {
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

    fn clear(&mut self) {
        self.fens.clear();
        self.moves.clear();
        self.eval_cps.clear();
        self.is_mates.clear();
        self.depths.clear();
        self.piece_counts.clear();
        self.alt_moves.clear();
        self.alt_cps.clear();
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

    fn to_record_batch(&self, schema: &Arc<Schema>) -> RecordBatch {
        let cols: Vec<Arc<dyn arrow::array::Array>> = vec![
            Arc::new(StringArray::from(self.fens.clone())),
            Arc::new(StringArray::from(self.moves.clone())),
            Arc::new(Int16Array::from(self.eval_cps.clone())),
            Arc::new(BooleanArray::from(self.is_mates.clone())),
            Arc::new(UInt8Array::from(self.depths.clone())),
            Arc::new(UInt8Array::from(self.piece_counts.clone())),
            Arc::new(StringArray::from(self.alt_moves.clone())),
            Arc::new(Int16Array::from(self.alt_cps.clone())),
        ];
        RecordBatch::try_new(schema.clone(), cols).expect("Tạo RecordBatch thất bại")
    }
}

/// Hash nhanh (SplitMix64) để chọn mẫu ngẫu nhiên nhưng tái lập được (deterministic)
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

/// Parse nước đi UCI (hỗ trợ cả UCI_Chess960 của Lichess như e1h1 -> nhập thành)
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

/// Quy đổi cp/mate -> (eval_cp, is_mate, eval_bucket_idx)
#[inline]
fn classify_eval(pv: &PvEntry) -> Option<(i16, bool, usize)> {
    if let Some(m) = pv.mate {
        if m == 0 {
            return None;
        }
        let cp = if m > 0 { MATE_CP } else { -MATE_CP };
        return Some((cp, true, 3));
    }
    let cp = pv.cp?;
    let abs_cp = cp.abs();
    if abs_cp > MAX_ABS_CP {
        return None;
    }
    let bucket = if abs_cp <= 100 {
        0
    } else if abs_cp <= 350 {
        1
    } else {
        2
    };
    Some((cp as i16, false, bucket))
}

fn process_line(line: &str) -> Option<CleanSample> {
    let parsed: LichessEvalLine = serde_json::from_str(line).ok()?;
    if parsed.evals.is_empty() {
        return None;
    }

    let best_eval = parsed
        .evals
        .iter()
        .filter(|e| e.depth >= MIN_DEPTH && e.knodes >= MIN_KNODES && !e.pvs.is_empty())
        .max_by_key(|e| (e.depth, e.knodes))?;

    let pv0 = &best_eval.pvs[0];
    let (eval_cp, is_mate, eval_idx) = classify_eval(pv0)?;

    let raw_moves: Vec<&str> = pv0.line.split_whitespace().take(K_STEPS).collect();
    if raw_moves.len() < K_STEPS {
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
    let phase_idx = if piece_count >= 25 {
        0
    } else if piece_count >= 15 {
        1
    } else {
        2
    };

    let mut sim_pos = root_pos.clone();
    let mut std_moves = Vec::with_capacity(K_STEPS);
    for mv_str in raw_moves {
        let m = parse_lichess_uci(mv_str, &sim_pos)?;
        std_moves.push(UciMove::from_standard(m).to_string());
        sim_pos.play_unchecked(m);
    }

    let mut alt_move = None;
    let mut alt_cp = None;
    if let Some(multi_eval) = parsed
        .evals
        .iter()
        .filter(|e| e.depth >= MIN_DEPTH - 2 && e.pvs.len() >= 2)
        .max_by_key(|e| (e.depth, e.knodes))
    {
        let pv1 = &multi_eval.pvs[1];
        if let Some(first_alt) = pv1.line.split_whitespace().next() {
            if let Some(m_alt) = parse_lichess_uci(first_alt, &root_pos) {
                let alt_uci = UciMove::from_standard(m_alt).to_string();
                if alt_uci != std_moves[0] {
                    if let Some(m) = pv1.mate {
                        if m != 0 {
                            alt_move = Some(alt_uci);
                            alt_cp = Some(if m > 0 { MATE_CP } else { -MATE_CP });
                        }
                    } else if let Some(c) = pv1.cp {
                        alt_move = Some(alt_uci);
                        alt_cp = Some(c.clamp(-9999, 9999) as i16);
                    }
                }
            }
        }
    }

    let canonical_fen = Fen::from_position(&root_pos, EnPassantMode::Legal).to_string();

    Some(CleanSample {
        fen: canonical_fen,
        moves_uci: std_moves.join(" "),
        eval_cp,
        is_mate,
        depth: best_eval.depth.min(255) as u8,
        piece_count,
        alt_move,
        alt_cp,
        phase_idx,
        eval_idx,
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
            "Cách dùng: {} <input.jsonl.zst | -> <output.parquet> [sample_percent=15]",
            args[0]
        );
        std::process::exit(1);
    }

    let input_arg = &args[1];
    let output_path = &args[2];
    let sample_percent: u64 = args
        .get(3)
        .and_then(|s| s.parse().ok())
        .unwrap_or(DEFAULT_SAMPLE_PERCENT);

    let raw_reader: Box<dyn Read> = if input_arg == "-" {
        println!(">> Đang đọc stream trực tiếp từ STDIN (zstd)...");
        Box::new(BufReader::with_capacity(1 << 20, io::stdin()))
    } else {
        println!(">> Đang đọc stream từ file cục bộ: {}", input_arg);
        Box::new(BufReader::with_capacity(1 << 20, File::open(input_arg)?))
    };

    let decoder = zstd::stream::read::Decoder::new(raw_reader)?;
    let mut reader = BufReader::with_capacity(1 << 20, decoder);

    let schema = build_schema();
    let props = WriterProperties::builder()
        .set_compression(Compression::ZSTD(ZstdLevel::try_new(3)?))
        .build();

    let out_dir = output_path.trim_end_matches('/');
    std::fs::create_dir_all(out_dir)?;
    let mut shard_idx: usize = 0;
    let mut shard_rows: usize = 0;
    let make_shard_path = |idx: usize| format!("{}/shard_{:03}.parquet", out_dir, idx);
    let mut current_shard_path = make_shard_path(shard_idx);
    let mut writer = ArrowWriter::try_new(File::create(&current_shard_path)?, schema.clone(), Some(props.clone()))?;

    let mut buffer = SampleBuffer::new(BATCH_SIZE);
    let mut phase_counts = [0usize; 3];
    let mut eval_counts = [0usize; 4];
    let mut total_kept: usize = 0;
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
            if phase_counts[s.phase_idx] >= PHASE_QUOTAS[s.phase_idx]
                || eval_counts[s.eval_idx] >= EVAL_QUOTAS[s.eval_idx]
            {
                continue;
            }
            phase_counts[s.phase_idx] += 1;
            eval_counts[s.eval_idx] += 1;
            buffer.push(s);
            total_kept += 1;

            if buffer.len() >= BATCH_SIZE {
                let n_batch = buffer.len();
                let batch = buffer.to_record_batch(&schema);
                writer.write(&batch)?;
                buffer.clear();
                shard_rows += n_batch;

                let secs = start.elapsed().as_secs_f64().max(0.1);
                println!(
                    "Đã thu: {:>9}/{} | Quét: {:>10} dòng | {:.0} mẫu/s | Phase [O:{} M:{} E:{}] | Eval [Eq:{} Adv:{} Dec:{} Mate:{}]",
                    total_kept,
                    TARGET_SAMPLES,
                    lines_scanned,
                    total_kept as f64 / secs,
                    phase_counts[0], phase_counts[1], phase_counts[2],
                    eval_counts[0], eval_counts[1], eval_counts[2], eval_counts[3]
                );

                if shard_rows >= SHARD_SIZE && total_kept < TARGET_SAMPLES {
                    writer.close()?;
                    println!(">> Đã đóng shard hoàn chỉnh: {} ({} mẫu)", current_shard_path, shard_rows);
                    shard_idx += 1;
                    shard_rows = 0;
                    current_shard_path = make_shard_path(shard_idx);
                    writer = ArrowWriter::try_new(File::create(&current_shard_path)?, schema.clone(), Some(props.clone()))?;
                }
            }
        }

        if total_kept >= TARGET_SAMPLES {
            break;
        }
    }

    if buffer.len() > 0 {
        let batch = buffer.to_record_batch(&schema);
        writer.write(&batch)?;
        buffer.clear();
    }

    writer.close()?;
    println!(
        "\nHOÀN TẤT! Xuất {} mẫu sạch vào '{}' trong {:.1} giây (từ {} dòng quét).",
        total_kept,
        output_path,
        start.elapsed().as_secs_f64(),
        lines_scanned
    );
    Ok(())
}
