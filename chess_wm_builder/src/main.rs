//! chess_wm_builder v4 — Golden Dataset builder cho Chess World Model v4.
//!
//! Đọc `lichess_db_eval.jsonl(.zst)` và ghi các shard Parquet theo đặc tả
//! `dataset_master_v4_20m_m_u.md` (schema v4):
//!   * PV1 lấy từ bản eval SÂU NHẤT (depth >= min_depth).
//!   * Off-PV lấy từ bản eval Multi-PV sâu nhất, chọn biến phụ có ΔV lớn nhất.
//!   * 100% mẫu có Multi-PV thật (golden: không có mẫu Single-PV).
//!   * Bộ lọc: đồng thuận nước đi giữa 2 bản eval, thứ tự Multi-PV nhất quán,
//!     xác thực luật bằng shakmaty, kiểm tra chiếu hết khớp số nước mate,
//!     chống khai cuộc thuộc lòng, khử trùng Zobrist64.
//!   * Hạn mức nhịp đều (lockstep pacing) trên 3 trục Phase × Eval × Regret:
//!     mọi nhóm đầy cùng nhịp nên phân phối dữ liệu không trôi theo thời gian
//!     (shard đầu và shard cuối giống nhau).
//!   * Tách Val theo băm Zobrist (5%), ghi manifest.json kèm số liệu QA.
//!
//! Cách dùng:
//!   chess_wm_builder <input.jsonl.zst | - | -raw> <out_dir> [key=value ...]
//!     -    : đọc zstd từ STDIN
//!     -raw : đọc JSONL đã giải nén từ STDIN (dùng với `zstd -dc -T0`)
//!   Tham số (mặc định):
//!     target=20000000 sample=100 min_depth=20 min_knodes=500 val_permille=50
//!     shard_size=1000000 row_group=50000 slack=20000 pacing=1 diversity=1
//!     (pacing=0: tắt hạn mức phân phối; diversity=0: tắt chống chuỗi ván + cap cấu trúc tốt/tàn cuộc)
//!   Mở rộng thêm dữ liệu (golden-4), mặc định tắt:
//!     exclude=DIR[,DIR2]  thư mục parquet đã dùng (golden cũ, dữ liệu nóng): bỏ thế trùng VÀ thế hàng xóm của chúng
//!     max_gap=50          bỏ thế mà điểm PV1 của bản sâu nhất và bản Multi-PV lệch > 50 phần nghìn xác suất thắng
//!     wide=1              hạn mức nới (trần mỗi nhóm, không ép đúng tỷ lệ) để lấy được nhiều mẫu hơn
//!   Tương thích ngược: tham số thứ 3 là số trơn => sample (phần trăm).

use std::collections::{HashMap, HashSet};
use std::env;
use std::fs::{self, File};
use std::io::{self, BufRead, BufReader, Read, Write};
use std::sync::Arc;
use std::time::Instant;

use arrow::array::{
    Array, ArrayRef, BooleanArray, Float32Array, Int32Array, StringArray, UInt32Array, UInt64Array,
    UInt8Array,
};
use arrow::datatypes::{DataType, Field, Schema};
use arrow::record_batch::RecordBatch;
use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;
use parquet::arrow::{ArrowWriter, ProjectionMask};
use parquet::basic::{Compression, ZstdLevel};
use parquet::file::properties::WriterProperties;
use rayon::prelude::*;
use serde::Deserialize;
use serde_json::json;
use shakmaty::fen::{Epd, Fen};
use shakmaty::uci::UciMove;
use shakmaty::zobrist::Zobrist64;
use shakmaty::{CastlingMode, Chess, Color, EnPassantMode, Move, Position, PositionError};

// ============================ HẰNG SỐ CỐ ĐỊNH ============================
const K_STEPS: usize = 6; // PV1 và Off-PV: tối đa 6 nửa nước
const MIN_PIECES: u32 = 4;
const MAX_ABS_CP: i32 = 900; // PV1 thường: |cp| <= 900
const MAX_PROMO_CP: i32 = 1500; // PV1 có phong cấp trong 6 nước: nới lên 1500
const WIN_PROB_K: f64 = 0.003_682_08; // p = sigmoid(K * cp), chuẩn Lichess
const ORDER_TOL: f64 = 0.02; // Multi-PV: pvs[i] không được tốt hơn pvs[0] quá 0.02
const OPENING_HOME_MATCH: u32 = 28; // 32 quân và >= 28 quân còn nguyên ô xuất phát => bỏ
const CHUNK_LINES: usize = 65_536;
// Đa dạng (đo trên dữ liệu thật: không có các luật này thì 23% mẫu là thế liền kề của mẫu khác cùng ván,
// và riêng nhóm "không còn tốt" chiếm 3.7%, KRP-KR 1.2%, KBN-K 0.9%)
const PAWN_KEY_CAP: f64 = 0.010; // mỗi cấu trúc tốt (vị trí tốt 2 bên) <= 1.0% tổng
const ENDGAME_MAT_CAP: f64 = 0.004; // mỗi tổ hợp quân tàn cuộc (<= 7 quân) <= 0.4% tổng
const ENDGAME_MAX_PIECES: u32 = 7;

// Hạn mức tỷ lệ (mỗi trục cộng = 1.0)
const PHASE_NAMES: [&str; 3] = ["opening_25_32", "middlegame_15_24", "endgame_4_14"];
const PHASE_QUOTA: [f64; 3] = [0.36, 0.37, 0.27];
const EVAL_NAMES: [&str; 4] = ["balanced_le100", "advantage_101_350", "decisive_351_plus", "forced_mate"];
const EVAL_QUOTA: [f64; 4] = [0.46, 0.25, 0.17, 0.12];
const REGRET_NAMES: [&str; 3] = ["flat_lt003", "subtle_003_010", "trap_ge010"];
const REGRET_QUOTA: [f64; 3] = [0.42, 0.26, 0.32];
// wide=1: chỉ là TRẦN (tổng mỗi trục > 1), chặn nhóm quá đông chứ không ép đủ nhóm hiếm
const PHASE_WIDE: [f64; 3] = [0.42, 0.44, 0.31];
const EVAL_WIDE: [f64; 4] = [0.54, 0.29, 0.22, 0.14];
const REGRET_WIDE: [f64; 3] = [0.46, 0.34, 0.36];
const REGRET_EDGES: [f64; 2] = [0.03, 0.10];

// ============================ CẤU HÌNH CLI ============================
#[derive(Clone)]
struct Cfg {
    target: usize,
    sample: u64,
    min_depth: u32,
    min_knodes: u64,
    val_permille: u64,
    shard_size: usize,
    row_group: usize,
    slack: usize,
    pacing: bool,
    diversity: bool,
    exclude: Vec<String>,
    max_gap: f64,
    wide: bool,
}

impl Default for Cfg {
    fn default() -> Self {
        Self {
            target: 20_000_000,
            sample: 100,
            min_depth: 20,
            min_knodes: 500,
            val_permille: 50,
            shard_size: 1_000_000,
            row_group: 50_000,
            slack: 20_000,
            pacing: true,
            diversity: true,
            exclude: Vec::new(),
            max_gap: 1.0,
            wide: false,
        }
    }
}

fn parse_cfg(extra: &[String]) -> Result<Cfg, String> {
    let mut c = Cfg::default();
    for (i, a) in extra.iter().enumerate() {
        let (k, v) = match a.split_once('=') {
            Some(kv) => kv,
            None if i == 0 => ("sample", a.as_str()),
            None => return Err(format!("Tham số không hợp lệ: {a}")),
        };
        if k == "exclude" {
            c.exclude = v.split(',').filter(|d| !d.is_empty()).map(|d| d.trim_end_matches('/').to_string()).collect();
            continue;
        }
        let n: u64 = v.parse().map_err(|_| format!("Giá trị không phải số: {a}"))?;
        match k {
            "target" => c.target = n as usize,
            "sample" => c.sample = n.min(100),
            "min_depth" => c.min_depth = n as u32,
            "min_knodes" => c.min_knodes = n,
            "val_permille" => c.val_permille = n.min(1000),
            "shard_size" => c.shard_size = (n as usize).max(1),
            "row_group" => c.row_group = (n as usize).max(1),
            "slack" => c.slack = n as usize,
            "pacing" => c.pacing = n != 0,
            "diversity" => c.diversity = n != 0,
            "max_gap" => c.max_gap = n.min(1000) as f64 / 1000.0,
            "wide" => c.wide = n != 0,
            _ => return Err(format!("Không biết tham số: {k}")),
        }
    }
    Ok(c)
}

// ============================ JSON LICHESS ============================
#[derive(Deserialize)]
struct LichessEvalLine {
    fen: String,
    evals: Vec<EvalBlock>,
}

#[derive(Deserialize)]
struct EvalBlock {
    depth: u32,
    #[serde(default)]
    knodes: u64,
    pvs: Vec<PvEntry>,
}

#[derive(Deserialize)]
struct PvEntry {
    cp: Option<i32>,
    mate: Option<i32>,
    #[serde(default)]
    line: String,
}

// ============================ LÝ DO LOẠI ============================
#[derive(Clone, Copy)]
#[repr(usize)]
enum Reject {
    Parse = 0,
    RootTerminal,
    FewPieces,
    OpeningBook,
    NoDeepEval,
    NoMultiPv,
    Disagree,
    OrderInconsistent,
    PvIllegal,
    PvShort,
    MateMismatch,
    EvalRange,
    OffPvIllegal,
    Duplicate,
    Quota,
    NeighborChain,
    PawnCap,
    EndgameCap,
    AlreadyUsed,
    EvalGap,
}
const N_REJECT: usize = 20;
const REJECT_NAMES: [&str; N_REJECT] = [
    "parse_or_invalid_position",
    "root_terminal",
    "few_pieces",
    "opening_book",
    "no_eval_depth_knodes",
    "no_multipv_eval",
    "deep_vs_multipv_disagree",
    "multipv_order_inconsistent",
    "pv_illegal",
    "pv_short_not_terminal",
    "mate_mismatch",
    "eval_out_of_range",
    "offpv_illegal",
    "duplicate_zobrist",
    "quota_pacing",
    "neighbor_chain",
    "pawn_structure_cap",
    "endgame_material_cap",
    "already_used",
    "deep_vs_multipv_score_gap",
];

// ============================ MẪU SẠCH ============================
struct Sample {
    zobrist: u64,
    fen: String,
    depth: u8,
    knodes: u32,
    multipv: u8,
    piece_count: u8,
    phase: u8,
    pv_eval_cp: i32,
    pv_is_mate: bool,
    pv_moves: String,
    pv_len: u8,
    pv_terminal: u8,
    offpv_rank: u8,
    offpv_depth: u8,
    offpv_eval_cp: i32,
    offpv_is_mate: bool,
    offpv_moves: String,
    offpv_len: u8,
    delta_v: f32,
    soft_q_moves: String,
    soft_q_winp: String,
    cliff_delta_v: f32,
    // phân loại (không ghi xuống đĩa)
    eval_idx: usize,
    regret_idx: usize,
    near: Vec<u64>,  // Zobrist các thế con 1 nửa nước (mọi nước đầu Multi-PV) + 2 nửa nước theo PV1
    pawn_key: u64,
    endgame_key: Option<u64>,
    rare: bool, // có phong cấp / bắt tốt qua đường trong PV1 => được vượt hạn mức
}

#[inline]
fn should_sample(line_idx: u64, sample_percent: u64) -> bool {
    sample_percent >= 100 || splitmix64(line_idx) % 100 < sample_percent
}

#[inline]
fn splitmix64(mut z: u64) -> u64 {
    z = z.wrapping_add(0x9e37_79b9_7f4a_7c15);
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}

#[inline]
fn parse_lichess_uci(mv_str: &str, pos: &Chess) -> Option<Move> {
    if let Ok(uci) = mv_str.parse::<UciMove>() {
        if let Ok(m) = uci.to_move(pos) {
            return Some(m);
        }
    }
    let std_castle = match mv_str {
        "e1h1" => "e1g1",
        "e1a1" => "e1c1",
        "e8h8" => "e8g8",
        "e8a8" => "e8c8",
        _ => return None,
    };
    std_castle.parse::<UciMove>().ok()?.to_move(pos).ok()
}

/// Điểm theo góc nhìn bên đi ở s0 (STM). Trả về (giá trị, is_mate) với giá trị = cp hoặc số nước mate có dấu.
#[inline]
fn stm_score(pv: &PvEntry, turn: Color) -> Option<(i32, bool)> {
    let flip = |v: i32| if turn == Color::Black { -v } else { v };
    if let Some(m) = pv.mate {
        if m == 0 {
            return None;
        }
        return Some((flip(m), true));
    }
    pv.cp.map(|c| (flip(c.clamp(-30_000, 30_000)), false))
}

#[inline]
fn win_prob(score: i32, is_mate: bool) -> f64 {
    if is_mate {
        if score > 0 { 1.0 } else { 0.0 }
    } else {
        1.0 / (1.0 + (-WIN_PROB_K * score as f64).exp())
    }
}

/// Xác suất thắng cho nhãn Soft-Q: giống win_prob nhưng mate được xếp theo khoảng cách
/// (mate nhanh > mate chậm; bị mate muộn > bị mate sớm), luôn trên/dưới mọi |cp| <= 900 (p = 0.965).
#[inline]
fn soft_q_prob(score: i32, is_mate: bool) -> f64 {
    if is_mate {
        let n = score.unsigned_abs().min(20) as f64;
        if score > 0 { 1.0 - 0.0015 * n } else { 0.0015 * n }
    } else {
        win_prob(score, false)
    }
}

/// 0 = chưa kết thúc, 1 = chiếu hết, 2 = hòa (hết nước / không đủ quân).
#[inline]
fn terminal_kind(pos: &Chess) -> u8 {
    if pos.is_checkmate() {
        1
    } else if pos.is_stalemate() || pos.is_insufficient_material() {
        2
    } else {
        0
    }
}

struct Line {
    uci: Vec<String>,
    terminal: u8,
    has_promo: bool,
    has_ep: bool,
    illegal: bool, // gặp nước không hợp lệ trước khi đủ K_STEPS
}

/// Xác thực tối đa K_STEPS nước của một line bằng shakmaty. Dừng sớm nếu gặp thế kết thúc.
fn walk_line(root: &Chess, line: &str) -> Line {
    let mut pos = root.clone();
    let mut out = Line { uci: Vec::with_capacity(K_STEPS), terminal: 0, has_promo: false, has_ep: false, illegal: false };
    for mv_str in line.split_whitespace().take(K_STEPS) {
        let m = match parse_lichess_uci(mv_str, &pos) {
            Some(m) => m,
            None => {
                out.illegal = true;
                break;
            }
        };
        out.has_promo |= m.promotion().is_some();
        out.has_ep |= m.is_en_passant();
        out.uci.push(UciMove::from_standard(m.clone()).to_string());
        pos.play_unchecked(m);
        out.terminal = terminal_kind(&pos);
        if out.terminal != 0 {
            break;
        }
    }
    out
}

fn home_square_matches(pos: &Chess) -> u32 {
    let start = Chess::default();
    let sb = start.board();
    let b = pos.board();
    let mut n = 0;
    for sq in sb.occupied() {
        if b.piece_at(sq) == sb.piece_at(sq) {
            n += 1;
        }
    }
    n
}

#[inline]
fn zob(p: &Chess) -> u64 {
    p.zobrist_hash::<Zobrist64>(EnPassantMode::Legal).0
}

/// Thế sau mỗi nước trong `first` (phần tử đầu là PV1) và thế sau 2 nửa nước theo PV1.
fn children(root: &Chess, first: &[Move], pv_second: Option<&str>) -> Vec<u64> {
    let mut out = Vec::with_capacity(first.len() + 1);
    for (i, m) in first.iter().enumerate() {
        let mut p = root.clone();
        p.play_unchecked(m.clone());
        if i == 0 {
            if let Some(m2) = pv_second.and_then(|u| parse_lichess_uci(u, &p)) {
                let mut p2 = p.clone();
                p2.play_unchecked(m2);
                out.push(zob(&p2));
            }
        }
        out.push(zob(&p));
    }
    out
}

/// Tập "hàng xóm" dạng Bloom 2 băm: RAM cố định (HashSet cần ~10 GB ở 50M mẫu). Không bao giờ bỏ sót hàng xóm;
/// nhầm ~0.2% thế tốt thành hàng xóm (chỉ mất mẫu đó, không hỏng dữ liệu).
struct Bloom {
    exact: Option<HashSet<u64>>, // không dùng exclude: tập chính xác như golden-3, ra đúng từng byte
    bits: Vec<u64>,
    mask: u64,
}

impl Bloom {
    fn new(samples: usize, exact: bool) -> Self {
        if exact {
            return Self { exact: Some(HashSet::with_capacity(samples * 4)), bits: Vec::new(), mask: 0 };
        }
        let n = (samples as u64 * 5 * 32).next_power_of_two().max(1 << 20);
        Self { exact: None, bits: vec![0; (n / 64) as usize], mask: n - 1 }
    }
    #[inline]
    fn at(&self, z: u64) -> [(usize, u64); 2] {
        [splitmix64(z), splitmix64(z ^ 0xa5a5_5a5a_0f0f_f0f0)].map(|h| (((h & self.mask) / 64) as usize, 1 << (h % 64)))
    }
    fn insert(&mut self, z: u64) {
        if let Some(h) = &mut self.exact {
            h.insert(z);
            return;
        }
        for (i, b) in self.at(z) {
            self.bits[i] |= b;
        }
    }
    fn contains(&self, z: u64) -> bool {
        if let Some(h) = &self.exact {
            return h.contains(&z);
        }
        self.at(z).iter().all(|&(i, b)| self.bits[i] & b != 0)
    }
}

/// Mọi file parquet của các thư mục exclude; thư mục không có file nào là lỗi (gõ sai đường dẫn => lẫn dữ liệu val).
fn exclude_files(dirs: &[String]) -> io::Result<Vec<String>> {
    let mut out = Vec::new();
    for d in dirs {
        let mut v: Vec<String> = fs::read_dir(d)
            .map_err(|e| io::Error::other(format!("exclude: không mở được {d}: {e}")))?
            .filter_map(|e| e.ok().and_then(|e| e.path().to_str().map(String::from)))
            .filter(|p| p.ends_with(".parquet"))
            .collect();
        if v.is_empty() {
            return Err(io::Error::other(format!("exclude: {d} không có file .parquet")));
        }
        v.sort();
        out.append(&mut v);
    }
    Ok(out)
}

/// Nạp thế gốc đã dùng vào `used` và các thế con của chúng vào `near`.
fn load_exclude(files: &[String], used: &mut HashSet<u64>, near: &mut Bloom) -> Result<usize, Box<dyn std::error::Error>> {
    let mut bad = 0;
    for f in files {
        let b = ParquetRecordBatchReaderBuilder::try_new(File::open(f)?)?;
        let names: Vec<String> = b.schema().fields().iter().map(|x| x.name().clone()).collect();
        let want = ["fen", "pv_moves", "offpv_moves", "soft_q_moves"];
        let idx: Vec<usize> = names.iter().enumerate().filter(|(_, n)| want.contains(&n.as_str())).map(|(i, _)| i).collect();
        let mask = ProjectionMask::roots(b.parquet_schema(), idx);
        for batch in b.with_projection(mask).with_batch_size(32_768).build()? {
            let batch = batch?;
            let col = |n: &str| batch.column_by_name(n).and_then(|c| c.as_any().downcast_ref::<StringArray>());
            let fen = col("fen").ok_or_else(|| format!("{f}: thiếu cột fen"))?;
            let (pv, off, sq) = (col("pv_moves"), col("offpv_moves"), col("soft_q_moves"));
            let get = |c: Option<&StringArray>, i: usize| -> String {
                c.filter(|c| !c.is_null(i)).map(|c| c.value(i).to_string()).unwrap_or_default()
            };
            let rows: Vec<Option<(u64, Vec<u64>)>> = (0..batch.num_rows())
                .into_par_iter()
                .map(|i| {
                    let fen: Fen = fen.value(i).parse().ok()?;
                    let root: Chess = fen
                        .into_position(CastlingMode::Standard)
                        .or_else(PositionError::ignore_invalid_castling_rights)
                        .ok()?;
                    let (pv, off, sq) = (get(pv, i), get(off, i), get(sq, i));
                    let mut first: Vec<Move> = Vec::new();
                    for u in pv.split_whitespace().take(1).chain(off.split_whitespace().take(1)).chain(sq.split_whitespace()) {
                        if let Some(m) = parse_lichess_uci(u, &root) {
                            if !first.contains(&m) {
                                first.push(m);
                            }
                        }
                    }
                    Some((zob(&root), children(&root, &first, pv.split_whitespace().nth(1))))
                })
                .collect();
            for r in rows {
                match r {
                    Some((z, kids)) => {
                        used.insert(z);
                        kids.into_iter().for_each(|k| near.insert(k));
                    }
                    None => bad += 1,
                }
            }
        }
    }
    Ok(bad)
}

fn process_line(line: &str, cfg: &Cfg) -> Result<Sample, Reject> {
    if !line.contains("\"pvs\"") {
        return Err(Reject::Parse);
    }
    let parsed: LichessEvalLine = serde_json::from_str(line).map_err(|_| Reject::Parse)?;
    let fen: Fen = parsed.fen.parse().map_err(|_| Reject::Parse)?;
    // Lichess đôi khi ghi quyền nhập thành không khớp vị trí vua/xe: bỏ quyền sai, giữ thế cờ.
    let root: Chess = fen
        .into_position(CastlingMode::Standard)
        .or_else(PositionError::ignore_invalid_castling_rights)
        .map_err(|_| Reject::Parse)?;
    if root.is_game_over() {
        return Err(Reject::RootTerminal);
    }
    let piece_count = root.board().occupied().count() as u32;
    if piece_count < MIN_PIECES {
        return Err(Reject::FewPieces);
    }
    if piece_count == 32 && home_square_matches(&root) >= OPENING_HOME_MATCH {
        return Err(Reject::OpeningBook);
    }
    if root.legal_moves().len() < 2 {
        // Nước duy nhất: không có nhánh phản thực thật, không có giá trị học Policy.
        return Err(Reject::NoMultiPv);
    }

    let ok = |e: &&EvalBlock| e.depth >= cfg.min_depth && e.knodes >= cfg.min_knodes && !e.pvs.is_empty();
    let deep = parsed
        .evals
        .iter()
        .filter(ok)
        .max_by_key(|e| (e.depth, e.pvs.len(), e.knodes))
        .ok_or(Reject::NoDeepEval)?;
    let multi = parsed
        .evals
        .iter()
        .filter(ok)
        .filter(|e| e.pvs.len() >= 2)
        .max_by_key(|e| (e.depth, e.pvs.len(), e.knodes))
        .ok_or(Reject::NoMultiPv)?;

    let turn = root.turn();

    // ---------- PV1 từ bản eval sâu nhất ----------
    let pv0 = &deep.pvs[0];
    let pv = walk_line(&root, &pv0.line);
    if pv.uci.is_empty() || (pv.illegal && pv.uci.len() < K_STEPS) {
        return Err(Reject::PvIllegal);
    }
    if pv.uci.len() < K_STEPS && pv.terminal == 0 {
        return Err(Reject::PvShort);
    }
    let (pv_score, pv_is_mate) = stm_score(pv0, turn).ok_or(Reject::Parse)?;

    // Chiếu hết phải khớp: mate N (bên đi chiếu) = 2N-1 nửa nước; bị chiếu hết trong N = 2N nửa nước.
    if pv_is_mate {
        let plies = if pv_score > 0 { 2 * pv_score - 1 } else { -2 * pv_score } as usize;
        if plies <= K_STEPS && !(pv.terminal == 1 && pv.uci.len() == plies) {
            return Err(Reject::MateMismatch);
        }
    } else if pv.terminal == 1 {
        return Err(Reject::MateMismatch);
    }

    let eval_idx = if pv_is_mate {
        3
    } else {
        let a = pv_score.abs();
        let cap = if pv.has_promo { MAX_PROMO_CP } else { MAX_ABS_CP };
        if a > cap {
            return Err(Reject::EvalRange);
        }
        if a <= 100 { 0 } else if a <= 350 { 1 } else { 2 }
    };

    // ---------- Off-PV từ bản eval Multi-PV ----------
    let m0_first = multi.pvs[0].line.split_whitespace().next().and_then(|s| parse_lichess_uci(s, &root));
    let pv_first = parse_lichess_uci(pv0.line.split_whitespace().next().unwrap_or(""), &root);
    if m0_first.is_none() || m0_first != pv_first {
        return Err(Reject::Disagree);
    }
    let (m0_score, m0_mate) = stm_score(&multi.pvs[0], turn).ok_or(Reject::Parse)?;
    let p_ref = win_prob(m0_score, m0_mate);
    if (win_prob(pv_score, pv_is_mate) - p_ref).abs() > cfg.max_gap {
        return Err(Reject::EvalGap); // hai lần chấm không thống nhất điểm => nhãn value chưa ổn định
    }

    let mut best: Option<(usize, f64, i32, bool)> = None; // (rank, ΔV, score, mate)
    let mut seen_first = vec![m0_first.clone().unwrap()];
    // Soft-Q: mọi nước đầu Multi-PV (cùng cây tìm kiếm) + xác suất thắng STM; cliff = p(pvs[0]) - p(pvs[1])
    let mut sq_moves = vec![UciMove::from_standard(m0_first.clone().unwrap()).to_string()];
    let mut sq_winp = vec![format!("{:.4}", soft_q_prob(m0_score, m0_mate))];
    let mut cliff: Option<f64> = None;
    for (i, alt) in multi.pvs.iter().enumerate().skip(1) {
        let first = match alt.line.split_whitespace().next().and_then(|s| parse_lichess_uci(s, &root)) {
            Some(m) => m,
            None => continue,
        };
        if seen_first.contains(&first) {
            return Err(Reject::OrderInconsistent);
        }
        seen_first.push(first);
        let (sc, mt) = match stm_score(alt, turn) {
            Some(x) => x,
            None => continue,
        };
        let p_i = win_prob(sc, mt);
        if p_i > p_ref + ORDER_TOL {
            return Err(Reject::OrderInconsistent);
        }
        sq_moves.push(UciMove::from_standard(seen_first.last().unwrap().clone()).to_string());
        sq_winp.push(format!("{:.4}", soft_q_prob(sc, mt)));
        if i == 1 {
            cliff = Some((p_ref - p_i).max(0.0));
        }
        let dv = p_ref - p_i;
        if best.map_or(true, |b| dv > b.1) {
            best = Some((i, dv, sc, mt));
        }
    }
    let (rank, dv, off_score, off_mate) = best.ok_or(Reject::OffPvIllegal)?;
    let off = walk_line(&root, &multi.pvs[rank].line);
    if off.uci.is_empty() || Some(&off.uci[0]) == pv.uci.first() {
        return Err(Reject::OffPvIllegal);
    }
    let dv = dv.max(0.0);
    let regret_idx = if dv < REGRET_EDGES[0] { 0 } else if dv < REGRET_EDGES[1] { 1 } else { 2 };

    let phase = if piece_count >= 25 { 0 } else if piece_count >= 15 { 1 } else { 2 };

    // Hàng xóm cùng ván: thế sau mỗi nước đầu Multi-PV (ứng viên nước đi thật của ván) và sau 2 nửa nước PV1.
    let near = children(&root, &seen_first, pv.uci.get(1).map(String::as_str));
    let board = root.board();
    let pawns = board.pawns();
    let pawn_key = splitmix64((pawns & board.white()).0) ^ splitmix64((pawns & board.black()).0).rotate_left(17);
    let endgame_key = if piece_count <= ENDGAME_MAX_PIECES {
        let mat = board.material();
        let pack = |c: &shakmaty::ByRole<u8>| {
            (c.pawn as u64) | (c.knight as u64) << 4 | (c.bishop as u64) << 8 | (c.rook as u64) << 12 | (c.queen as u64) << 16
        };
        // Không phân biệt màu: KRP-KR của Trắng và của Đen là cùng một loại tàn cuộc.
        let (a, b) = (pack(&mat.white), pack(&mat.black));
        Some(a.max(b) << 20 | a.min(b))
    } else {
        None
    };
    let root_has_ep = root.ep_square(EnPassantMode::Legal).is_some();

    Ok(Sample {
        zobrist: zob(&root),
        fen: Epd::from_position(&root, EnPassantMode::Legal).to_string(),
        depth: deep.depth.min(255) as u8,
        knodes: deep.knodes.min(u32::MAX as u64) as u32,
        multipv: multi.pvs.len().min(255) as u8,
        piece_count: piece_count as u8,
        phase,
        pv_eval_cp: pv_score,
        pv_is_mate,
        pv_len: pv.uci.len() as u8,
        pv_moves: pv.uci.join(" "),
        pv_terminal: pv.terminal,
        offpv_rank: rank as u8,
        offpv_depth: multi.depth.min(255) as u8,
        offpv_eval_cp: off_score,
        offpv_is_mate: off_mate,
        offpv_len: off.uci.len() as u8,
        offpv_moves: off.uci.join(" "),
        delta_v: dv as f32,
        soft_q_moves: sq_moves.join(" "),
        soft_q_winp: sq_winp.join(" "),
        cliff_delta_v: cliff.unwrap_or(dv) as f32,
        eval_idx,
        regret_idx,
        near,
        pawn_key,
        endgame_key,
        rare: pv.has_promo || pv.has_ep || root_has_ep,
    })
}

// ============================ PARQUET ============================
fn build_schema() -> Arc<Schema> {
    Arc::new(Schema::new(vec![
        Field::new("fen", DataType::Utf8, false),
        Field::new("zobrist", DataType::UInt64, false),
        Field::new("depth", DataType::UInt8, false),
        Field::new("knodes", DataType::UInt32, false),
        Field::new("multipv", DataType::UInt8, false),
        Field::new("piece_count", DataType::UInt8, false),
        Field::new("phase", DataType::UInt8, false),
        Field::new("pv_eval_cp", DataType::Int32, false),
        Field::new("pv_is_mate", DataType::Boolean, false),
        Field::new("pv_moves", DataType::Utf8, false),
        Field::new("pv_len", DataType::UInt8, false),
        Field::new("pv_terminal", DataType::UInt8, false),
        Field::new("has_offpv_eval", DataType::Boolean, false),
        Field::new("offpv_rank", DataType::UInt8, false),
        Field::new("offpv_depth", DataType::UInt8, false),
        Field::new("offpv_eval_cp", DataType::Int32, false),
        Field::new("offpv_is_mate", DataType::Boolean, false),
        Field::new("offpv_moves", DataType::Utf8, false),
        Field::new("offpv_len", DataType::UInt8, false),
        Field::new("delta_v", DataType::Float32, false),
        Field::new("soft_q_moves", DataType::Utf8, false),
        Field::new("soft_q_winp", DataType::Utf8, false),
        Field::new("cliff_delta_v", DataType::Float32, false),
    ]))
}

fn to_batch(rows: &mut Vec<Sample>, schema: &Arc<Schema>) -> RecordBatch {
    let rows = std::mem::take(rows);
    macro_rules! col {
        ($arr:ident, $f:ident) => {
            Arc::new($arr::from(rows.iter().map(|r| r.$f).collect::<Vec<_>>())) as ArrayRef
        };
    }
    macro_rules! scol {
        ($f:ident) => {
            Arc::new(StringArray::from(rows.iter().map(|r| r.$f.as_str()).collect::<Vec<_>>())) as ArrayRef
        };
    }
    let cols: Vec<ArrayRef> = vec![
        scol!(fen),
        col!(UInt64Array, zobrist),
        col!(UInt8Array, depth),
        col!(UInt32Array, knodes),
        col!(UInt8Array, multipv),
        col!(UInt8Array, piece_count),
        col!(UInt8Array, phase),
        col!(Int32Array, pv_eval_cp),
        col!(BooleanArray, pv_is_mate),
        scol!(pv_moves),
        col!(UInt8Array, pv_len),
        col!(UInt8Array, pv_terminal),
        Arc::new(BooleanArray::from(vec![true; rows.len()])) as ArrayRef,
        col!(UInt8Array, offpv_rank),
        col!(UInt8Array, offpv_depth),
        col!(Int32Array, offpv_eval_cp),
        col!(BooleanArray, offpv_is_mate),
        scol!(offpv_moves),
        col!(UInt8Array, offpv_len),
        col!(Float32Array, delta_v),
        scol!(soft_q_moves),
        scol!(soft_q_winp),
        col!(Float32Array, cliff_delta_v),
    ];
    RecordBatch::try_new(schema.clone(), cols).expect("Tạo RecordBatch thất bại")
}

/// Ghi shard nguyên tử: `<prefix>_XXX.parquet.tmp` -> rename khi đóng.
struct ShardWriter {
    out_dir: String,
    prefix: &'static str,
    schema: Arc<Schema>,
    props: WriterProperties,
    shard_size: usize,
    row_group: usize,
    idx: usize,
    rows_in_shard: usize,
    total: usize,
    buf: Vec<Sample>,
    writer: Option<(ArrowWriter<File>, String, String)>,
    closed: Vec<String>,
}

impl ShardWriter {
    fn new(out_dir: &str, prefix: &'static str, schema: Arc<Schema>, props: WriterProperties, cfg: &Cfg) -> Self {
        Self {
            out_dir: out_dir.to_string(),
            prefix,
            schema,
            props,
            shard_size: cfg.shard_size,
            row_group: cfg.row_group,
            idx: 0,
            rows_in_shard: 0,
            total: 0,
            buf: Vec::with_capacity(cfg.row_group),
            writer: None,
            closed: Vec::new(),
        }
    }

    fn push(&mut self, s: Sample) -> io::Result<bool> {
        self.buf.push(s);
        self.total += 1;
        if self.buf.len() >= self.row_group || self.rows_in_shard + self.buf.len() >= self.shard_size {
            return self.flush();
        }
        Ok(false)
    }

    /// Trả về true nếu vừa đóng xong một shard.
    fn flush(&mut self) -> io::Result<bool> {
        if self.buf.is_empty() {
            return Ok(false);
        }
        if self.writer.is_none() {
            let tmp = format!("{}/{}_{:03}.parquet.tmp", self.out_dir, self.prefix, self.idx);
            let fin = format!("{}/{}_{:03}.parquet", self.out_dir, self.prefix, self.idx);
            let w = ArrowWriter::try_new(File::create(&tmp)?, self.schema.clone(), Some(self.props.clone()))
                .map_err(io::Error::other)?;
            self.writer = Some((w, tmp, fin));
        }
        let n = self.buf.len();
        let batch = to_batch(&mut self.buf, &self.schema);
        self.writer.as_mut().unwrap().0.write(&batch).map_err(io::Error::other)?;
        self.rows_in_shard += n;
        if self.rows_in_shard >= self.shard_size {
            self.close_shard()?;
            return Ok(true);
        }
        Ok(false)
    }

    fn close_shard(&mut self) -> io::Result<()> {
        if let Some((w, tmp, fin)) = self.writer.take() {
            w.close().map_err(io::Error::other)?;
            fs::rename(&tmp, &fin)?;
            println!(">> [OK] Đóng shard nguyên tử: {} ({} mẫu)", fin, self.rows_in_shard);
            self.closed.push(fin);
            self.idx += 1;
            self.rows_in_shard = 0;
        }
        Ok(())
    }

    fn finish(&mut self) -> io::Result<()> {
        self.flush()?;
        self.close_shard()
    }
}

// ============================ THỐNG KÊ & HẠN MỨC ============================
#[derive(Default)]
struct Stats {
    total: usize,
    phase: [usize; 3],
    eval: [usize; 4],
    regret: [usize; 3],
    rare: usize,
    rejects: [u64; N_REJECT],
    dv_sum: f64,
    dv_hist: [usize; 6], // <0.02, <0.05, <0.10, <0.20, <0.40, >=0.40
    offpv_len_sum: usize,
    offpv_len_hist: [usize; 7],
    pv_len_hist: [usize; 7],
    depth_hist: [usize; 6], // 20-24, 25-29, 30-39, 40-49, 50-59, 60+
    multipv_hist: [usize; 6], // 2,3,4,5,6+ (idx 0..4), idx5 unused
    pv_mate: usize,
    offpv_mate: usize,
}

impl Stats {
    /// Lockstep pacing: nhóm b chỉ được nhận khi count_b < quota_b * (total + slack).
    fn admits(&self, s: &Sample, slack: usize, wide: bool) -> bool {
        if s.rare {
            return true;
        }
        let t = (self.total + slack) as f64;
        let (ph, ev, rg) = if wide { (PHASE_WIDE, EVAL_WIDE, REGRET_WIDE) } else { (PHASE_QUOTA, EVAL_QUOTA, REGRET_QUOTA) };
        (self.phase[s.phase as usize] as f64) < ph[s.phase as usize] * t
            && (self.eval[s.eval_idx] as f64) < ev[s.eval_idx] * t
            && (self.regret[s.regret_idx] as f64) < rg[s.regret_idx] * t
    }

    fn record(&mut self, s: &Sample) {
        self.total += 1;
        self.phase[s.phase as usize] += 1;
        self.eval[s.eval_idx] += 1;
        self.regret[s.regret_idx] += 1;
        self.rare += s.rare as usize;
        let dv = s.delta_v as f64;
        self.dv_sum += dv;
        let hb = [0.02, 0.05, 0.10, 0.20, 0.40].iter().position(|&e| dv < e).unwrap_or(5);
        self.dv_hist[hb] += 1;
        self.offpv_len_sum += s.offpv_len as usize;
        self.offpv_len_hist[s.offpv_len as usize] += 1;
        self.pv_len_hist[s.pv_len as usize] += 1;
        let d = s.depth as usize;
        let db = if d < 25 { 0 } else if d < 30 { 1 } else if d < 40 { 2 } else if d < 50 { 3 } else if d < 60 { 4 } else { 5 };
        self.depth_hist[db] += 1;
        self.multipv_hist[(s.multipv as usize).clamp(2, 6) - 2] += 1;
        self.pv_mate += s.pv_is_mate as usize;
        self.offpv_mate += s.offpv_is_mate as usize;
    }
}

fn pct(n: usize, d: usize) -> f64 {
    (n as f64 * 10000.0 / d.max(1) as f64).round() / 100.0
}

fn named(names: &[&str], counts: &[usize], total: usize) -> serde_json::Value {
    let mut m = serde_json::Map::new();
    for (n, c) in names.iter().zip(counts) {
        m.insert(n.to_string(), json!({"count": c, "pct": pct(*c, total)}));
    }
    serde_json::Value::Object(m)
}

#[allow(clippy::too_many_arguments)]
fn write_manifest(
    out_dir: &str,
    cfg: &Cfg,
    st: &Stats,
    train: &ShardWriter,
    val: &ShardWriter,
    lines_scanned: u64,
    lines_sampled: u64,
    elapsed: f64,
    complete: bool,
    excluded: usize,
) -> io::Result<()> {
    let t = st.total;
    let mut rej = serde_json::Map::new();
    for (n, c) in REJECT_NAMES.iter().zip(st.rejects.iter()) {
        rej.insert(n.to_string(), json!(c));
    }
    let trap = st.regret[2];
    let m = json!({
        "schema_version": if cfg.exclude.is_empty() && !cfg.wide && cfg.max_gap >= 1.0 { "v4-golden-3" } else { "v4-golden-4" },
        "complete": complete,
        "source": "lichess_db_eval.jsonl.zst",
        "config": {
            "target": cfg.target, "sample_percent": cfg.sample, "min_depth": cfg.min_depth,
            "min_knodes": cfg.min_knodes, "val_permille": cfg.val_permille,
            "shard_size": cfg.shard_size, "row_group": cfg.row_group, "pacing_slack": cfg.slack, "pacing": cfg.pacing, "diversity": cfg.diversity,
            "wide": cfg.wide, "max_gap": cfg.max_gap, "exclude": cfg.exclude, "excluded_positions": excluded,
            "pawn_key_cap": PAWN_KEY_CAP, "endgame_mat_cap": ENDGAME_MAT_CAP,
            "k_steps": K_STEPS, "max_abs_cp": MAX_ABS_CP, "max_promo_cp": MAX_PROMO_CP,
            "win_prob_k": WIN_PROB_K, "regret_edges": REGRET_EDGES,
        },
        "progress": {
            "lines_scanned": lines_scanned, "lines_sampled": lines_sampled,
            "elapsed_sec": (elapsed * 10.0).round() / 10.0,
            "accepted_per_sampled_pct": pct(t, lines_sampled as usize),
        },
        "counts": {"total": t, "train": train.total, "val": val.total},
        "files": {"train": train.closed, "val": val.closed},
        "distribution": {
            "phase": named(&PHASE_NAMES, &st.phase, t),
            "eval": named(&EVAL_NAMES, &st.eval, t),
            "regret": named(&REGRET_NAMES, &st.regret, t),
            "rare_promo_or_ep_pct": pct(st.rare, t),
        },
        "qa": {
            "multipv_coverage_pct": if t > 0 { 100.0 } else { 0.0 },
            "trap_dv_ge_010_pct": pct(trap, t),
            "mean_delta_v": if t > 0 { st.dv_sum / t as f64 } else { 0.0 },
            "delta_v_hist": {"lt_0.02": st.dv_hist[0], "0.02_0.05": st.dv_hist[1], "0.05_0.10": st.dv_hist[2],
                              "0.10_0.20": st.dv_hist[3], "0.20_0.40": st.dv_hist[4], "ge_0.40": st.dv_hist[5]},
            "mean_offpv_len": if t > 0 { st.offpv_len_sum as f64 / t as f64 } else { 0.0 },
            "offpv_len_hist": st.offpv_len_hist,
            "pv_len_hist": st.pv_len_hist,
            "depth_hist": {"20_24": st.depth_hist[0], "25_29": st.depth_hist[1], "30_39": st.depth_hist[2],
                           "40_49": st.depth_hist[3], "50_59": st.depth_hist[4], "60_plus": st.depth_hist[5]},
            "multipv_hist": {"2": st.multipv_hist[0], "3": st.multipv_hist[1], "4": st.multipv_hist[2],
                             "5": st.multipv_hist[3], "6_plus": st.multipv_hist[4]},
            "pv_mate_pct": pct(st.pv_mate, t),
            "offpv_mate_pct": pct(st.offpv_mate, t),
            "duplicate_rate_pct": 0.0,
        },
        "rejects": rej,
        "notes": [
            "FEN nguồn Lichess chỉ có 4 trường: halfmove_clock/fullmove KHÔNG có; cột fen lưu dạng EPD 4 trường.",
            "Điểm số ở góc nhìn bên đi tại s0 (STM). Mate lưu số nước mate có dấu (+ = bên đi chiếu hết).",
            "PV1 từ eval sâu nhất; Off-PV và delta_v từ eval Multi-PV sâu nhất (offpv_depth), cùng nước đầu PV1.",
        ],
    });
    let tmp = format!("{out_dir}/manifest.json.tmp");
    let mut f = File::create(&tmp)?;
    f.write_all(serde_json::to_string_pretty(&m)?.as_bytes())?;
    drop(f);
    fs::rename(&tmp, format!("{out_dir}/manifest.json"))
}

// ============================ MAIN ============================
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = env::args().collect();
    if args.len() < 3 {
        eprintln!(
            "Cách dùng:\n  {} <input.jsonl.zst | - | -raw> <out_dir> [key=value ...]\n\
             (-    = đọc zstd từ STDIN; -raw = đọc JSONL đã giải nén từ STDIN)\n\
             Tham số: target=20000000 sample=100 min_depth=20 min_knodes=500 val_permille=50\n\
                      shard_size=1000000 row_group=50000 slack=20000 pacing=1 diversity=1",
            args[0]
        );
        std::process::exit(1);
    }
    let input_arg = &args[1];
    let out_dir = args[2].trim_end_matches('/').to_string();
    let cfg = parse_cfg(&args[3..]).unwrap_or_else(|e| {
        eprintln!("{e}");
        std::process::exit(1);
    });

    let mut reader: BufReader<Box<dyn Read>> = if input_arg == "-raw" {
        println!(">> Đọc JSONL thô từ STDIN...");
        BufReader::with_capacity(8 << 20, Box::new(io::stdin()))
    } else if input_arg == "-" {
        println!(">> Đọc zstd từ STDIN...");
        let dec = zstd::stream::read::Decoder::new(BufReader::with_capacity(4 << 20, io::stdin()))?;
        BufReader::with_capacity(8 << 20, Box::new(dec))
    } else if input_arg.ends_with(".zst") {
        println!(">> Đọc zstd từ file: {input_arg}");
        let dec = zstd::stream::read::Decoder::new(BufReader::with_capacity(4 << 20, File::open(input_arg)?))?;
        BufReader::with_capacity(8 << 20, Box::new(dec))
    } else {
        println!(">> Đọc JSONL từ file: {input_arg}");
        BufReader::with_capacity(8 << 20, Box::new(File::open(input_arg)?))
    };

    let ex_files = exclude_files(&cfg.exclude)?;
    if cfg.exclude.iter().any(|d| fs::canonicalize(d).ok().is_some_and(|a| fs::canonicalize(&out_dir).ok() == Some(a))) {
        return Err("exclude trùng thư mục đầu ra: builder sẽ xóa mất dữ liệu cũ".into());
    }
    let mut ex_rows = 0;
    for f in &ex_files {
        ex_rows += ParquetRecordBatchReaderBuilder::try_new(File::open(f)?)?.metadata().file_metadata().num_rows() as usize;
    }

    fs::create_dir_all(&out_dir)?;
    for e in fs::read_dir(&out_dir)? {
        let p = e?.path();
        let name = p.file_name().and_then(|s| s.to_str()).unwrap_or("");
        if ((name.starts_with("train_") || name.starts_with("val_")) && name.contains(".parquet")) || name.starts_with("manifest.json") {
            fs::remove_file(&p)?; // làm lại từ đầu: tránh lẫn shard cũ
        }
    }

    let schema = build_schema();
    let props = WriterProperties::builder()
        .set_compression(Compression::ZSTD(ZstdLevel::try_new(3)?))
        .set_max_row_group_size(cfg.row_group)
        .build();
    let mut train = ShardWriter::new(&out_dir, "train", schema.clone(), props.clone(), &cfg);
    let mut val = ShardWriter::new(&out_dir, "val", schema.clone(), props.clone(), &cfg);

    println!(
        ">> Mục tiêu {} mẫu | sample={}% | depth>={} | knodes>={} | val={}‰",
        cfg.target, cfg.sample, cfg.min_depth, cfg.min_knodes, cfg.val_permille
    );

    let mut st = Stats::default();
    let mut seen: HashSet<u64> = HashSet::with_capacity(cfg.target + cfg.target / 8);
    let mut used: HashSet<u64> = HashSet::with_capacity(ex_rows + ex_rows / 8);
    let mut near_set = Bloom::new(if cfg.diversity { cfg.target + ex_rows } else { 0 }, ex_rows == 0);
    if ex_rows > 0 {
        let t = Instant::now();
        let bad = load_exclude(&ex_files, &mut used, &mut near_set)?;
        println!(">> Đã nạp {} thế đã dùng từ {} file ({:.0}s), {} dòng hỏng", used.len(), ex_files.len(), t.elapsed().as_secs_f64(), bad);
    }
    let mut pawn_count: HashMap<u64, u32> = HashMap::new();
    let mut eg_count: HashMap<u64, u32> = HashMap::new();
    let mut lines_scanned: u64 = 0;
    let mut lines_sampled: u64 = 0;
    let mut chunk: Vec<String> = Vec::with_capacity(CHUNK_LINES);
    let mut line_buf = String::with_capacity(4096);
    let start = Instant::now();
    let mut next_log = 100_000usize;

    'outer: loop {
        chunk.clear();
        while chunk.len() < CHUNK_LINES {
            line_buf.clear();
            if reader.read_line(&mut line_buf)? == 0 {
                break;
            }
            lines_scanned += 1;
            if should_sample(lines_scanned, cfg.sample) {
                chunk.push(std::mem::replace(&mut line_buf, String::with_capacity(4096)));
            }
        }
        if chunk.is_empty() {
            break;
        }
        lines_sampled += chunk.len() as u64;

        let results: Vec<Result<Sample, Reject>> = chunk.par_iter().map(|l| process_line(l, &cfg)).collect();

        for r in results {
            let s = match r {
                Ok(s) => s,
                Err(e) => {
                    st.rejects[e as usize] += 1;
                    continue;
                }
            };
            if seen.contains(&s.zobrist) {
                st.rejects[Reject::Duplicate as usize] += 1;
                continue;
            }
            if used.contains(&s.zobrist) {
                st.rejects[Reject::AlreadyUsed as usize] += 1;
                continue;
            }
            if cfg.diversity && (near_set.contains(s.zobrist) || s.near.iter().any(|z| seen.contains(z) || used.contains(z))) {
                st.rejects[Reject::NeighborChain as usize] += 1;
                continue;
            }
            let cap_base = (st.total + cfg.slack) as f64;
            if cfg.diversity && (*pawn_count.get(&s.pawn_key).unwrap_or(&0) as f64) >= PAWN_KEY_CAP * cap_base {
                st.rejects[Reject::PawnCap as usize] += 1;
                continue;
            }
            if cfg.diversity {
                if let Some(k) = s.endgame_key {
                    if (*eg_count.get(&k).unwrap_or(&0) as f64) >= ENDGAME_MAT_CAP * cap_base {
                        st.rejects[Reject::EndgameCap as usize] += 1;
                        continue;
                    }
                }
            }
            if cfg.pacing && !st.admits(&s, cfg.slack, cfg.wide) {
                st.rejects[Reject::Quota as usize] += 1;
                continue;
            }
            seen.insert(s.zobrist);
            if cfg.diversity {
                s.near.iter().for_each(|&z| near_set.insert(z));
                *pawn_count.entry(s.pawn_key).or_insert(0) += 1;
                if let Some(k) = s.endgame_key {
                    *eg_count.entry(k).or_insert(0) += 1;
                }
            }
            st.record(&s);
            let to_val = splitmix64(s.zobrist ^ 0x5eed_0f_ca1) % 1000 < cfg.val_permille;
            let closed = if to_val { val.push(s)? } else { train.push(s)? };
            if closed {
                write_manifest(&out_dir, &cfg, &st, &train, &val, lines_scanned, lines_sampled,
                               start.elapsed().as_secs_f64(), false, used.len())?;
            }

            if st.total >= next_log {
                next_log += 250_000;
                let secs = start.elapsed().as_secs_f64().max(0.1);
                let t = st.total;
                println!(
                    "Thu {:>9}/{} | quét {:>11} | {:>6.0} mẫu/s | Ph[O {:.0}% M {:.0}% E {:.0}%] Ev[{:.0}/{:.0}/{:.0}/{:.0}] Rg[flat {:.0}% subtle {:.0}% trap {:.0}%] offlen {:.2}",
                    t, cfg.target, lines_scanned, t as f64 / secs,
                    pct(st.phase[0], t), pct(st.phase[1], t), pct(st.phase[2], t),
                    pct(st.eval[0], t), pct(st.eval[1], t), pct(st.eval[2], t), pct(st.eval[3], t),
                    pct(st.regret[0], t), pct(st.regret[1], t), pct(st.regret[2], t),
                    st.offpv_len_sum as f64 / t as f64,
                );
            }
            if st.total >= cfg.target {
                break 'outer;
            }
        }
    }

    train.finish()?;
    val.finish()?;
    let complete = st.total >= cfg.target;
    write_manifest(&out_dir, &cfg, &st, &train, &val, lines_scanned, lines_sampled,
                   start.elapsed().as_secs_f64(), complete, used.len())?;

    println!(
        "\n{} {} mẫu (train {} / val {}) trong {:.1}s | quét {} dòng | trap(ΔV>=0.10)={:.1}% | offlen TB={:.2}",
        if complete { "HOÀN TẤT!" } else { "HẾT DỮ LIỆU ĐẦU VÀO — CHƯA ĐỦ MỤC TIÊU:" },
        st.total, train.total, val.total, start.elapsed().as_secs_f64(), lines_scanned,
        pct(st.regret[2], st.total), st.offpv_len_sum as f64 / st.total.max(1) as f64,
    );
    println!("Lý do loại:");
    for (n, c) in REJECT_NAMES.iter().zip(st.rejects.iter()) {
        println!("  {n:<28} {c}");
    }
    if !complete {
        std::process::exit(2);
    }
    Ok(())
}
