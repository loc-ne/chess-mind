//! High-speed Rust PyO3 + Rayon Parquet DataLoader for Chess World Model v4.1 Final.
//! Eliminates Python CPU bottlenecks when streaming 20M Multi-PV trajectories (19ch sq / 16ch rule).
//!
//! Build & install directly into Python environment:
//!   cd rust/chess_wm_loader && pip install maturin && maturin develop --release

use arrow::array::{Array, BooleanArray, Float32Array, Int16Array, Int32Array, StringArray, UInt8Array};
use arrow::record_batch::RecordBatch;
use numpy::ndarray::{Array1, Array2, Array3, Array4};
use numpy::IntoPyArray;
use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;
use pyo3::exceptions::PyRuntimeError;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};
use rand::rngs::SmallRng;
use rand::seq::SliceRandom;
use rand::SeedableRng;
use rayon::prelude::*;
use shakmaty::fen::Fen;
use shakmaty::uci::UciMove;
use shakmaty::{CastlingMode, Chess, Color, Position, Role, Square};
use std::collections::HashMap;
use std::fs::File as StdFile;
use std::sync::OnceLock;

mod compare;
mod search;

const NUM_ACTIONS: usize = 1858;
const LEGAL_PACKED_BYTES: usize = 233;

static MOVE_TO_ID: OnceLock<HashMap<(u8, u8, u8), usize>> = OnceLock::new();

fn action_table() -> &'static HashMap<(u8, u8, u8), usize> {
    MOVE_TO_ID.get_or_init(|| {
        let mut map = HashMap::with_capacity(NUM_ACTIONS);
        let mut idx = 0usize;
        let dirs: [(i8, i8); 8] = [
            (1, 0), (-1, 0), (0, 1), (0, -1),
            (1, 1), (1, -1), (-1, 1), (-1, -1),
        ];
        for s in 0u8..64 {
            let r = (s / 8) as i8;
            let f = (s % 8) as i8;
            for (dr, df) in dirs {
                let mut nr = r + dr;
                let mut nf = f + df;
                while (0..8).contains(&nr) && (0..8).contains(&nf) {
                    map.insert((s, (nr * 8 + nf) as u8, 0), idx);
                    idx += 1;
                    nr += dr;
                    nf += df;
                }
            }
        }
        let knights: [(i8, i8); 8] = [
            (2, 1), (2, -1), (-2, 1), (-2, -1),
            (1, 2), (1, -2), (-1, 2), (-1, -2),
        ];
        for s in 0u8..64 {
            let r = (s / 8) as i8;
            let f = (s % 8) as i8;
            for (dr, df) in knights {
                let nr = r + dr;
                let nf = f + df;
                if (0..8).contains(&nr) && (0..8).contains(&nf) {
                    map.insert((s, (nr * 8 + nf) as u8, 0), idx);
                    idx += 1;
                }
            }
        }
        for f in 0i8..8 {
            let s = (6 * 8 + f) as u8;
            for df in [-1i8, 0, 1] {
                let nf = f + df;
                if (0..8).contains(&nf) {
                    let d = (7 * 8 + nf) as u8;
                    for promo in 1u8..=3 {
                        map.insert((s, d, promo), idx);
                        idx += 1;
                    }
                }
            }
        }
        assert_eq!(idx, NUM_ACTIONS);
        map
    })
}

#[inline]
fn flip_sq(sq: u8) -> u8 {
    sq ^ 56
}

fn uci_to_action_id(uci: &str, is_black: bool) -> Option<usize> {
    let b = uci.as_bytes();
    if b.len() < 4 {
        return None;
    }
    let f1 = b[0].wrapping_sub(b'a');
    let r1 = b[1].wrapping_sub(b'1');
    let f2 = b[2].wrapping_sub(b'a');
    let r2 = b[3].wrapping_sub(b'1');
    if f1 >= 8 || r1 >= 8 || f2 >= 8 || r2 >= 8 {
        return None;
    }
    let mut u = r1 * 8 + f1;
    let mut v = r2 * 8 + f2;
    if is_black {
        u = flip_sq(u);
        v = flip_sq(v);
    }
    let promo = if b.len() >= 5 {
        match b[4].to_ascii_lowercase() {
            b'n' => 1,
            b'b' => 2,
            b'r' => 3,
            _ => 0,
        }
    } else {
        0
    };
    action_id(u, v, promo)
}

/// u, v đã ở góc nhìn bên đi; promo: 0 = thường/Hậu, 1 Mã, 2 Tượng, 3 Xe.
fn action_id(u: u8, v: u8, promo: u8) -> Option<usize> {
    action_table().get(&(u, v, promo)).copied()
}

struct EncodedBoard {
    sq_feats: [f32; 64 * 19],
    rule_feats: [f32; 16],
    sq_target: [u8; 64],
    tac_map: [f32; 64 * 4],
    castling: [f32; 4],
    ep: i64,
    check: f32,
    term: i64,
    legal_packed: [u8; LEGAL_PACKED_BYTES],
}

fn role_idx(role: Role) -> usize {
    match role {
        Role::Pawn => 0,
        Role::Knight => 1,
        Role::Bishop => 2,
        Role::Rook => 3,
        Role::Queen => 4,
        Role::King => 5,
    }
}

fn piece_val(role: Role) -> f32 {
    match role {
        Role::Pawn => 1.0,
        Role::Knight => 3.0,
        Role::Bishop => 3.25,
        Role::Rook => 5.0,
        Role::Queen => 9.0,
        Role::King => 0.0,
    }
}

/// Các quân của `color` bị ghim tuyệt đối vào vua của chính nó.
fn pinned_pieces(board: &shakmaty::Board, color: Color) -> shakmaty::Bitboard {
    use shakmaty::{attacks, Bitboard};
    let Some(ksq) = board.king_of(color) else { return Bitboard::EMPTY };
    let them = board.by_color(!color);
    let snipers = (attacks::rook_attacks(ksq, Bitboard::EMPTY) & board.rooks_and_queens() & them)
        | (attacks::bishop_attacks(ksq, Bitboard::EMPTY) & board.bishops_and_queens() & them);
    let mut pinned = Bitboard::EMPTY;
    for s in snipers {
        let blockers = attacks::between(ksq, s) & board.occupied();
        if blockers.count() == 1 && (blockers & board.by_color(color)).any() {
            pinned |= blockers;
        }
    }
    pinned
}

fn encode_board_v4(pos: &Chess) -> EncodedBoard {
    let mut out = EncodedBoard {
        sq_feats: [0.0; 64 * 19],
        rule_feats: [0.0; 16],
        sq_target: [0; 64],
        tac_map: [0.0; 64 * 4],
        castling: [0.0; 4],
        ep: 8,
        check: 0.0,
        term: 0,
        legal_packed: [0; LEGAL_PACKED_BYTES],
    };

    let turn = pos.turn();
    let opp = !turn;
    let is_black = turn == Color::Black;
    let board = pos.board();
    let occupied = board.occupied();

    let mut own_mat = 0.0f32;
    let mut opp_mat = 0.0f32;
    let mut non_pawn_mat = 0.0f32;
    let pinned = pinned_pieces(board, Color::White) | pinned_pieces(board, Color::Black);

    for sq_u8 in 0u8..64 {
        let sq = Square::new(sq_u8 as u32);
        let c_sq = (if is_black { flip_sq(sq_u8) } else { sq_u8 }) as usize;

        if let Some(p) = board.piece_at(sq) {
            let r_i = role_idx(p.role);
            let v = piece_val(p.role);
            if p.color == turn {
                out.sq_feats[c_sq * 19 + r_i] = 1.0;
                out.sq_target[c_sq] = (r_i + 1) as u8;
                own_mat += v;
            } else {
                out.sq_feats[c_sq * 19 + 6 + r_i] = 1.0;
                out.sq_target[c_sq] = (7 + r_i) as u8;
                opp_mat += v;
            }
            if matches!(p.role, Role::Knight | Role::Bishop | Role::Rook | Role::Queen) {
                non_pawn_mat += v;
            }
        } else {
            out.sq_feats[c_sq * 19 + 12] = 1.0;
            out.sq_target[c_sq] = 0;
        }

        let own_atk = board.attacks_to(sq, turn, occupied).count();
        let opp_atk = board.attacks_to(sq, opp, occupied).count();
        out.tac_map[c_sq * 4] = (own_atk.min(4) as f32) / 4.0;
        out.tac_map[c_sq * 4 + 1] = (opp_atk.min(4) as f32) / 4.0;

        if let Some(p) = board.piece_at(sq) {
            if pinned.contains(sq) {
                out.tac_map[c_sq * 4 + 2] = 1.0; // bị ghim tuyệt đối vào vua (= python-chess Board.is_pinned)
            }
            // Simple fast hanging piece indicator
            if p.role != Role::King {
                let hanging = (p.color == turn && opp_atk > 0 && own_atk == 0)
                    || (p.color == opp && own_atk > 0 && opp_atk == 0);
                if hanging {
                    out.tac_map[c_sq * 4 + 3] = 1.0;
                }
            }
        }
    }

    // Castling rights
    let castles = pos.castles();
    let own_k = if castles.has(turn, shakmaty::CastlingSide::KingSide) { 1.0 } else { 0.0 };
    let own_q = if castles.has(turn, shakmaty::CastlingSide::QueenSide) { 1.0 } else { 0.0 };
    let opp_k = if castles.has(opp, shakmaty::CastlingSide::KingSide) { 1.0 } else { 0.0 };
    let opp_q = if castles.has(opp, shakmaty::CastlingSide::QueenSide) { 1.0 } else { 0.0 };
    out.castling = [own_k, own_q, opp_k, opp_q];
    for c_sq in 0..64 {
        out.sq_feats[c_sq * 19 + 13] = own_k;
        out.sq_feats[c_sq * 19 + 14] = own_q;
        out.sq_feats[c_sq * 19 + 15] = opp_k;
        out.sq_feats[c_sq * 19 + 16] = opp_q;
    }

    if let Some(ep_sq) = pos.ep_square(shakmaty::EnPassantMode::Legal) {
        let ep_u8 = ep_sq as u8;
        let c_ep = (if is_black { flip_sq(ep_u8) } else { ep_u8 }) as usize;
        out.sq_feats[c_ep * 19 + 17] = 1.0;
        out.ep = ep_sq.file() as i64;
    }

    let in_chk = if pos.is_check() { 1.0 } else { 0.0 };
    out.check = in_chk;
    for c_sq in 0..64 {
        out.sq_feats[c_sq * 19 + 18] = in_chk;
    }

    out.rule_feats[0..4].copy_from_slice(&out.castling);
    out.rule_feats[4 + (out.ep as usize)] = 1.0;
    out.rule_feats[13] = in_chk;
    out.rule_feats[14] = ((own_mat - opp_mat) / 39.0).clamp(-1.0, 1.0);
    out.rule_feats[15] = (non_pawn_mat / 62.0).clamp(0.0, 1.0);

    out.term = if pos.is_checkmate() {
        1
    } else if pos.is_stalemate() {
        2
    } else if pos.is_insufficient_material() {
        3
    } else {
        0
    };

    for mv in pos.legal_moves() {
        let uci = mv.to_uci(CastlingMode::Standard).to_string();
        if let Some(aid) = uci_to_action_id(&uci, is_black) {
            out.legal_packed[aid >> 3] |= 1u8 << (aid & 7);
        }
    }

    out
}

struct RawRow {
    fen: String,
    eval_cp: i32,
    is_mate: bool,
    pv_moves: String,
    offpv_moves: String,
    offpv_eval_cp: i32,
    offpv_is_mate: bool,
    has_offpv_eval: bool,
    cliff_delta_v: f32,
    cliff_known: bool,
    delta_v: f32, // < 0 = không có cột delta_v (loss tự tính p0 - p_off)
    soft_q_moves: String,
    soft_q_winp: String,
}

struct SampleOut {
    sq_feats_all: Vec<f32>,
    rule_feats_all: Vec<f32>,
    pv_actions: Vec<i64>,
    pv_len: i64,
    eval_cp: i32,
    is_mate: bool,
    square_targets: Vec<u8>,
    tactical_maps: Vec<f32>,
    castling_targets: Vec<f32>,
    ep_targets: Vec<i64>,
    check_targets: Vec<f32>,
    term_targets: Vec<i64>,
    legal_masks_packed: Vec<u8>,
    soft_q_actions: Vec<i64>,
    soft_q_win_probs: Vec<f32>,
    soft_q_mask: Vec<bool>,
    off_pv_actions: Vec<i64>,
    off_pv_len: i64,
    off_eval_cp: i32,
    off_is_mate: bool,
    has_offpv_eval: bool,
    cliff_delta_v: f32,
    cliff_mask: bool,
    delta_v: f32,
    off_square_targets: Vec<u8>,
    off_tactical_maps: Vec<f32>,
    off_castling_targets: Vec<f32>,
    off_ep_targets: Vec<i64>,
    off_check_targets: Vec<f32>,
    off_term_targets: Vec<i64>,
    off_legal_masks_packed: Vec<u8>,
}

/// Đọc cột theo TÊN (không theo vị trí), hỗ trợ:
///  - Golden Dataset v4 (chess_wm_builder gốc): pv_eval_cp / pv_is_mate / delta_v / offpv_rank (+ soft_q_*, cliff_delta_v từ golden-3)
///  - Schema v4.1 cũ: eval_cp / is_mate / cliff_delta_v / soft_q_*
struct BatchCols<'a> {
    fen: &'a StringArray,
    cp: I32Col<'a>,
    mate: &'a BooleanArray,
    pv: &'a StringArray,
    off: &'a StringArray,
    off_cp: I32Col<'a>,
    off_mate: &'a BooleanArray,
    has_off: Option<&'a BooleanArray>,
    cliff: Option<&'a Float32Array>,
    delta_v: Option<&'a Float32Array>,
    off_rank: Option<&'a UInt8Array>,
    sq_m: Option<&'a StringArray>,
    sq_w: Option<&'a StringArray>,
}

enum I32Col<'a> {
    I32(&'a Int32Array),
    I16(&'a Int16Array),
}

impl I32Col<'_> {
    fn value(&self, i: usize) -> i32 {
        match self {
            I32Col::I32(a) => a.value(i),
            I32Col::I16(a) => a.value(i) as i32,
        }
    }
}

impl<'a> BatchCols<'a> {
    fn new(b: &'a RecordBatch) -> Result<Self, String> {
        fn col<'a, T: 'static>(b: &'a RecordBatch, names: &[&str]) -> Option<&'a T> {
            names.iter().find_map(|n| b.column_by_name(n)).and_then(|c| c.as_any().downcast_ref::<T>())
        }
        fn need<'a, T: 'static>(b: &'a RecordBatch, names: &[&str]) -> Result<&'a T, String> {
            col::<T>(b, names).ok_or_else(|| format!("thiếu cột {names:?} (hoặc sai kiểu)"))
        }
        fn i32col<'a>(b: &'a RecordBatch, names: &[&str]) -> Result<I32Col<'a>, String> {
            if let Some(a) = col::<Int32Array>(b, names) {
                return Ok(I32Col::I32(a));
            }
            col::<Int16Array>(b, names).map(I32Col::I16).ok_or_else(|| format!("thiếu cột {names:?}"))
        }
        Ok(Self {
            fen: need(b, &["fen"])?,
            cp: i32col(b, &["pv_eval_cp", "eval_cp"])?,
            mate: need(b, &["pv_is_mate", "is_mate"])?,
            pv: need(b, &["pv_moves"])?,
            off: need(b, &["offpv_moves"])?,
            off_cp: i32col(b, &["offpv_eval_cp"])?,
            off_mate: need(b, &["offpv_is_mate"])?,
            has_off: col(b, &["has_offpv_eval"]),
            cliff: col(b, &["cliff_delta_v"]),
            delta_v: col(b, &["delta_v"]),
            off_rank: col(b, &["offpv_rank"]),
            sq_m: col(b, &["soft_q_moves"]),
            sq_w: col(b, &["soft_q_winp"]),
        })
    }

    fn row(&self, i: usize) -> RawRow {
        let delta_v = self.delta_v.map_or(-1.0, |a| a.value(i));
        // cliff = p(PV1) - p(PV2). Có cột thì dùng; không có thì chỉ biết chính xác khi biến phụ chính là PV2.
        let (cliff, known) = match (self.cliff, self.off_rank) {
            (Some(c), _) => (c.value(i), true),
            (None, Some(r)) if r.value(i) == 1 && delta_v >= 0.0 => (delta_v, true),
            _ => (0.0, false),
        };
        RawRow {
            fen: self.fen.value(i).to_string(),
            eval_cp: self.cp.value(i),
            is_mate: self.mate.value(i),
            pv_moves: self.pv.value(i).to_string(),
            offpv_moves: self.off.value(i).to_string(),
            offpv_eval_cp: self.off_cp.value(i),
            offpv_is_mate: self.off_mate.value(i),
            has_offpv_eval: self.has_off.map_or(true, |a| a.value(i)),
            cliff_delta_v: cliff,
            cliff_known: known,
            delta_v,
            soft_q_moves: self.sq_m.map_or(String::new(), |a| a.value(i).to_string()),
            soft_q_winp: self.sq_w.map_or(String::new(), |a| a.value(i).to_string()),
        }
    }
}

fn process_row(row: &RawRow, k: usize, k_off: usize, max_sq: usize) -> Option<SampleOut> {
    let root: Chess = row.fen.parse::<Fen>().ok()?.into_position(CastlingMode::Standard).ok()?;
    let pv_list: Vec<&str> = row.pv_moves.split_whitespace().collect();
    if pv_list.is_empty() {
        return None;
    }

    let kp1 = k + 1;
    let mut sq_all = vec![0.0f32; kp1 * 64 * 19];
    let mut rule_all = vec![0.0f32; kp1 * 16];
    let mut sq_tgt = vec![0u8; kp1 * 64];
    let mut tac_all = vec![0.0f32; kp1 * 64 * 4];
    let mut cas_all = vec![0.0f32; kp1 * 4];
    let mut ep_all = vec![8i64; kp1];
    let mut chk_all = vec![0.0f32; kp1];
    let mut term_all = vec![0i64; kp1];
    let mut leg_all = vec![0u8; kp1 * LEGAL_PACKED_BYTES];
    let mut pv_acts = vec![0i64; k];

    let mut cur = root.clone();
    let mut valid_pv_len = 0usize;
    for t in 0..=k {
        let enc = encode_board_v4(&cur);
        sq_all[t * 64 * 19..(t + 1) * 64 * 19].copy_from_slice(&enc.sq_feats);
        rule_all[t * 16..(t + 1) * 16].copy_from_slice(&enc.rule_feats);
        sq_tgt[t * 64..(t + 1) * 64].copy_from_slice(&enc.sq_target);
        tac_all[t * 64 * 4..(t + 1) * 64 * 4].copy_from_slice(&enc.tac_map);
        cas_all[t * 4..(t + 1) * 4].copy_from_slice(&enc.castling);
        ep_all[t] = enc.ep;
        chk_all[t] = enc.check;
        term_all[t] = enc.term;
        leg_all[t * LEGAL_PACKED_BYTES..(t + 1) * LEGAL_PACKED_BYTES].copy_from_slice(&enc.legal_packed);

        if t < k && t < pv_list.len() {
            let parsed = match pv_list[t].parse::<UciMove>() {
                Ok(u) => u,
                Err(_) => break,
            };
            let mv = match parsed.to_move(&cur) {
                Ok(m) if cur.is_legal(&m) => m,
                _ => break,
            };
            pv_acts[t] = uci_to_action_id(pv_list[t], cur.turn() == Color::Black)? as i64;
            cur.play_unchecked(&mv);
            valid_pv_len += 1;
        } else {
            break;
        }
    }
    if valid_pv_len == 0 {
        return None;
    }

    // Soft-Q root targets
    let mut sq_acts = vec![0i64; max_sq];
    let mut sq_winp = vec![0.0f32; max_sq];
    let mut sq_mask = vec![false; max_sq];
    let root_is_black = root.turn() == Color::Black;
    let mut cnt_sq = 0usize;
    for (u_str, w_str) in row.soft_q_moves.split_whitespace().zip(row.soft_q_winp.split_whitespace()) {
        if cnt_sq >= max_sq {
            break;
        }
        if let (Some(aid), Ok(wp)) = (uci_to_action_id(u_str, root_is_black), w_str.parse::<f32>()) {
            sq_acts[cnt_sq] = aid as i64;
            sq_winp[cnt_sq] = wp;
            sq_mask[cnt_sq] = true;
            cnt_sq += 1;
        }
    }
    if cnt_sq == 0 {
        sq_acts[0] = pv_acts[0];
        sq_winp[0] = 0.5;
        sq_mask[0] = true;
    }

    // Off-PV refutation rollout
    let off_list: Vec<&str> = row.offpv_moves.split_whitespace().collect();
    let mut off_acts = vec![0i64; k_off];
    let mut off_sq_tgt = vec![0u8; k_off * 64];
    let mut off_tac = vec![0.0f32; k_off * 64 * 4];
    let mut off_cas = vec![0.0f32; k_off * 4];
    let mut off_ep = vec![8i64; k_off];
    let mut off_chk = vec![0.0f32; k_off];
    let mut off_term = vec![0i64; k_off];
    let mut off_leg = vec![0u8; k_off * LEGAL_PACKED_BYTES];

    let mut b_off = root.clone();
    let mut valid_off_len = 0usize;
    for m in 0..k_off.min(off_list.len()) {
        let parsed = match off_list[m].parse::<UciMove>() {
            Ok(u) => u,
            Err(_) => break,
        };
        let mv = match parsed.to_move(&b_off) {
            Ok(mv) if b_off.is_legal(&mv) => mv,
            _ => break,
        };
        let aid = match uci_to_action_id(off_list[m], b_off.turn() == Color::Black) {
            Some(a) => a,
            None => break,
        };
        off_acts[m] = aid as i64;
        b_off.play_unchecked(&mv);
        let enc = encode_board_v4(&b_off);
        off_sq_tgt[m * 64..(m + 1) * 64].copy_from_slice(&enc.sq_target);
        off_tac[m * 64 * 4..(m + 1) * 64 * 4].copy_from_slice(&enc.tac_map);
        off_cas[m * 4..(m + 1) * 4].copy_from_slice(&enc.castling);
        off_ep[m] = enc.ep;
        off_chk[m] = enc.check;
        off_term[m] = enc.term;
        off_leg[m * LEGAL_PACKED_BYTES..(m + 1) * LEGAL_PACKED_BYTES].copy_from_slice(&enc.legal_packed);
        valid_off_len += 1;
    }

    let has_eval = row.has_offpv_eval && valid_off_len > 0;

    Some(SampleOut {
        sq_feats_all: sq_all,
        rule_feats_all: rule_all,
        pv_actions: pv_acts,
        pv_len: valid_pv_len as i64,
        eval_cp: row.eval_cp,
        is_mate: row.is_mate,
        square_targets: sq_tgt,
        tactical_maps: tac_all,
        castling_targets: cas_all,
        ep_targets: ep_all,
        check_targets: chk_all,
        term_targets: term_all,
        legal_masks_packed: leg_all,
        soft_q_actions: sq_acts,
        soft_q_win_probs: sq_winp,
        soft_q_mask: sq_mask,
        off_pv_actions: off_acts,
        off_pv_len: valid_off_len as i64,
        off_eval_cp: row.offpv_eval_cp,
        off_is_mate: row.offpv_is_mate,
        has_offpv_eval: has_eval,
        cliff_delta_v: row.cliff_delta_v,
        cliff_mask: has_eval && row.cliff_known,
        delta_v: row.delta_v,
        off_square_targets: off_sq_tgt,
        off_tactical_maps: off_tac,
        off_castling_targets: off_cas,
        off_ep_targets: off_ep,
        off_check_targets: off_chk,
        off_term_targets: off_term,
        off_legal_masks_packed: off_leg,
    })
}

#[pyfunction]
#[pyo3(signature = (path, row_group_idx, batch_size, rollout_k, offpv_k, max_soft_q, shuffle, seed, row_offset=0, row_count=0))]
#[allow(clippy::too_many_arguments)]
fn load_row_group_v4<'py>(
    py: Python<'py>,
    path: String,
    row_group_idx: usize,
    batch_size: usize,
    rollout_k: usize,
    offpv_k: usize,
    max_soft_q: usize,
    shuffle: bool,
    seed: u64,
    row_offset: usize,
    row_count: usize,
) -> PyResult<Bound<'py, PyList>> {
    // Release GIL during heavy Parquet I/O + parallel Rayon board encoding
    let samples: Vec<SampleOut> = py.allow_threads(|| -> Result<Vec<SampleOut>, String> {
        let file = StdFile::open(&path).map_err(|e| e.to_string())?;
        let builder = ParquetRecordBatchReaderBuilder::try_new(file)
            .map_err(|e| e.to_string())?
            .with_row_groups(vec![row_group_idx]);
        let reader = builder.build().map_err(|e| e.to_string())?;

        let mut rows: Vec<RawRow> = Vec::new();
        for batch_res in reader {
            let batch = batch_res.map_err(|e| e.to_string())?;
            let cols = BatchCols::new(&batch).map_err(|e| format!("{path}: {e}"))?;
            for i in 0..batch.num_rows() {
                rows.push(cols.row(i));
            }
        }

        if shuffle {
            let mut rng = SmallRng::seed_from_u64(seed);
            rows.shuffle(&mut rng);
        }
        // Chỉ mã hóa một lát [row_offset, row_offset + row_count) để giới hạn RAM mỗi lần gọi
        let start = row_offset.min(rows.len());
        let end = if row_count == 0 { rows.len() } else { (start + row_count).min(rows.len()) };
        let rows = &rows[start..end];

        let encoded: Vec<SampleOut> = rows
            .par_iter()
            .filter_map(|r| process_row(r, rollout_k, offpv_k, max_soft_q))
            .collect();
        Ok(encoded)
    }).map_err(PyRuntimeError::new_err)?;

    let out_list = PyList::empty_bound(py);
    let kp1 = rollout_k + 1;

    for chunk in samples.chunks_exact(batch_size) {
        let b = chunk.len();
        let d = PyDict::new_bound(py);

        let sq_all: Vec<f32> = chunk.iter().flat_map(|s| s.sq_feats_all.iter().copied()).collect();
        d.set_item("sq_feats_all", Array4::from_shape_vec((b, kp1, 64, 19), sq_all).unwrap().into_pyarray_bound(py))?;

        let rule_all: Vec<f32> = chunk.iter().flat_map(|s| s.rule_feats_all.iter().copied()).collect();
        d.set_item("rule_feats_all", Array3::from_shape_vec((b, kp1, 16), rule_all).unwrap().into_pyarray_bound(py))?;

        let pv_acts: Vec<i64> = chunk.iter().flat_map(|s| s.pv_actions.iter().copied()).collect();
        d.set_item("pv_actions", Array2::from_shape_vec((b, rollout_k), pv_acts).unwrap().into_pyarray_bound(py))?;

        d.set_item("pv_len", Array1::from_vec(chunk.iter().map(|s| s.pv_len).collect()).into_pyarray_bound(py))?;
        d.set_item("eval_cp", Array1::from_vec(chunk.iter().map(|s| s.eval_cp).collect()).into_pyarray_bound(py))?;
        d.set_item("is_mate", Array1::from_vec(chunk.iter().map(|s| s.is_mate).collect()).into_pyarray_bound(py))?;

        let sq_tgt: Vec<u8> = chunk.iter().flat_map(|s| s.square_targets.iter().copied()).collect();
        d.set_item("square_targets", Array3::from_shape_vec((b, kp1, 64), sq_tgt).unwrap().into_pyarray_bound(py))?;

        let tac_all: Vec<f32> = chunk.iter().flat_map(|s| s.tactical_maps.iter().copied()).collect();
        d.set_item("tactical_maps", Array4::from_shape_vec((b, kp1, 64, 4), tac_all).unwrap().into_pyarray_bound(py))?;

        let cas_all: Vec<f32> = chunk.iter().flat_map(|s| s.castling_targets.iter().copied()).collect();
        d.set_item("castling_targets", Array3::from_shape_vec((b, kp1, 4), cas_all).unwrap().into_pyarray_bound(py))?;

        let ep_all: Vec<i64> = chunk.iter().flat_map(|s| s.ep_targets.iter().copied()).collect();
        d.set_item("ep_targets", Array2::from_shape_vec((b, kp1), ep_all).unwrap().into_pyarray_bound(py))?;

        let chk_all: Vec<f32> = chunk.iter().flat_map(|s| s.check_targets.iter().copied()).collect();
        d.set_item("check_targets", Array2::from_shape_vec((b, kp1), chk_all).unwrap().into_pyarray_bound(py))?;

        let term_all: Vec<i64> = chunk.iter().flat_map(|s| s.term_targets.iter().copied()).collect();
        d.set_item("term_targets", Array2::from_shape_vec((b, kp1), term_all).unwrap().into_pyarray_bound(py))?;

        let leg_all: Vec<u8> = chunk.iter().flat_map(|s| s.legal_masks_packed.iter().copied()).collect();
        d.set_item("legal_masks_packed", Array3::from_shape_vec((b, kp1, LEGAL_PACKED_BYTES), leg_all).unwrap().into_pyarray_bound(py))?;

        let sq_a: Vec<i64> = chunk.iter().flat_map(|s| s.soft_q_actions.iter().copied()).collect();
        d.set_item("soft_q_actions", Array2::from_shape_vec((b, max_soft_q), sq_a).unwrap().into_pyarray_bound(py))?;

        let sq_w: Vec<f32> = chunk.iter().flat_map(|s| s.soft_q_win_probs.iter().copied()).collect();
        d.set_item("soft_q_win_probs", Array2::from_shape_vec((b, max_soft_q), sq_w).unwrap().into_pyarray_bound(py))?;

        let sq_m: Vec<bool> = chunk.iter().flat_map(|s| s.soft_q_mask.iter().copied()).collect();
        d.set_item("soft_q_mask", Array2::from_shape_vec((b, max_soft_q), sq_m).unwrap().into_pyarray_bound(py))?;

        let off_a: Vec<i64> = chunk.iter().flat_map(|s| s.off_pv_actions.iter().copied()).collect();
        d.set_item("off_pv_actions", Array2::from_shape_vec((b, offpv_k), off_a).unwrap().into_pyarray_bound(py))?;

        d.set_item("off_pv_len", Array1::from_vec(chunk.iter().map(|s| s.off_pv_len).collect()).into_pyarray_bound(py))?;
        d.set_item("off_eval_cp", Array1::from_vec(chunk.iter().map(|s| s.off_eval_cp).collect()).into_pyarray_bound(py))?;
        d.set_item("off_is_mate", Array1::from_vec(chunk.iter().map(|s| s.off_is_mate).collect()).into_pyarray_bound(py))?;
        d.set_item("has_offpv_eval", Array1::from_vec(chunk.iter().map(|s| s.has_offpv_eval).collect()).into_pyarray_bound(py))?;
        d.set_item("cliff_delta_v", Array1::from_vec(chunk.iter().map(|s| s.cliff_delta_v).collect()).into_pyarray_bound(py))?;
        d.set_item("cliff_mask", Array1::from_vec(chunk.iter().map(|s| s.cliff_mask).collect()).into_pyarray_bound(py))?;
        d.set_item("delta_v", Array1::from_vec(chunk.iter().map(|s| s.delta_v).collect()).into_pyarray_bound(py))?;

        let off_sq: Vec<u8> = chunk.iter().flat_map(|s| s.off_square_targets.iter().copied()).collect();
        d.set_item("off_square_targets", Array3::from_shape_vec((b, offpv_k, 64), off_sq).unwrap().into_pyarray_bound(py))?;

        let off_tac: Vec<f32> = chunk.iter().flat_map(|s| s.off_tactical_maps.iter().copied()).collect();
        d.set_item("off_tactical_maps", Array4::from_shape_vec((b, offpv_k, 64, 4), off_tac).unwrap().into_pyarray_bound(py))?;

        let off_cas: Vec<f32> = chunk.iter().flat_map(|s| s.off_castling_targets.iter().copied()).collect();
        d.set_item("off_castling_targets", Array3::from_shape_vec((b, offpv_k, 4), off_cas).unwrap().into_pyarray_bound(py))?;

        let off_ep: Vec<i64> = chunk.iter().flat_map(|s| s.off_ep_targets.iter().copied()).collect();
        d.set_item("off_ep_targets", Array2::from_shape_vec((b, offpv_k), off_ep).unwrap().into_pyarray_bound(py))?;

        let off_chk: Vec<f32> = chunk.iter().flat_map(|s| s.off_check_targets.iter().copied()).collect();
        d.set_item("off_check_targets", Array2::from_shape_vec((b, offpv_k), off_chk).unwrap().into_pyarray_bound(py))?;

        let off_term: Vec<i64> = chunk.iter().flat_map(|s| s.off_term_targets.iter().copied()).collect();
        d.set_item("off_term_targets", Array2::from_shape_vec((b, offpv_k), off_term).unwrap().into_pyarray_bound(py))?;

        let off_leg: Vec<u8> = chunk.iter().flat_map(|s| s.off_legal_masks_packed.iter().copied()).collect();
        d.set_item("off_legal_masks_packed", Array3::from_shape_vec((b, offpv_k, LEGAL_PACKED_BYTES), off_leg).unwrap().into_pyarray_bound(py))?;

        out_list.append(d)?;
    }

    Ok(out_list)
}

#[pymodule]
fn chess_wm_loader(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(load_row_group_v4, m)?)?;
    m.add_function(wrap_pyfunction!(compare::load_compare, m)?)?;
    m.add_class::<search::PuctPool>()?;
    Ok(())
}
