//! G4 — dữ liệu "so nước": từ một thế gốc có MultiPV, dựng bàn cờ THẬT sau từng nước ứng viên để train value so các nước với nhau.
//!
//! Mỗi hàng parquet cho M = 1 + K + 2 ô: [gốc, K thế sau nước của MultiPV, một thế sâu trên PV1, một thế sâu trên biến phản đòn].
//! Bàn cờ ở dạng gọn (lớp quân), Python dựng kênh trên GPU (chess_wm/features.py).

use crate::search::{compact, Compact};
use crate::{uci_to_action_id, BatchCols, RawRow};
use numpy::ndarray::{Array1, Array2, Array3};
use numpy::IntoPyArray;
use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;
use pyo3::exceptions::PyRuntimeError;
use pyo3::prelude::*;
use pyo3::types::PyDict;
use rand::rngs::SmallRng;
use rand::seq::SliceRandom;
use rand::{Rng, SeedableRng};
use rayon::prelude::*;
use shakmaty::fen::Fen;
use shakmaty::uci::UciMove;
use shakmaty::{CastlingMode, Chess, Color, Position};
use std::fs::File;

const WIN_PROB_K: f32 = 0.00368208;

struct Slot {
    b: Compact,
    cp: f32, // góc nhìn bên đi tại thế này
    mate: bool,
    act: i32, // nước kế tiếp của biến (nhãn policy), -1 = không có
}

struct Row {
    slots: Vec<Option<Slot>>,
    sib_act: Vec<i32>, // action id ở gốc, -1 = trống
    sib_p: Vec<f32>,   // xác suất thắng của bên đi ở gốc sau nước đó
}

fn play(pos: &mut Chess, uci: &str) -> Option<i32> {
    let m = uci.parse::<UciMove>().ok()?.to_move(pos).ok()?;
    if !pos.is_legal(&m) {
        return None;
    }
    let a = uci_to_action_id(uci, pos.turn() == Color::Black)? as i32;
    pos.play_unchecked(&m);
    Some(a)
}

/// Thế còn tiếp diễn (search chấm thế kết thúc bằng luật nên không cần dạy).
fn live(pos: &Chess) -> bool {
    !pos.is_insufficient_material() && !pos.legal_moves().is_empty()
}

fn next_action(pos: &Chess, line: &[&str], i: usize) -> i32 {
    line.get(i).and_then(|u| play(&mut pos.clone(), u)).unwrap_or(-1)
}

/// Thế sau t nước của biến, với t ngẫu nhiên trong [lo, số nước đi được].
fn deep(root: &Chess, line: &[&str], lo: usize, max: usize, cp0: f32, mate: bool, rng: &mut SmallRng) -> Option<Slot> {
    let mut seq = Vec::new();
    let mut pos = root.clone();
    for (i, u) in line.iter().take(max).enumerate() {
        play(&mut pos, u)?;
        if !live(&pos) {
            break;
        }
        if i + 1 >= lo {
            seq.push((i + 1, pos.clone()));
        }
    }
    let (t, p) = seq.choose(rng)?.clone();
    let s = if t % 2 == 0 { 1.0 } else { -1.0 };
    Some(Slot { b: compact(&p), cp: s * cp0, mate, act: next_action(&p, line, t) })
}

fn row(r: &RawRow, k: usize, seed: u64) -> Option<Row> {
    let mut rng = SmallRng::seed_from_u64(seed);
    let root: Chess = r.fen.parse::<Fen>().ok()?.into_position(CastlingMode::Standard).ok()?;
    let pv: Vec<&str> = r.pv_moves.split_whitespace().collect();
    let off: Vec<&str> = r.offpv_moves.split_whitespace().collect();
    if !live(&root) || pv.is_empty() {
        return None;
    }
    let mut out = Row { slots: Vec::with_capacity(k + 3), sib_act: vec![-1; k], sib_p: vec![0.0; k] };
    out.slots.push(Some(Slot { b: compact(&root), cp: r.eval_cp as f32, mate: r.is_mate, act: next_action(&root, &pv, 0) }));
    let mut cands: Vec<(&str, f32)> =
        r.soft_q_moves.split_whitespace().zip(r.soft_q_winp.split_whitespace()).filter_map(|(m, w)| Some((m, w.parse().ok()?))).collect();
    if cands.len() > k {
        // Giữ nước tốt nhất, bốc ngẫu nhiên phần còn lại
        cands.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap());
        cands[1..].shuffle(&mut rng);
        cands.truncate(k);
    }
    for i in 0..k {
        let mut slot = None;
        if let Some(&(m, p)) = cands.get(i) {
            let mut pos = root.clone();
            if let Some(a) = play(&mut pos, m) {
                out.sib_act[i] = a;
                out.sib_p[i] = p;
                if live(&pos) {
                    let q = (1.0 - p).clamp(0.0005, 0.9995); // đối thủ tới lượt
                    let act = if pv[0] == m {
                        next_action(&pos, &pv, 1)
                    } else if off.first() == Some(&m) {
                        next_action(&pos, &off, 1)
                    } else {
                        -1
                    };
                    slot = Some(Slot { b: compact(&pos), cp: (q / (1.0 - q)).ln() / WIN_PROB_K, mate: p >= 0.9995 || p <= 0.0005, act });
                }
            }
        }
        out.slots.push(slot);
    }
    out.slots.push(deep(&root, &pv, 2, 6, r.eval_cp as f32, r.is_mate, &mut rng));
    out.slots.push(if r.has_offpv_eval { deep(&root, &off, 2, 6, r.offpv_eval_cp as f32, r.offpv_is_mate, &mut rng) } else { None });
    Some(out)
}

/// Cả row group, xáo theo seed. board (R, M, 64), ..., mask (R, M); sib_act, sib_p (R, K).
#[pyfunction]
#[pyo3(signature = (path, row_group_idx, k, seed, max_rows=0))]
pub fn load_compare<'py>(py: Python<'py>, path: String, row_group_idx: usize, k: usize, seed: u64, max_rows: usize) -> PyResult<Bound<'py, PyDict>> {
    let rows: Vec<Row> = py
        .allow_threads(|| -> Result<Vec<Row>, String> {
            let file = File::open(&path).map_err(|e| e.to_string())?;
            let reader = ParquetRecordBatchReaderBuilder::try_new(file)
                .map_err(|e| e.to_string())?
                .with_row_groups(vec![row_group_idx])
                .build()
                .map_err(|e| e.to_string())?;
            let mut raw: Vec<RawRow> = Vec::new();
            for b in reader {
                let b = b.map_err(|e| e.to_string())?;
                let cols = BatchCols::new(&b).map_err(|e| format!("{path}: {e}"))?;
                (0..b.num_rows()).for_each(|i| raw.push(cols.row(i)));
            }
            let mut rng = SmallRng::seed_from_u64(seed);
            raw.shuffle(&mut rng);
            if max_rows > 0 {
                raw.truncate(max_rows);
            }
            let s0: u64 = rng.gen();
            Ok(raw.par_iter().enumerate().filter_map(|(i, r)| row(r, k, s0.wrapping_add(i as u64))).collect())
        })
        .map_err(PyRuntimeError::new_err)?;
    let (n, m) = (rows.len(), k + 3);
    let mut board = Array3::<u8>::zeros((n, m, 64));
    let mut castling = Array3::<u8>::zeros((n, m, 4));
    let mut ep = Array2::<u8>::from_elem((n, m), 8);
    let mut check = Array2::<u8>::zeros((n, m));
    let mut mask = Array2::<u8>::zeros((n, m));
    let mut cp = Array2::<f32>::zeros((n, m));
    let mut mate = Array2::<u8>::zeros((n, m));
    let mut act = Array2::<i32>::from_elem((n, m), -1);
    let mut sib_act = Array2::<i32>::from_elem((n, k), -1);
    let mut sib_p = Array2::<f32>::zeros((n, k));
    let mut count = Array1::<i64>::zeros(n);
    for (i, r) in rows.iter().enumerate() {
        for (j, s) in r.slots.iter().enumerate() {
            if let Some(s) = s {
                (0..64).for_each(|x| board[[i, j, x]] = s.b.board[x]);
                (0..4).for_each(|x| castling[[i, j, x]] = s.b.castling[x]);
                ep[[i, j]] = s.b.ep;
                check[[i, j]] = s.b.check;
                mask[[i, j]] = 1;
                cp[[i, j]] = s.cp;
                mate[[i, j]] = s.mate as u8;
                act[[i, j]] = s.act;
                count[i] += 1;
            }
        }
        for j in 0..k {
            sib_act[[i, j]] = r.sib_act[j];
            sib_p[[i, j]] = r.sib_p[j];
        }
    }
    let d = PyDict::new_bound(py);
    d.set_item("board", board.into_pyarray_bound(py))?;
    d.set_item("castling", castling.into_pyarray_bound(py))?;
    d.set_item("ep", ep.into_pyarray_bound(py))?;
    d.set_item("check", check.into_pyarray_bound(py))?;
    d.set_item("mask", mask.into_pyarray_bound(py))?;
    d.set_item("cp", cp.into_pyarray_bound(py))?;
    d.set_item("mate", mate.into_pyarray_bound(py))?;
    d.set_item("act", act.into_pyarray_bound(py))?;
    d.set_item("sib_act", sib_act.into_pyarray_bound(py))?;
    d.set_item("sib_p", sib_p.into_pyarray_bound(py))?;
    d.set_item("count", count.into_pyarray_bound(py))?;
    Ok(d)
}
