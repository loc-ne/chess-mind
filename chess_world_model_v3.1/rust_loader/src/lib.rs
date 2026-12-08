mod action_space;
mod features;

use action_space::{move_to_action_id, LEGAL_MASK_BYTES};
use features::{extract_snapshot, BoardSnapshot};
use numpy::{IntoPyArray, PyArray1, PyArray2, PyArray3, PyArray4, PyReadonlyArray1};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyDict;
use rayon::prelude::*;
use shakmaty::{fen::Fen, uci::UciMove, CastlingMode, Chess, Color, Position};

struct SampleResult {
    snaps: Vec<BoardSnapshot>,
    pv_actions: Vec<i64>,
    canon_eval_cp: f32,
    canon_is_mate: u8,
    off_action: i64,
    off_snap: BoardSnapshot,
}

#[inline]
fn splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9e3779b97f4a7c15);
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d049bb133111eb);
    x ^ (x >> 31)
}

fn process_single_row(
    fen_str: &str,
    moves_str: &str,
    eval_cp: f32,
    is_mate: u8,
    rollout_k: usize,
    row_seed: u64,
) -> Result<SampleResult, String> {
    let fen: Fen = fen_str.parse().map_err(|e| format!("FEN parse error: {e}"))?;
    let mut pos: Chess = fen
        .into_position(CastlingMode::Standard)
        .map_err(|e| format!("Illegal FEN: {e}"))?;

    let is_black_root = pos.turn() == Color::Black;
    let canon_eval_cp = if is_black_root { -eval_cp } else { eval_cp };

    let moves_uci: Vec<&str> = moves_str.split_whitespace().collect();
    if moves_uci.len() < rollout_k {
        return Err(format!("Expected at least {rollout_k} moves, got {}", moves_uci.len()));
    }

    let mut snaps = Vec::with_capacity(rollout_k + 1);
    snaps.push(extract_snapshot(&pos));

    // Off-PV counterfactual move from root
    let pv0_uci: UciMove = moves_uci[0].parse().map_err(|e| format!("UCI err: {e}"))?;
    let pv0_mv = pv0_uci.to_move(&pos).map_err(|e| format!("Illegal pv0: {e}"))?;

    let legals = pos.legal_moves();
    let non_pv: Vec<_> = legals.iter().filter(|m| **m != pv0_mv).cloned().collect();
    let chosen_off = if !non_pv.is_empty() {
        let idx = (splitmix64(row_seed) as usize) % non_pv.len();
        non_pv[idx].clone()
    } else {
        pv0_mv.clone()
    };
    let off_action = move_to_action_id(&chosen_off, is_black_root) as i64;
    let mut off_pos = pos.clone();
    off_pos.play_unchecked(&chosen_off);
    let off_snap = extract_snapshot(&off_pos);

    // Unroll K PV moves
    let mut pv_actions = Vec::with_capacity(rollout_k);
    for t in 0..rollout_k {
        let uci: UciMove = moves_uci[t].parse().map_err(|e| format!("UCI err at t={t}: {e}"))?;
        let mv = uci.to_move(&pos).map_err(|e| format!("Illegal move at t={t}: {e}"))?;
        let is_black = pos.turn() == Color::Black;
        pv_actions.push(move_to_action_id(&mv, is_black) as i64);
        pos.play_unchecked(&mv);
        snaps.push(extract_snapshot(&pos));
    }

    Ok(SampleResult {
        snaps,
        pv_actions,
        canon_eval_cp,
        canon_is_mate: if is_mate != 0 { 1 } else { 0 },
        off_action,
        off_snap,
    })
}

#[pyfunction]
fn process_batch<'py>(
    py: Python<'py>,
    fens: Vec<String>,
    moves_list: Vec<String>,
    eval_cps: PyReadonlyArray1<'py, f32>,
    is_mates: PyReadonlyArray1<'py, u8>,
    rollout_k: usize,
    seed: u64,
) -> PyResult<Bound<'py, PyDict>> {
    let b_size = fens.len();
    let cp_slice = eval_cps.as_slice()?;
    let mate_slice = is_mates.as_slice()?;

    let results: Result<Vec<SampleResult>, String> = py.allow_threads(|| {
        (0..b_size)
            .into_par_iter()
            .map(|b| {
                process_single_row(
                    &fens[b],
                    &moves_list[b],
                    cp_slice[b],
                    mate_slice[b],
                    rollout_k,
                    seed.wrapping_add(b as u64),
                )
            })
            .collect()
    });
    let results = results.map_err(PyValueError::new_err)?;

    let k1 = rollout_k + 1;
    let mut sq_feats_all = vec![0.0f32; b_size * k1 * 64 * 18];
    let mut rule_feats_all = vec![0.0f32; b_size * k1 * 16];
    let mut sq_targets = vec![0u8; b_size * k1 * 64];
    let mut tac_maps = vec![0.0f32; b_size * k1 * 64 * 4];
    let mut castling_t = vec![0.0f32; b_size * k1 * 4];
    let mut ep_t = vec![0i64; b_size * k1];
    let mut check_t = vec![0.0f32; b_size * k1];
    let mut term_t = vec![0i64; b_size * k1];
    let mut legal_packed = vec![0u8; b_size * k1 * LEGAL_MASK_BYTES];
    let mut pv_actions = vec![0i64; b_size * rollout_k];
    let mut canon_eval_cp = vec![0.0f32; b_size];
    let mut canon_is_mate = vec![0u8; b_size];

    let mut off_action = vec![0i64; b_size];
    let mut off_sq_target = vec![0u8; b_size * 64];
    let mut off_tac_map = vec![0.0f32; b_size * 64 * 4];
    let mut off_castling = vec![0.0f32; b_size * 4];
    let mut off_ep = vec![0i64; b_size];
    let mut off_check = vec![0.0f32; b_size];
    let mut off_term = vec![0i64; b_size];
    let mut off_legal = vec![0u8; b_size * LEGAL_MASK_BYTES];

    for (b, res) in results.into_iter().enumerate() {
        canon_eval_cp[b] = res.canon_eval_cp;
        canon_is_mate[b] = res.canon_is_mate;
        off_action[b] = res.off_action;

        pv_actions[b * rollout_k..(b + 1) * rollout_k].copy_from_slice(&res.pv_actions);

        for (t, snap) in res.snaps.into_iter().enumerate() {
            let bt = b * k1 + t;
            sq_feats_all[bt * 64 * 18..(bt + 1) * 64 * 18].copy_from_slice(&snap.sq_feats);
            rule_feats_all[bt * 16..(bt + 1) * 16].copy_from_slice(&snap.rule_feats);
            sq_targets[bt * 64..(bt + 1) * 64].copy_from_slice(&snap.sq_target);
            tac_maps[bt * 64 * 4..(bt + 1) * 64 * 4].copy_from_slice(&snap.tac_map);
            castling_t[bt * 4..(bt + 1) * 4].copy_from_slice(&snap.castling);
            ep_t[bt] = snap.ep;
            check_t[bt] = snap.check;
            term_t[bt] = snap.term;
            legal_packed[bt * LEGAL_MASK_BYTES..(bt + 1) * LEGAL_MASK_BYTES]
                .copy_from_slice(&snap.legal_packed);
        }

        off_sq_target[b * 64..(b + 1) * 64].copy_from_slice(&res.off_snap.sq_target);
        off_tac_map[b * 64 * 4..(b + 1) * 64 * 4].copy_from_slice(&res.off_snap.tac_map);
        off_castling[b * 4..(b + 1) * 4].copy_from_slice(&res.off_snap.castling);
        off_ep[b] = res.off_snap.ep;
        off_check[b] = res.off_snap.check;
        off_term[b] = res.off_snap.term;
        off_legal[b * LEGAL_MASK_BYTES..(b + 1) * LEGAL_MASK_BYTES]
            .copy_from_slice(&res.off_snap.legal_packed);
    }

    let dict = PyDict::new_bound(py);
    dict.set_item("sq_feats_all", PyArray4::from_vec_bound(py, sq_feats_all).reshape([b_size, k1, 64, 18])?)?;
    dict.set_item("rule_feats_all", PyArray3::from_vec_bound(py, rule_feats_all).reshape([b_size, k1, 16])?)?;
    dict.set_item("pv_actions", PyArray2::from_vec_bound(py, pv_actions).reshape([b_size, rollout_k])?)?;
    dict.set_item("eval_cp", PyArray1::from_vec_bound(py, canon_eval_cp))?;
    dict.set_item("is_mate", PyArray1::from_vec_bound(py, canon_is_mate))?;
    dict.set_item("square_targets", PyArray3::from_vec_bound(py, sq_targets).reshape([b_size, k1, 64])?)?;
    dict.set_item("tactical_maps", PyArray4::from_vec_bound(py, tac_maps).reshape([b_size, k1, 64, 4])?)?;
    dict.set_item("castling_targets", PyArray3::from_vec_bound(py, castling_t).reshape([b_size, k1, 4])?)?;
    dict.set_item("ep_targets", PyArray2::from_vec_bound(py, ep_t).reshape([b_size, k1])?)?;
    dict.set_item("check_targets", PyArray2::from_vec_bound(py, check_t).reshape([b_size, k1])?)?;
    dict.set_item("term_targets", PyArray2::from_vec_bound(py, term_t).reshape([b_size, k1])?)?;
    dict.set_item("legal_masks_packed", PyArray3::from_vec_bound(py, legal_packed).reshape([b_size, k1, LEGAL_MASK_BYTES])?)?;

    dict.set_item("off_pv_action", PyArray1::from_vec_bound(py, off_action))?;
    dict.set_item("off_square_target", PyArray2::from_vec_bound(py, off_sq_target).reshape([b_size, 64])?)?;
    dict.set_item("off_tactical_map", PyArray3::from_vec_bound(py, off_tac_map).reshape([b_size, 64, 4])?)?;
    dict.set_item("off_castling_target", PyArray2::from_vec_bound(py, off_castling).reshape([b_size, 4])?)?;
    dict.set_item("off_ep_target", PyArray1::from_vec_bound(py, off_ep))?;
    dict.set_item("off_check_target", PyArray1::from_vec_bound(py, off_check))?;
    dict.set_item("off_term_target", PyArray1::from_vec_bound(py, off_term))?;
    dict.set_item("off_legal_mask_packed", PyArray2::from_vec_bound(py, off_legal).reshape([b_size, LEGAL_MASK_BYTES])?)?;

    Ok(dict)
}

#[pymodule]
fn chess_wm_loader(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(process_batch, m)?)?;
    Ok(())
}
