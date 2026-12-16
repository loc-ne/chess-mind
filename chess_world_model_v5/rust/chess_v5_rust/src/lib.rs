//! Rust backend for Chess Mind V5 (Attack Graph, SEE, Concepts, Step, Syzygy, Minimal Pairs).

use numpy::ndarray::{Array1, Array2, Array3};
use numpy::{IntoPyArray, PyReadonlyArray1, PyReadonlyArray2, PyReadonlyArray3};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyDict;
use rayon::prelude::*;
use shakmaty::{Chess, Position};
use shakmaty_syzygy::Tablebase;

pub mod action;
pub mod attack;
pub mod concepts;
pub mod minimal_pairs;
pub mod search;
pub mod see;
pub mod step;
pub mod syzygy_gen;

use crate::action::board_to_chess;
use crate::attack::compute_attack_bitmasks;
use crate::concepts::compute_concepts;
use crate::minimal_pairs::mutate_one;
use crate::see::fill_legal_move_feats;
use crate::step::step_one;
use crate::syzygy_gen::probe_one;

#[pyfunction]
fn extract_attack_bitmasks<'py>(
    py: Python<'py>,
    boards: PyReadonlyArray2<'_, u8>,
    flags: PyReadonlyArray1<'_, u8>,
    ep: PyReadonlyArray1<'_, u8>,
) -> PyResult<Bound<'py, numpy::PyArray3<i64>>> {
    let b = boards.as_array();
    let f = flags.as_array();
    let e = ep.as_array();
    let n = b.shape()[0];
    if b.shape()[1] != 64 || f.len() != n || e.len() != n {
        return Err(PyValueError::new_err("invalid input shapes"));
    }
    let b_slice = b.as_slice().ok_or_else(|| PyValueError::new_err("boards must be contiguous"))?;
    let f_slice = f.as_slice().ok_or_else(|| PyValueError::new_err("flags must be contiguous"))?;
    let e_slice = e.as_slice().ok_or_else(|| PyValueError::new_err("ep must be contiguous"))?;

    let mut out = vec![0i64; n * 7 * 64];
    py.allow_threads(|| {
        out.par_chunks_mut(7 * 64).enumerate().for_each(|(i, dst)| {
            if let Some(pos) = board_to_chess(&b_slice[i * 64..(i + 1) * 64], f_slice[i], e_slice[i]) {
                let atk = compute_attack_bitmasks(&pos);
                for c in 0..7 {
                    for s in 0..64 {
                        dst[c * 64 + s] = atk[c][s] as i64;
                    }
                }
            }
        });
    });
    let arr = Array3::from_shape_vec((n, 7, 64), out).map_err(|err| PyValueError::new_err(err.to_string()))?;
    Ok(arr.into_pyarray_bound(py))
}

#[pyfunction]
#[pyo3(signature = (boards, flags, ep, max_moves=256))]
fn extract_legal_move_feats<'py>(
    py: Python<'py>,
    boards: PyReadonlyArray2<'_, u8>,
    flags: PyReadonlyArray1<'_, u8>,
    ep: PyReadonlyArray1<'_, u8>,
    max_moves: usize,
) -> PyResult<Bound<'py, PyDict>> {
    let b = boards.as_array();
    let f = flags.as_array();
    let e = ep.as_array();
    let n = b.shape()[0];
    if b.shape()[1] != 64 || f.len() != n || e.len() != n {
        return Err(PyValueError::new_err("invalid input shapes"));
    }
    let b_slice = b.as_slice().ok_or_else(|| PyValueError::new_err("boards must be contiguous"))?;
    let f_slice = f.as_slice().ok_or_else(|| PyValueError::new_err("flags must be contiguous"))?;
    let e_slice = e.as_slice().ok_or_else(|| PyValueError::new_err("ep must be contiguous"))?;

    // First pass: find actual max legal moves in batch (capped at max_moves) or compute per-row
    let row_counts: Vec<usize> = py.allow_threads(|| {
        (0..n)
            .into_par_iter()
            .map(|i| {
                board_to_chess(&b_slice[i * 64..(i + 1) * 64], f_slice[i], e_slice[i])
                    .map(|p| p.legal_moves().len())
                    .unwrap_or(0)
            })
            .collect()
    });
    let m = row_counts.into_iter().max().unwrap_or(1).clamp(1, max_moves);

    let mut aids = vec![0i64; n * m];
    let mut srcs = vec![0i64; n * m];
    let mut dsts = vec![0i64; n * m];
    let mut mask = vec![false; n * m];
    let mut feats = vec![0.0f32; n * m * 31];

    py.allow_threads(|| {
        aids.par_chunks_mut(m)
            .zip(srcs.par_chunks_mut(m))
            .zip(dsts.par_chunks_mut(m))
            .zip(mask.par_chunks_mut(m))
            .zip(feats.par_chunks_mut(m * 31))
            .enumerate()
            .for_each(|(i, ((((a_row, s_row), d_row), m_row), f_row))| {
                if let Some(pos) = board_to_chess(&b_slice[i * 64..(i + 1) * 64], f_slice[i], e_slice[i]) {
                    fill_legal_move_feats(&pos, m, a_row, s_row, d_row, m_row, f_row);
                }
            });
    });

    let d = PyDict::new_bound(py);
    d.set_item("move_aid", Array2::from_shape_vec((n, m), aids).unwrap().into_pyarray_bound(py))?;
    d.set_item("move_src", Array2::from_shape_vec((n, m), srcs).unwrap().into_pyarray_bound(py))?;
    d.set_item("move_dst", Array2::from_shape_vec((n, m), dsts).unwrap().into_pyarray_bound(py))?;
    d.set_item("move_mask", Array2::from_shape_vec((n, m), mask).unwrap().into_pyarray_bound(py))?;
    d.set_item("move_feats", Array3::from_shape_vec((n, m, 31), feats).unwrap().into_pyarray_bound(py))?;
    Ok(d)
}

#[pyfunction]
fn extract_concepts<'py>(
    py: Python<'py>,
    boards: PyReadonlyArray2<'_, u8>,
    flags: PyReadonlyArray1<'_, u8>,
    ep: PyReadonlyArray1<'_, u8>,
) -> PyResult<Bound<'py, PyDict>> {
    let b = boards.as_array();
    let f = flags.as_array();
    let e = ep.as_array();
    let n = b.shape()[0];
    if b.shape()[1] != 64 || f.len() != n || e.len() != n {
        return Err(PyValueError::new_err("invalid input shapes"));
    }
    let b_slice = b.as_slice().ok_or_else(|| PyValueError::new_err("boards must be contiguous"))?;
    let f_slice = f.as_slice().ok_or_else(|| PyValueError::new_err("flags must be contiguous"))?;
    let e_slice = e.as_slice().ok_or_else(|| PyValueError::new_err("ep must be contiguous"))?;

    let mut glob = vec![0.0f32; n * 16];
    let mut spat = vec![0.0f32; n * 64 * 6];
    py.allow_threads(|| {
        glob.par_chunks_mut(16)
            .zip(spat.par_chunks_mut(64 * 6))
            .enumerate()
            .for_each(|(i, (g_row, s_row))| {
                if let Some(pos) = board_to_chess(&b_slice[i * 64..(i + 1) * 64], f_slice[i], e_slice[i]) {
                    let (cg, cs) = compute_concepts(&pos);
                    g_row.copy_from_slice(&cg);
                    s_row.copy_from_slice(&cs);
                }
            });
    });

    let d = PyDict::new_bound(py);
    d.set_item("concepts_global", Array2::from_shape_vec((n, 16), glob).unwrap().into_pyarray_bound(py))?;
    d.set_item("concepts_spatial", Array3::from_shape_vec((n, 64, 6), spat).unwrap().into_pyarray_bound(py))?;
    Ok(d)
}

#[pyfunction]
#[pyo3(signature = (boards, flags, ep, max_moves=256, with_concepts=true))]
fn extract_all_batch<'py>(
    py: Python<'py>,
    boards: PyReadonlyArray2<'_, u8>,
    flags: PyReadonlyArray1<'_, u8>,
    ep: PyReadonlyArray1<'_, u8>,
    max_moves: usize,
    with_concepts: bool,
) -> PyResult<Bound<'py, PyDict>> {
    let b = boards.as_array();
    let f = flags.as_array();
    let e = ep.as_array();
    let n = b.shape()[0];
    if b.shape()[1] != 64 || f.len() != n || e.len() != n {
        return Err(PyValueError::new_err("invalid input shapes"));
    }
    let b_slice = b.as_slice().ok_or_else(|| PyValueError::new_err("boards must be contiguous"))?;
    let f_slice = f.as_slice().ok_or_else(|| PyValueError::new_err("flags must be contiguous"))?;
    let e_slice = e.as_slice().ok_or_else(|| PyValueError::new_err("ep must be contiguous"))?;

    let positions: Vec<Option<Chess>> = py.allow_threads(|| {
        (0..n)
            .into_par_iter()
            .map(|i| board_to_chess(&b_slice[i * 64..(i + 1) * 64], f_slice[i], e_slice[i]))
            .collect()
    });
    let m = positions
        .iter()
        .map(|p| p.as_ref().map(|x| x.legal_moves().len()).unwrap_or(0))
        .max()
        .unwrap_or(1)
        .clamp(1, max_moves);

    let mut atk = vec![0i64; n * 7 * 64];
    let mut aids = vec![0i64; n * m];
    let mut srcs = vec![0i64; n * m];
    let mut dsts = vec![0i64; n * m];
    let mut mask = vec![false; n * m];
    let mut feats = vec![0.0f32; n * m * 31];
    let mut glob = if with_concepts { vec![0.0f32; n * 16] } else { Vec::new() };
    let mut spat = if with_concepts { vec![0.0f32; n * 64 * 6] } else { Vec::new() };

    py.allow_threads(|| {
        atk.par_chunks_mut(7 * 64)
            .zip(aids.par_chunks_mut(m))
            .zip(srcs.par_chunks_mut(m))
            .zip(dsts.par_chunks_mut(m))
            .zip(mask.par_chunks_mut(m))
            .zip(feats.par_chunks_mut(m * 31))
            .enumerate()
            .for_each(|(i, (((((atk_row, a_row), s_row), d_row), m_row), f_row))| {
                if let Some(pos) = &positions[i] {
                    let am = compute_attack_bitmasks(pos);
                    for c in 0..7 {
                        for s in 0..64 {
                            atk_row[c * 64 + s] = am[c][s] as i64;
                        }
                    }
                    fill_legal_move_feats(pos, m, a_row, s_row, d_row, m_row, f_row);
                }
            });
        if with_concepts {
            glob.par_chunks_mut(16)
                .zip(spat.par_chunks_mut(64 * 6))
                .enumerate()
                .for_each(|(i, (g_row, s_row))| {
                    if let Some(pos) = &positions[i] {
                        let (cg, cs) = compute_concepts(pos);
                        g_row.copy_from_slice(&cg);
                        s_row.copy_from_slice(&cs);
                    }
                });
        }
    });

    let d = PyDict::new_bound(py);
    d.set_item("atk_bits", Array3::from_shape_vec((n, 7, 64), atk).unwrap().into_pyarray_bound(py))?;
    d.set_item("move_aid", Array2::from_shape_vec((n, m), aids).unwrap().into_pyarray_bound(py))?;
    d.set_item("move_src", Array2::from_shape_vec((n, m), srcs).unwrap().into_pyarray_bound(py))?;
    d.set_item("move_dst", Array2::from_shape_vec((n, m), dsts).unwrap().into_pyarray_bound(py))?;
    d.set_item("move_mask", Array2::from_shape_vec((n, m), mask).unwrap().into_pyarray_bound(py))?;
    d.set_item("move_feats", Array3::from_shape_vec((n, m, 31), feats).unwrap().into_pyarray_bound(py))?;
    if with_concepts {
        d.set_item("concepts_global", Array2::from_shape_vec((n, 16), glob).unwrap().into_pyarray_bound(py))?;
        d.set_item("concepts_spatial", Array3::from_shape_vec((n, 64, 6), spat).unwrap().into_pyarray_bound(py))?;
    }
    Ok(d)
}

#[pyfunction]
fn step_batch_positions<'py>(
    py: Python<'py>,
    boards: PyReadonlyArray2<'_, u8>,
    flags: PyReadonlyArray1<'_, u8>,
    ep: PyReadonlyArray1<'_, u8>,
    hist: PyReadonlyArray3<'_, u8>,
    rep: PyReadonlyArray1<'_, u8>,
    nhist: PyReadonlyArray1<'_, u8>,
    action_ids: PyReadonlyArray1<'_, i64>,
) -> PyResult<Bound<'py, PyDict>> {
    let b = boards.as_array();
    let f = flags.as_array();
    let e = ep.as_array();
    let h = hist.as_array();
    let r = rep.as_array();
    let nh = nhist.as_array();
    let acts = action_ids.as_array();
    let n = b.shape()[0];
    if b.shape()[1] != 64 || f.len() != n || e.len() != n || h.shape() != [n, 7, 64] || r.len() != n || nh.len() != n || acts.len() != n {
        return Err(PyValueError::new_err("invalid shapes in step_batch_positions"));
    }
    let b_s = b.as_slice().ok_or_else(|| PyValueError::new_err("boards contiguous"))?;
    let f_s = f.as_slice().ok_or_else(|| PyValueError::new_err("flags contiguous"))?;
    let e_s = e.as_slice().ok_or_else(|| PyValueError::new_err("ep contiguous"))?;
    let h_s = h.as_slice().ok_or_else(|| PyValueError::new_err("hist contiguous"))?;
    let r_s = r.as_slice().ok_or_else(|| PyValueError::new_err("rep contiguous"))?;
    let nh_s = nh.as_slice().ok_or_else(|| PyValueError::new_err("nhist contiguous"))?;
    let a_s = acts.as_slice().ok_or_else(|| PyValueError::new_err("action_ids contiguous"))?;

    let mut out_b = vec![0u8; n * 64];
    let mut out_f = vec![0u8; n];
    let mut out_e = vec![8u8; n];
    let mut out_h = vec![0u8; n * 7 * 64];
    let mut out_r = vec![0u8; n];
    let mut out_nh = vec![0u8; n];
    let mut out_t = vec![0u8; n];

    py.allow_threads(|| {
        out_b.par_chunks_mut(64)
            .zip(out_f.par_iter_mut())
            .zip(out_e.par_iter_mut())
            .zip(out_h.par_chunks_mut(7 * 64))
            .zip(out_r.par_iter_mut())
            .zip(out_nh.par_iter_mut())
            .zip(out_t.par_iter_mut())
            .enumerate()
            .for_each(|(i, ((((((ob, of), oe), oh), or), onh), ot))| {
                let mut h_in = [[0u8; 64]; 7];
                for k in 0..7 {
                    let off = (i * 7 + k) * 64;
                    h_in[k].copy_from_slice(&h_s[off..off + 64]);
                }
                let res = step_one(
                    &b_s[i * 64..(i + 1) * 64],
                    f_s[i],
                    e_s[i],
                    &h_in,
                    r_s[i],
                    nh_s[i],
                    a_s[i],
                );
                ob.copy_from_slice(&res.board);
                *of = res.flags;
                *oe = res.ep;
                for k in 0..7 {
                    oh[k * 64..(k + 1) * 64].copy_from_slice(&res.hist[k]);
                }
                *or = res.rep;
                *onh = res.nhist;
                *ot = res.term_flag;
            });
    });

    let d = PyDict::new_bound(py);
    d.set_item("board", Array2::from_shape_vec((n, 64), out_b).unwrap().into_pyarray_bound(py))?;
    d.set_item("flags", Array1::from_vec(out_f).into_pyarray_bound(py))?;
    d.set_item("ep", Array1::from_vec(out_e).into_pyarray_bound(py))?;
    d.set_item("hist", Array3::from_shape_vec((n, 7, 64), out_h).unwrap().into_pyarray_bound(py))?;
    d.set_item("rep", Array1::from_vec(out_r).into_pyarray_bound(py))?;
    d.set_item("nhist", Array1::from_vec(out_nh).into_pyarray_bound(py))?;
    d.set_item("term_flag", Array1::from_vec(out_t).into_pyarray_bound(py))?;
    Ok(d)
}

#[pyfunction]
fn probe_syzygy_batch<'py>(
    py: Python<'py>,
    syzygy_dir: &str,
    boards: PyReadonlyArray2<'_, u8>,
    flags: PyReadonlyArray1<'_, u8>,
    ep: PyReadonlyArray1<'_, u8>,
) -> PyResult<Bound<'py, PyDict>> {
    let mut tb = Tablebase::<Chess>::new();
    tb.add_directory(syzygy_dir)
        .map_err(|err| PyValueError::new_err(format!("Syzygy error in {syzygy_dir}: {err}")))?;

    let b = boards.as_array();
    let f = flags.as_array();
    let e = ep.as_array();
    let n = b.shape()[0];
    if b.shape()[1] != 64 || f.len() != n || e.len() != n {
        return Err(PyValueError::new_err("invalid shapes"));
    }
    let b_s = b.as_slice().ok_or_else(|| PyValueError::new_err("boards contiguous"))?;
    let f_s = f.as_slice().ok_or_else(|| PyValueError::new_err("flags contiguous"))?;
    let e_s = e.as_slice().ok_or_else(|| PyValueError::new_err("ep contiguous"))?;

    let mut valid = vec![false; n];
    let mut wdl = vec![0.0f32; n * 3];
    let mut aids = vec![-1i16; n * 24];
    let mut probs = vec![0.0f32; n * 24];
    let mut n_moves = vec![0u8; n];

    py.allow_threads(|| {
        valid.par_iter_mut()
            .zip(wdl.par_chunks_mut(3))
            .zip(aids.par_chunks_mut(24))
            .zip(probs.par_chunks_mut(24))
            .zip(n_moves.par_iter_mut())
            .enumerate()
            .for_each(|(i, ((((v_out, w_out), a_out), p_out), nm_out))| {
                let res = probe_one(&tb, &b_s[i * 64..(i + 1) * 64], f_s[i], e_s[i]);
                *v_out = res.valid;
                w_out.copy_from_slice(&res.wdl);
                a_out.copy_from_slice(&res.aids);
                p_out.copy_from_slice(&res.probs);
                *nm_out = res.n_moves;
            });
    });

    let d = PyDict::new_bound(py);
    d.set_item("valid", Array1::from_vec(valid).into_pyarray_bound(py))?;
    d.set_item("wdl", Array2::from_shape_vec((n, 3), wdl).unwrap().into_pyarray_bound(py))?;
    d.set_item("aids", Array2::from_shape_vec((n, 24), aids).unwrap().into_pyarray_bound(py))?;
    d.set_item("probs", Array2::from_shape_vec((n, 24), probs).unwrap().into_pyarray_bound(py))?;
    d.set_item("n_moves", Array1::from_vec(n_moves).into_pyarray_bound(py))?;
    Ok(d)
}

#[pyfunction]
fn mutate_minimal_pairs<'py>(
    py: Python<'py>,
    boards: PyReadonlyArray2<'_, u8>,
    flags: PyReadonlyArray1<'_, u8>,
    ep: PyReadonlyArray1<'_, u8>,
    seed: u64,
) -> PyResult<Bound<'py, PyDict>> {
    let b = boards.as_array();
    let f = flags.as_array();
    let e = ep.as_array();
    let n = b.shape()[0];
    if b.shape()[1] != 64 || f.len() != n || e.len() != n {
        return Err(PyValueError::new_err("invalid shapes"));
    }
    let b_s = b.as_slice().ok_or_else(|| PyValueError::new_err("boards contiguous"))?;
    let f_s = f.as_slice().ok_or_else(|| PyValueError::new_err("flags contiguous"))?;
    let e_s = e.as_slice().ok_or_else(|| PyValueError::new_err("ep contiguous"))?;

    let mut valid = vec![false; n];
    let mut b2 = vec![0u8; n * 64];
    let mut f2 = vec![0u8; n];
    let mut e2 = vec![8u8; n];
    let mut mtype = vec![0u8; n];

    py.allow_threads(|| {
        valid.par_iter_mut()
            .zip(b2.par_chunks_mut(64))
            .zip(f2.par_iter_mut())
            .zip(e2.par_iter_mut())
            .zip(mtype.par_iter_mut())
            .enumerate()
            .for_each(|(i, ((((v_out, b_out), f_out), e_out), mt_out))| {
                let res = mutate_one(&b_s[i * 64..(i + 1) * 64], f_s[i], e_s[i], seed.wrapping_add((i as u64).wrapping_mul(0x9E3779B97F4A7C15)));
                *v_out = res.valid;
                b_out.copy_from_slice(&res.board2);
                *f_out = res.flags2;
                *e_out = res.ep2;
                *mt_out = res.mut_type;
            });
    });

    let d = PyDict::new_bound(py);
    d.set_item("valid", Array1::from_vec(valid).into_pyarray_bound(py))?;
    d.set_item("board2", Array2::from_shape_vec((n, 64), b2).unwrap().into_pyarray_bound(py))?;
    d.set_item("flags2", Array1::from_vec(f2).into_pyarray_bound(py))?;
    d.set_item("ep2", Array1::from_vec(e2).into_pyarray_bound(py))?;
    d.set_item("mut_type", Array1::from_vec(mtype).into_pyarray_bound(py))?;
    Ok(d)
}

#[pymodule]
fn chess_v5_rust(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(extract_attack_bitmasks, m)?)?;
    m.add_function(wrap_pyfunction!(extract_legal_move_feats, m)?)?;
    m.add_function(wrap_pyfunction!(extract_concepts, m)?)?;
    m.add_function(wrap_pyfunction!(extract_all_batch, m)?)?;
    m.add_function(wrap_pyfunction!(step_batch_positions, m)?)?;
    m.add_function(wrap_pyfunction!(probe_syzygy_batch, m)?)?;
    m.add_function(wrap_pyfunction!(mutate_minimal_pairs, m)?)?;
    m.add_class::<search::PuctPoolV5>()?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::action::{action_id, chess_to_canonical_board};
    use crate::see::see_move;
    use shakmaty::fen::Fen;
    use shakmaty::uci::UciMove;
    use shakmaty::CastlingMode;
    use shakmaty::Move;

    fn from_fen(fen: &str) -> Chess {
        fen.parse::<Fen>().unwrap().into_position(CastlingMode::Standard).unwrap()
    }

    #[test]
    fn test_see_basic_and_xray() {
        // White pawn on d4 attacks black queen on e5 defended by pawn d6? Winning trade!
        let pos = from_fen("4k3/8/3p4/4q3/3P4/8/8/4K3 w - - 0 1");
        let mv: Move = "d4e5".parse::<UciMove>().unwrap().to_move(&pos).unwrap();
        // P(1) takes Q(9), P(1) recaptures P(1): gain = 9 - 1 = +8
        assert_eq!(see_move(&pos, &mv), 8);

        // Losing trade: White Q takes pawn on d5 defended by pawn c6 -> 1 - 9 = -8
        let pos2 = from_fen("4k3/8/2p5/3p4/8/8/3Q4/4K3 w - - 0 1");
        let mv2: Move = "d2d5".parse::<UciMove>().unwrap().to_move(&pos2).unwrap();
        assert_eq!(see_move(&pos2, &mv2), -8);

        // X-ray battery: White R on d1, Q on d2 attacking d5 defended by Black R on d8 and B on e6
        // White Qd2xd5 (Q takes P(1)): +1. Black Nxd5? No, Bxd5 (Q=9): -8. White Rxd5 (B=3): -5. Black Rxd5 (R=5): -10? Wait:
        // Let's trace: P=1, B=3, R=5, Q=9.
        // d5 has Black Pawn. White: Q on d2, R on d1 (battery). Black: B on e6, R on d8.
        // 1. White Qxd5 (+1), 2. Black Bxd5 (-9+1 = -8), 3. White Rxd5 (+3-(-8)... wait: gain[0]=1, gain[1]=9-1=8, gain[2]=3-8=-5, gain[3]=5-(-5)=10) -> White stops after Bxd5? No, White doesn't recapture with R if it loses R?Wait:
        // After White Qxd5 (1) -> Black Bxd5 (9) -> White Rxd5 (3) -> Black Rxd5 (5):
        // White net if all play: +1 -9 +3 -5 = -10. If White stops after Bxd5: +1 -9 = -8. So SEE = -8!
        let pos3 = from_fen("3rk3/8/4b3/3p4/8/8/3Q4/3RK3 w - - 0 1");
        let mv3: Move = "d2d5".parse::<UciMove>().unwrap().to_move(&pos3).unwrap();
        assert_eq!(see_move(&pos3, &mv3), -8);

        // Now reverse: White R on d2, Q on d1 (R front, Q back) vs Black R on d8:
        // White Rxd5 (+1), Black Rxd5 (-5+1=-4), White Qxd5 (+5-4=+1) -> Black loses rook if recaptures, so Black wouldn't? Wait: after White Rxd5(+1), Black Rxd5(-4), White Qxd5(+1), Black has no more defenders -> White net +1!
        let pos4 = from_fen("3rk3/8/8/3p4/8/8/3R4/3QK3 w - - 0 1");
        let mv4: Move = "d2d5".parse::<UciMove>().unwrap().to_move(&pos4).unwrap();
        assert_eq!(see_move(&pos4, &mv4), 1);
    }

    #[test]
    fn test_attack_pin_and_check_ray() {
        // White Ke1, Nf3 pinned by Black Bb4? Wait: e1-d2-c3-b4? e1(4), d2(11), c3(18), b4(25).
        // Let's put White Ke1(4), Bd2(11), Black Bb4(25)? No, bishop on b4 pins d2 to e1!
        // Also White Ra1(0) -> Ra3(16) -> Black Ra8(56): x-ray from a1 to a8 through a3!
        let pos = from_fen("r3k3/8/8/8/1b6/R7/3B4/R3K3 w - - 0 1");
        let atk = compute_attack_bitmasks(&pos);
        // Channel 4 xray_1: Ra1 (sq 0) x-rays Ra8 (sq 56) through Ra3 (sq 16)
        assert_ne!(atk[4][0] & (1u64 << 56), 0);
        // Channel 5 pin_ray: Bb4 (25) pins Bd2 (11) to Ke1 (4)
        assert_ne!(atk[5][25] & (1u64 << 11), 0);
        assert_ne!(atk[5][11] & (1u64 << 4), 0);

        // Check ray: Black Re8 checks White Ke1
        let pos_chk = from_fen("4r3/8/8/8/8/8/8/4K2k w - - 0 1");
        let atk_chk = compute_attack_bitmasks(&pos_chk);
        // Re8 = sq 60, Ke1 = sq 4, intermediate e4 = sq 28
        assert_ne!(atk_chk[6][60] & (1u64 << 4), 0);
        assert_ne!(atk_chk[6][28] & (1u64 << 4), 0);
    }

    #[test]
    fn test_step_and_terminal() {
        // Fool's mate: 1. f3 e5 2. g4 Qh4#
        let pos = from_fen("rnbqkbnr/pppp1ppp/8/4p3/6P1/5P2/PPPPP2P/RNBQKBNR b KQkq - 0 2");
        let (b, fl, ep) = chess_to_canonical_board(&pos);
        // Black is STM, so canonical board flips rank: Qd8 (sq 59) -> sq 3 (d1 in canonical), h4 (sq 31) -> h5 (sq 39)
        let aid = action_id(3, 39, 0).unwrap() as i64;
        let hist = [[0u8; 64]; 7];
        let res = step_one(&b, fl, ep, &hist, 0, 0, aid);
        assert_eq!(res.term_flag, 1); // checkmate!
        assert_eq!(res.nhist, 1);
    }

    #[test]
    fn test_step_repetition_same_stm_only() {
        // Play 1. Nf3 Nf6 2. Ng1 Ng8 -> 4-ply repetition (rep bit 0 set, live), then repeat again -> threefold draw (term_flag=2)
        let pos = from_fen("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1");
        let (mut b, mut fl, mut ep) = chess_to_canonical_board(&pos);
        let mut hist = [[0u8; 64]; 7];
        let mut rep = 0u8;
        let mut nhist = 0u8;

        // 1. Nf3 (g1=6 -> f3=21), 1... Nf6 (canonical g1=6 -> f3=21), 2. Ng1 (21->6), 2... Ng8 (21->6)
        let seq = [
            action_id(6, 21, 0).unwrap() as i64,
            action_id(6, 21, 0).unwrap() as i64,
            action_id(21, 6, 0).unwrap() as i64,
            action_id(21, 6, 0).unwrap() as i64,
        ];
        for (i, &a) in seq.iter().enumerate() {
            let r = step_one(&b, fl, ep, &hist, rep, nhist, a);
            b = r.board;
            fl = r.flags;
            ep = r.ep;
            hist = r.hist;
            rep = r.rep;
            nhist = r.nhist;
            if i < 3 {
                assert_eq!(rep & 1, 0, "no repetition before 4 plies at step {i}");
                assert_eq!(r.term_flag, 0);
            } else {
                // At 4 plies back to starting position (2nd occurrence)
                assert_eq!(rep & 1, 1, "expected 2-fold repetition bit at 4 plies");
                assert_eq!(r.term_flag, 0, "2-fold must remain live");
            }
        }
        // Repeat the same 4-ply cycle -> 3rd occurrence must trigger term_flag == 2 (draw)
        let mut last_term = 0u8;
        for &a in &seq {
            let r = step_one(&b, fl, ep, &hist, rep, nhist, a);
            b = r.board;
            fl = r.flags;
            ep = r.ep;
            hist = r.hist;
            rep = r.rep;
            nhist = r.nhist;
            last_term = r.term_flag;
        }
        assert_eq!(last_term, 2, "3-fold repetition must trigger draw term_flag=2");
    }

    #[test]
    fn test_minimal_pair_mutation_valid() {
        // Middlegame position (< 8 pawns/side) where shift, pawn add/remove, and B<->N swap are all FIDE-legal
        let pos = from_fen("r2q1rk1/pp2bppp/2np1n2/4p3/2B1P3/2NP1N2/PP3PPP/R1BQ1RK1 w - - 0 9");
        let (b, fl, ep) = chess_to_canonical_board(&pos);
        let mut seen_types = [false; 4];
        for seed in 0u64..80 {
            let res = mutate_one(&b, fl, ep, 1000 + seed);
            assert!(res.valid);
            seen_types[res.mut_type as usize] = true;
            let p2 = board_to_chess(&res.board2, res.flags2, res.ep2).expect("mutated board must be valid FIDE");
            // Opponent king must not be attacked when White is to move
            let occ = p2.board().occupied();
            if let Some(bk) = p2.board().king_of(shakmaty::Color::Black) {
                assert!(p2.board().attacks_to(bk, shakmaty::Color::White, occ).is_empty());
            }
        }
        assert!(seen_types[1] && seen_types[2] && seen_types[3], "expected all 3 mutation types, got {:?}", seen_types);
    }

    #[test]
    fn test_see_ep_promo_and_castle() {
        // En passant: White pawn e5 takes Black pawn d5 (ep=d6), defended by pawn c7 -> P takes P, P recaptures P => 0
        let pos_ep = from_fen("4k3/2p5/8/3pP3/8/8/8/4K3 w - d6 0 1");
        let mv_ep: Move = "e5d6".parse::<UciMove>().unwrap().to_move(&pos_ep).unwrap();
        assert_eq!(see_move(&pos_ep, &mv_ep), 0);

        // Undefended promotion to Queen: d7-d8=Q gains +8 (Q=9 minus P=1)
        let pos_pr = from_fen("k7/3P4/8/8/8/8/8/4K3 w - - 0 1");
        let mv_pr: Move = "d7d8q".parse::<UciMove>().unwrap().to_move(&pos_pr).unwrap();
        assert_eq!(see_move(&pos_pr, &mv_pr), 8);

        // Promotion captured by Rook on a8: d7-d8=Q (+8), Rxd8 (-9) => -1
        let pos_pr2 = from_fen("r5k1/3P4/8/8/8/8/8/4K3 w - - 0 1");
        let mv_pr2: Move = "d7d8q".parse::<UciMove>().unwrap().to_move(&pos_pr2).unwrap();
        assert_eq!(see_move(&pos_pr2, &mv_pr2), -1);

        // Castling has SEE == 0
        let pos_c = from_fen("r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1");
        let mv_c: Move = "e1g1".parse::<UciMove>().unwrap().to_move(&pos_c).unwrap();
        assert_eq!(see_move(&pos_c, &mv_c), 0);
    }

    #[test]
    fn test_concepts_all_channels() {
        // Own passed pawn on e6, own doubled+isolated pawns on a2/a3, own outpost d5 (defended by c4, no black c/e pawns ahead),
        // hanging black knight on h5 attacked by white bishop on e2, white bishop pair (c1, e2), black passed pawn on h3.
        let pos = from_fen("6k1/8/4P3/7n/2P5/P6p/P3B3/2B3K1 w - - 0 1");
        let (g, s) = compute_concepts(&pos);
        // Bishop pair: own=1.0, opp=0.0
        assert_eq!(g[4], 1.0);
        assert_eq!(g[5], 0.0);
        // Own passed pawn e6 (sq 44) -> spatial ch 0
        assert_eq!(s[44 * 6 + 0], 1.0);
        // Opp passed pawn h3 (sq 23) -> spatial ch 1
        assert_eq!(s[23 * 6 + 1], 1.0);
        // Own outpost d5 (sq 35: defended by c4, no opp pawns on c/e ranks 6..8) -> spatial ch 2
        assert_eq!(s[35 * 6 + 2], 1.0);
        // Opp hanging knight h5 (sq 39: attacked by Be2, undefended) -> spatial ch 5
        assert_eq!(s[39 * 6 + 5], 1.0);
        // Own doubled (a2,a3) and isolated (a-file) > 0
        assert!(g[8] > 0.0 && g[10] > 0.0);
    }

    #[test]
    fn test_attack_double_check_and_defend() {
        // Double check: Black Re8 and Black Bb4 both check White Ke1 (clear e-file and b4-e1 diagonal);
        // White Rd1 defends White Bd3.
        let pos = from_fen("4r2k/8/8/8/1b6/3B4/8/3RK3 w - - 0 1");
        let atk = compute_attack_bitmasks(&pos);
        // Own defend (ch 2): Rd1 (3) defends Bd3 (19)
        assert_ne!(atk[2][3] & (1u64 << 19), 0);
        // Check rays (ch 6): both Re8 (60) and Bb4 (25) -> Ke1 (4)
        assert_ne!(atk[6][60] & (1u64 << 4), 0);
        assert_ne!(atk[6][25] & (1u64 << 4), 0);
    }

    #[test]
    fn test_syzygy_probe_terminals_and_guards() {
        let tb = Tablebase::<Chess>::new();
        // Checkmate (White mated on h1 by Black Qa1 + Kg3? White Kh1, Black Qg2#, Kf3)
        let pos_mate = from_fen("8/8/8/8/8/5k2/6q1/7K w - - 0 1");
        let (bm, fm, em) = chess_to_canonical_board(&pos_mate);
        let rm = probe_one(&tb, &bm, fm, em);
        assert!(rm.valid);
        assert_eq!(rm.wdl, [0.0, 0.0, 1.0]);

        // Stalemate (White Kh1, Black Qg3, Kf2 -> wait: Kf2 covers g1,g2; Qg3 covers h2 -> stalemate!)
        let pos_stale = from_fen("8/8/8/8/8/6q1/5k2/7K w - - 0 1");
        let (bs, fs, es) = chess_to_canonical_board(&pos_stale);
        let rs = probe_one(&tb, &bs, fs, es);
        assert!(rs.valid);
        assert_eq!(rs.wdl, [0.0, 1.0, 0.0]);

        // > 5 pieces returns valid == false
        let pos_big = from_fen("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1");
        let (bb, fb, eb) = chess_to_canonical_board(&pos_big);
        let rb = probe_one(&tb, &bb, fb, eb);
        assert!(!rb.valid);
    }
}
