use crate::action::{board_to_chess, move_to_canonical_aid};
use shakmaty::{Chess, Position};
use shakmaty_syzygy::{Tablebase, Wdl};

pub struct SyzygyProbeOut {
    pub valid: bool,
    pub wdl: [f32; 3],
    pub aids: [i16; 24],
    pub probs: [f32; 24],
    pub n_moves: u8,
}

#[inline]
fn wdl_to_rank(w: Wdl) -> i32 {
    match w {
        Wdl::Win => 2,
        Wdl::CursedWin => 1,
        Wdl::Draw => 0,
        Wdl::BlessedLoss => -1,
        Wdl::Loss => -2,
    }
}

pub fn probe_one(tb: &Tablebase<Chess>, board: &[u8], flags: u8, ep: u8) -> SyzygyProbeOut {
    let mut out = SyzygyProbeOut {
        valid: false,
        wdl: [0.0, 1.0, 0.0],
        aids: [-1; 24],
        probs: [0.0; 24],
        n_moves: 0,
    };
    let Some(pos) = board_to_chess(board, flags, ep) else {
        return out;
    };
    if pos.board().occupied().count() > 5 || !pos.castles().is_empty() {
        return out;
    }
    let legal = pos.legal_moves();
    if legal.is_empty() {
        if pos.is_checkmate() {
            out.valid = true;
            out.wdl = [0.0, 0.0, 1.0];
        } else if pos.is_stalemate() {
            out.valid = true;
            out.wdl = [0.0, 1.0, 0.0];
        }
        return out;
    }

    struct Cand {
        aid: i16,
        w_rank: i32,
        dtz: i32,
        zeroing: bool,
        is_mate: bool,
    }
    let mut cands: Vec<Cand> = Vec::with_capacity(legal.len());
    for mv in &legal {
        let Some(aid) = move_to_canonical_aid(mv, false) else {
            continue;
        };
        let zeroing = mv.is_zeroing();
        let mut child = pos.clone();
        child.play_unchecked(mv);
        let is_mate = child.is_checkmate();
        let (w_rank, dtz) = if is_mate {
            (2, 0)
        } else if child.is_stalemate() || child.is_insufficient_material() {
            (0, 0)
        } else {
            let Ok(cw) = tb.probe_wdl_after_zeroing(&child) else {
                return out;
            };
            let cdtz = match tb.probe_dtz(&child) {
                Ok(d) => i32::from(d.ignore_rounding()),
                Err(_) => 0,
            };
            (-wdl_to_rank(cw), -cdtz)
        };
        cands.push(Cand {
            aid: aid as i16,
            w_rank,
            dtz,
            zeroing,
            is_mate,
        });
    }
    if cands.is_empty() {
        return out;
    }

    let w_best = cands.iter().map(|c| c.w_rank).max().unwrap();
    out.wdl = if w_best == 2 {
        [1.0, 0.0, 0.0]
    } else if w_best == -2 {
        [0.0, 0.0, 1.0]
    } else {
        [0.0, 1.0, 0.0]
    };

    let optimal: Vec<&Cand> = cands.iter().filter(|c| c.w_rank == w_best).collect();
    let chosen: Vec<&Cand> = if w_best == 2 {
        // Immediate checkmate-in-1 always takes strict priority over slower zeroing moves
        let mate_opt: Vec<&Cand> = optimal.iter().copied().filter(|c| c.is_mate).collect();
        if !mate_opt.is_empty() {
            mate_opt
        } else {
            // Winning: prefer zeroing moves (capture/pawn push) in optimal set, else smallest DTZ
            let zero_opt: Vec<&Cand> = optimal.iter().copied().filter(|c| c.zeroing).collect();
            if !zero_opt.is_empty() {
                let min_dtz = zero_opt.iter().map(|c| c.dtz).min().unwrap();
                zero_opt.into_iter().filter(|c| c.dtz <= min_dtz + 2).collect()
            } else {
                let min_dtz = optimal.iter().map(|c| c.dtz).min().unwrap();
                optimal.into_iter().filter(|c| c.dtz <= min_dtz + 2).collect()
            }
        }
    } else if w_best == -2 {
        // Losing: maximize resistance (largest |dtz|)
        let max_abs = optimal.iter().map(|c| c.dtz.abs()).max().unwrap();
        optimal.into_iter().filter(|c| c.dtz.abs() >= max_abs - 2).collect()
    } else {
        optimal
    };

    let k = chosen.len().min(24);
    let p = 1.0f32 / (k as f32);
    for (i, c) in chosen.into_iter().take(k).enumerate() {
        out.aids[i] = c.aid;
        out.probs[i] = p;
    }
    out.n_moves = k as u8;
    out.valid = true;
    out
}
