use crate::action::{board_to_chess, chess_to_canonical_board, flip_sq, move_to_canonical_aid};
use shakmaty::{Chess, Position};

#[inline]
fn swap_piece_code(code: u8) -> u8 {
    match code {
        1..=6 => code + 6,
        7..=12 => code - 6,
        _ => 0,
    }
}

fn flip_board_persp(b: &[u8]) -> [u8; 64] {
    let mut out = [0u8; 64];
    for sq in 0..64 {
        out[flip_sq(sq as u8) as usize] = swap_piece_code(b[sq]);
    }
    out
}

pub struct StepResult {
    pub board: [u8; 64],
    pub flags: u8,
    pub ep: u8,
    pub hist: [[u8; 64]; 7],
    pub rep: u8,
    pub nhist: u8,
    pub term_flag: u8, // 0 = live, 1 = checkmate (parent STM won), 2 = draw (stalemate/insuff/3fold), 255 = invalid
}

pub fn step_one(
    board: &[u8],
    flags: u8,
    ep: u8,
    hist: &[[u8; 64]; 7],
    rep: u8,
    nhist: u8,
    action_id: i64,
) -> StepResult {
    let mut res = StepResult {
        board: [0u8; 64],
        flags: 0,
        ep: 8,
        hist: [[0u8; 64]; 7],
        rep: 0,
        nhist: 0,
        term_flag: 255,
    };
    let Some(mut pos): Option<Chess> = board_to_chess(board, flags, ep) else {
        return res;
    };
    let legal = pos.legal_moves();
    let Some(mv) = legal
        .iter()
        .find(|m| move_to_canonical_aid(m, false).map(|id| id as i64) == Some(action_id))
        .cloned()
    else {
        return res;
    };

    pos.play_unchecked(&mv);
    let (child_board, child_flags, child_ep) = chess_to_canonical_board(&pos);
    res.board = child_board;
    res.flags = child_flags;
    res.ep = child_ep;

    // Shift history window 1 half-move back in child's STM perspective
    res.hist[0] = flip_board_persp(board);
    let max_prev = (nhist as usize).min(6);
    for k in 0..max_prev {
        res.hist[k + 1] = flip_board_persp(&hist[k]);
    }
    res.nhist = nhist.saturating_add(1).min(7);

    // Repetition detection against shifted history (same-STM even ply diffs: k = 3 (4-ply), k = 5 (6-ply))
    let mut rep_matches = 0u32;
    let mut is_threefold = false;
    let mut child_rep = (rep << 1) & 0xFE;
    for k in (3..(res.nhist as usize)).step_by(2) {
        if res.hist[k] == child_board {
            rep_matches += 1;
            if ((rep >> k) & 1) != 0 {
                is_threefold = true;
            }
        }
    }
    if rep_matches >= 2 {
        is_threefold = true;
    }
    if rep_matches >= 1 {
        child_rep |= 1;
    }
    res.rep = child_rep;

    // Terminal state from child's state (parent won if child is checkmated)
    res.term_flag = if pos.is_checkmate() {
        1
    } else if pos.is_stalemate() || pos.is_insufficient_material() || is_threefold {
        2
    } else {
        0
    };
    res
}
