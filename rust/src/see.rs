use crate::action::move_to_canonical_aid;
use shakmaty::{attacks, Bitboard, Chess, Color, Move, Position, Role, Square};

pub const SEE_THRESHOLDS: [i32; 9] = [-5, -3, -2, -1, 0, 1, 2, 3, 5];

#[inline]
pub fn see_val(role: Role) -> i32 {
    match role {
        Role::Pawn => 1,
        Role::Knight => 3,
        Role::Bishop => 3,
        Role::Rook => 5,
        Role::Queen => 9,
        Role::King => 100,
    }
}

#[inline]
pub fn role_to_idx(role: Role) -> usize {
    match role {
        Role::Pawn => 0,
        Role::Knight => 1,
        Role::Bishop => 2,
        Role::Rook => 3,
        Role::Queen => 4,
        Role::King => 5,
    }
}

fn least_valuable_attacker(
    board: &shakmaty::Board,
    sq: Square,
    stm: Color,
    occ: Bitboard,
) -> Option<(Square, Role)> {
    let side = board.by_color(stm) & occ;
    let pawns = attacks::pawn_attacks(!stm, sq) & board.pawns() & side;
    if let Some(s) = pawns.first() {
        return Some((s, Role::Pawn));
    }
    let knights = attacks::knight_attacks(sq) & board.knights() & side;
    if let Some(s) = knights.first() {
        return Some((s, Role::Knight));
    }
    let diag = attacks::bishop_attacks(sq, occ);
    let bishops = diag & board.bishops() & side;
    if let Some(s) = bishops.first() {
        return Some((s, Role::Bishop));
    }
    let ortho = attacks::rook_attacks(sq, occ);
    let rooks = ortho & board.rooks() & side;
    if let Some(s) = rooks.first() {
        return Some((s, Role::Rook));
    }
    let queens = (diag | ortho) & board.queens() & side;
    if let Some(s) = queens.first() {
        return Some((s, Role::Queen));
    }
    let kings = attacks::king_attacks(sq) & board.kings() & side;
    if let Some(s) = kings.first() {
        return Some((s, Role::King));
    }
    None
}

/// Standard bitboard Static Exchange Evaluation (SEE) with x-ray discovery, en passant, and promotion.
pub fn see_move(pos: &Chess, mv: &Move) -> i32 {
    let board = pos.board();
    match *mv {
        Move::Castle { .. } => 0,
        Move::Put { .. } => 0,
        Move::EnPassant { from, to } => {
            let mut gain = [0i32; 32];
            gain[0] = 1; // captured pawn
            let cap_sq = Square::from_coords(to.file(), from.rank());
            let mut occ = (board.occupied() ^ Bitboard::from(from) ^ Bitboard::from(cap_sq)) | Bitboard::from(to);
            let mut stm = !pos.turn();
            let mut a_role = Role::Pawn;
            let mut d = 1usize;
            while d < 32 {
                gain[d] = see_val(a_role) - gain[d - 1];
                if let Some((att_sq, next_role)) = least_valuable_attacker(board, to, stm, occ) {
                    occ ^= Bitboard::from(att_sq);
                    a_role = next_role;
                    stm = !stm;
                    d += 1;
                } else {
                    break;
                }
            }
            while d > 1 {
                d -= 1;
                gain[d - 1] = -((-gain[d - 1]).max(gain[d]));
            }
            gain[0]
        }
        Move::Normal { from, to, capture, promotion, .. } => {
            let mut gain = [0i32; 32];
            let mut init = capture.map(see_val).unwrap_or(0);
            let moved_role = board.role_at(from).unwrap_or(Role::Pawn);
            let mut a_role = moved_role;
            if let Some(pro) = promotion {
                let bonus = see_val(pro) - see_val(Role::Pawn);
                init += bonus;
                a_role = pro;
            }
            gain[0] = init;

            let mut occ = board.occupied() ^ Bitboard::from(from);
            // If moving piece lands on empty square, `to` is now occupied by attacker for blocking x-rays behind `to`.
            occ |= Bitboard::from(to);
            let mut stm = !pos.turn();
            let mut d = 1usize;
            while d < 32 {
                gain[d] = see_val(a_role) - gain[d - 1];
                if let Some((att_sq, next_role)) = least_valuable_attacker(board, to, stm, occ) {
                    occ ^= Bitboard::from(att_sq);
                    a_role = next_role;
                    stm = !stm;
                    d += 1;
                } else {
                    break;
                }
            }
            while d > 1 {
                d -= 1;
                gain[d - 1] = -((-gain[d - 1]).max(gain[d]));
            }
            gain[0]
        }
    }
}

pub fn fill_legal_move_feats(
    pos: &Chess,
    max_m: usize,
    aids: &mut [i64],
    srcs: &mut [i64],
    dsts: &mut [i64],
    mask: &mut [bool],
    feats: &mut [f32],
) -> usize {
    let legal = pos.legal_moves();
    let count = legal.len().min(max_m);
    let board = pos.board();
    for (idx, mv) in legal.iter().take(count).enumerate() {
        let Some(aid) = move_to_canonical_aid(mv, false) else {
            continue;
        };
        let (u, v, moved_role, cap_role, promo_code, is_castle, is_ep) = match *mv {
            Move::Castle { king, rook } => {
                let to_file = if rook.file() > king.file() {
                    shakmaty::File::G
                } else {
                    shakmaty::File::C
                };
                let dst_sq = Square::from_coords(to_file, king.rank());
                (king as i64, dst_sq as i64, Role::King, None, None, true, false)
            }
            Move::EnPassant { from, to } => {
                (from as i64, to as i64, Role::Pawn, Some(Role::Pawn), None, false, true)
            }
            Move::Normal { from, to, capture, promotion, .. } => {
                let mr = board.role_at(from).unwrap_or(Role::Pawn);
                (from as i64, to as i64, mr, capture, promotion, false, false)
            }
            Move::Put { .. } => continue,
        };

        aids[idx] = aid as i64;
        srcs[idx] = u;
        dsts[idx] = v;
        mask[idx] = true;

        let f = &mut feats[idx * 31..(idx + 1) * 31];
        // 0..6: moving piece
        f[role_to_idx(moved_role)] = 1.0;
        // 6..13: captured piece (6=None, 7..12=P..K)
        match cap_role {
            None => f[6] = 1.0,
            Some(cr) => f[7 + role_to_idx(cr)] = 1.0,
        }
        // 13..17: promotion (13=Q, 14=N, 15=B, 16=R)
        match promo_code {
            Some(Role::Queen) => f[13] = 1.0,
            Some(Role::Knight) => f[14] = 1.0,
            Some(Role::Bishop) => f[15] = 1.0,
            Some(Role::Rook) => f[16] = 1.0,
            _ => {}
        }
        // 17..21: [is_check, is_double_check, is_castle, is_ep]
        let mut child = pos.clone();
        child.play_unchecked(mv);
        let n_checkers = child.checkers().count();
        f[17] = if n_checkers >= 1 { 1.0 } else { 0.0 };
        f[18] = if n_checkers >= 2 { 1.0 } else { 0.0 };
        f[19] = if is_castle { 1.0 } else { 0.0 };
        f[20] = if is_ep { 1.0 } else { 0.0 };

        // 21..30: SEE thresholds
        let see = see_move(pos, mv);
        for (ti, &thr) in SEE_THRESHOLDS.iter().enumerate() {
            f[21 + ti] = if see >= thr { 1.0 } else { 0.0 };
        }
        // 30: normalized continuous SEE
        f[30] = ((see as f32) / 9.0).clamp(-1.0, 1.0);
    }
    legal.len()
}
