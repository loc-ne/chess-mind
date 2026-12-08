use shakmaty::{Bitboard, Chess, Color, Position, Role, Square};
use crate::action_space::{flip_sq, move_to_action_id, LEGAL_MASK_BYTES};

pub struct BoardSnapshot {
    pub sq_feats: [f32; 64 * 18],
    pub rule_feats: [f32; 16],
    pub sq_target: [u8; 64],
    pub tac_map: [f32; 64 * 4],
    pub castling: [f32; 4],
    pub ep: i64,
    pub check: f32,
    pub term: i64,
    pub legal_packed: [u8; LEGAL_MASK_BYTES],
}

#[inline]
fn role_to_idx(role: Role) -> u8 {
    match role {
        Role::Pawn => 1,
        Role::Knight => 2,
        Role::Bishop => 3,
        Role::Rook => 4,
        Role::Queen => 5,
        Role::King => 6,
    }
}

#[inline]
fn role_value(role: Role) -> u8 {
    match role {
        Role::Pawn => 1,
        Role::Knight => 3,
        Role::Bishop => 3,
        Role::Rook => 5,
        Role::Queen => 9,
        Role::King => 100,
    }
}

fn compute_pinned_mask(pos: &Chess, color: Color) -> Bitboard {
    let board = pos.board();
    let king_sq = match board.king_of(color) {
        Some(k) => k,
        None => return Bitboard::EMPTY,
    };
    let opp = !color;
    let occ = board.occupied();
    let own_occ = board.by_color(color);

    let opp_rooks_queens = board.by_color(opp) & (board.rooks() | board.queens());
    let opp_bishops_queens = board.by_color(opp) & (board.bishops() | board.queens());

    let mut pinned = Bitboard::EMPTY;
    let snipers = (shakmaty::attacks::rook_attacks(king_sq, Bitboard::EMPTY) & opp_rooks_queens)
        | (shakmaty::attacks::bishop_attacks(king_sq, Bitboard::EMPTY) & opp_bishops_queens);

    for sniper in snipers {
        let between = shakmaty::bitboard::between(king_sq, sniper) & occ;
        if between.count() == 1 {
            let blocker = between & own_occ;
            if !blocker.is_empty() {
                pinned |= blocker;
            }
        }
    }
    pinned
}

pub fn extract_snapshot(pos: &Chess) -> BoardSnapshot {
    let turn = pos.turn();
    let opp = !turn;
    let is_black = turn == Color::Black;
    let board = pos.board();
    let occ = board.occupied();

    let mut sq_feats = [0.0f32; 64 * 18];
    let mut rule_feats = [0.0f32; 16];
    let mut sq_target = [0u8; 64];
    let mut tac_map = [0.0f32; 64 * 4];
    let mut legal_packed = [0u8; LEGAL_MASK_BYTES];

    let castles = pos.castles();
    let c_own_k = if castles.has(turn, shakmaty::CastlingSide::KingSide) { 1.0 } else { 0.0 };
    let c_own_q = if castles.has(turn, shakmaty::CastlingSide::QueenSide) { 1.0 } else { 0.0 };
    let c_opp_k = if castles.has(opp, shakmaty::CastlingSide::KingSide) { 1.0 } else { 0.0 };
    let c_opp_q = if castles.has(opp, shakmaty::CastlingSide::QueenSide) { 1.0 } else { 0.0 };
    let castling = [c_own_k, c_own_q, c_opp_k, c_opp_q];

    let in_check = if pos.is_check() { 1.0f32 } else { 0.0f32 };
    let ep_sq_opt = pos.ep_square(shakmaty::EnPassantMode::Legal);
    let ep_sq_canon = ep_sq_opt.map(|sq| {
        let u = u8::from(sq);
        if is_black { flip_sq(u) } else { u }
    });
    let ep_file_class: i64 = match ep_sq_canon {
        Some(sq) => (sq % 8) as i64,
        None => 8,
    };

    let pinned_all = compute_pinned_mask(pos, Color::White) | compute_pinned_mask(pos, Color::Black);
    let mut piece_count: usize = 0;

    for sq_u8 in 0u8..64 {
        let sq = Square::new(sq_u8 as u32);
        let sq_c = (if is_black { flip_sq(sq_u8) } else { sq_u8 }) as usize;
        let base_f = sq_c * 18;

        sq_feats[base_f + 12] = c_own_k;
        sq_feats[base_f + 13] = c_own_q;
        sq_feats[base_f + 14] = c_opp_k;
        sq_feats[base_f + 15] = c_opp_q;
        if ep_sq_canon == Some(sq_c as u8) {
            sq_feats[base_f + 16] = 1.0;
        }
        sq_feats[base_f + 17] = in_check;

        let own_atks = board.attacks_to(sq, turn, occ);
        let opp_atks = board.attacks_to(sq, opp, occ);
        let base_t = sq_c * 4;
        tac_map[base_t] = (own_atks.count().min(4) as f32) * 0.25;
        tac_map[base_t + 1] = (opp_atks.count().min(4) as f32) * 0.25;

        if let Some(piece) = board.piece_at(sq) {
            piece_count += 1;
            let r_idx = role_to_idx(piece.role);
            let cls = if piece.color == turn { r_idx } else { r_idx + 6 };
            sq_target[sq_c] = cls;
            sq_feats[base_f + (cls as usize - 1)] = 1.0;

            if pinned_all.contains(sq) {
                tac_map[base_t + 2] = 1.0;
            }

            let defenders = if piece.color == turn { own_atks } else { opp_atks };
            let attackers = if piece.color == turn { opp_atks } else { own_atks };
            if !attackers.is_empty() {
                if defenders.is_empty() {
                    tac_map[base_t + 3] = 1.0;
                } else {
                    let my_val = role_value(piece.role);
                    let mut min_atk_val = 255u8;
                    for a_sq in attackers {
                        if let Some(ap) = board.piece_at(a_sq) {
                            let av = role_value(ap.role);
                            if av < min_atk_val {
                                min_atk_val = av;
                            }
                        }
                    }
                    if min_atk_val < my_val {
                        tac_map[base_t + 3] = 1.0;
                    }
                }
            }
        }
    }

    rule_feats[0] = c_own_k;
    rule_feats[1] = c_own_q;
    rule_feats[2] = c_opp_k;
    rule_feats[3] = c_opp_q;
    rule_feats[4 + ep_file_class as usize] = 1.0;
    rule_feats[13] = (pos.halfmoves().min(100) as f32) / 100.0;
    rule_feats[14] = in_check;
    rule_feats[15] = (piece_count as f32) / 32.0;

    let term: i64 = if pos.is_checkmate() {
        1
    } else if pos.is_stalemate() {
        2
    } else if pos.is_insufficient_material() || pos.halfmoves() >= 100 {
        3
    } else {
        0
    };

    for mv in pos.legal_moves() {
        let aid = move_to_action_id(&mv, is_black) as usize;
        legal_packed[aid >> 3] |= 1u8 << (aid & 7);
    }

    BoardSnapshot {
        sq_feats,
        rule_feats,
        sq_target,
        tac_map,
        castling,
        ep: ep_file_class,
        check: in_check,
        term,
        legal_packed,
    }
}
