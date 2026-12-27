use shakmaty::{attacks, Bitboard, Chess, Color, Position, Role, Square};

/// Compute 7 directed attack-graph channels (each 64 x u64 bitmasks) in STM canonical frame (White = own, Black = opp).
/// Channel 0: own_attack (i -> j)
/// Channel 1: opp_attack (i -> j)
/// Channel 2: own_defend (i -> j)
/// Channel 3: opp_defend (i -> j)
/// Channel 4: xray_1 (slider at i sees j through exactly 1 blocking piece)
/// Channel 5: pin_ray (bidirectional edges among pinner, pinned, and King/Queen target)
/// Channel 6: check_ray (checker -> own King, and intermediate ray squares -> own King)
pub fn compute_attack_bitmasks(pos: &Chess) -> [[u64; 64]; 7] {
    let mut out = [[0u64; 64]; 7];
    let board = pos.board();
    let occ = board.occupied();
    let white_bb = board.by_color(Color::White);
    let black_bb = board.by_color(Color::Black);

    // Channels 0..4: direct attacks, defenses, and 1-blocker x-ray
    for sq_u8 in 0u8..64 {
        let sq = Square::new(sq_u8 as u32);
        let Some(piece) = board.piece_at(sq) else {
            continue;
        };
        let atk = attacks::attacks(sq, piece, occ);
        let atk_u64 = u64::from(atk);
        if piece.color == Color::White {
            out[0][sq_u8 as usize] = atk_u64;
            out[2][sq_u8 as usize] = u64::from(atk & white_bb);
        } else {
            out[1][sq_u8 as usize] = atk_u64;
            out[3][sq_u8 as usize] = u64::from(atk & black_bb);
        }

        // X-ray through exactly 1 blocker for sliding pieces
        if matches!(piece.role, Role::Bishop | Role::Rook | Role::Queen) {
            let blockers = atk & occ;
            let mut xray = Bitboard::EMPTY;
            for blk in blockers {
                let occ_wo = occ ^ Bitboard::from(blk);
                let atk2 = attacks::attacks(sq, piece, occ_wo);
                xray |= atk2 & !atk;
            }
            out[4][sq_u8 as usize] = u64::from(xray);
        }
    }

    // Channel 5: pin_ray (for both colors, target = King or Queen)
    for target_color in [Color::White, Color::Black] {
        let enemy_color = !target_color;
        let friendly_bb = board.by_color(target_color);
        let enemy_bb = board.by_color(enemy_color);
        let targets = (board.kings() | board.queens()) & friendly_bb;
        let enemy_rq = board.rooks_and_queens() & enemy_bb;
        let enemy_bq = board.bishops_and_queens() & enemy_bb;

        for t_sq in targets {
            let snipers = (attacks::rook_attacks(t_sq, Bitboard::EMPTY) & enemy_rq)
                | (attacks::bishop_attacks(t_sq, Bitboard::EMPTY) & enemy_bq);
            for s_sq in snipers {
                let btw = attacks::between(s_sq, t_sq) & occ;
                if btw.count() == 1 {
                    let pinned_sq = btw.first().unwrap();
                    if friendly_bb.contains(pinned_sq) {
                        let s_i = s_sq as usize;
                        let p_i = pinned_sq as usize;
                        let t_i = t_sq as usize;
                        out[5][s_i] |= (1u64 << p_i) | (1u64 << t_i);
                        out[5][p_i] |= (1u64 << s_i) | (1u64 << t_i);
                        out[5][t_i] |= (1u64 << s_i) | (1u64 << p_i);
                    }
                }
            }
        }
    }

    // Channel 6: check_ray (checkers and blocking squares -> own King)
    if let Some(ksq) = board.king_of(Color::White) {
        let checkers = pos.checkers();
        if checkers.any() {
            let k_bit = 1u64 << (ksq as usize);
            for c_sq in checkers {
                out[6][c_sq as usize] |= k_bit;
                let btw = attacks::between(c_sq, ksq);
                for mid in btw {
                    out[6][mid as usize] |= k_bit;
                }
            }
        }
    }

    out
}
