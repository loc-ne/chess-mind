use shakmaty::{attacks, Bitboard, Chess, Color, File, Position, Rank, Role, Square};

#[inline]
fn piece_val_f32(role: Role) -> f32 {
    match role {
        Role::Pawn => 1.0,
        Role::Knight => 3.0,
        Role::Bishop => 3.25,
        Role::Rook => 5.0,
        Role::Queen => 9.0,
        Role::King => 0.0,
    }
}

#[inline]
fn file_mask(f: i32) -> Bitboard {
    if !(0..8).contains(&f) {
        return Bitboard::EMPTY;
    }
    Bitboard::from_file(File::new(f as u32))
}

#[inline]
fn king_zone(ksq: Square) -> Bitboard {
    attacks::king_attacks(ksq) | Bitboard::from(ksq)
}

/// Extract 16 global chess concepts and 64x6 spatial concepts in STM canonical frame (White = own, Black = opp).
pub fn compute_concepts(pos: &Chess) -> ([f32; 16], [f32; 64 * 6]) {
    let mut g = [0.0f32; 16];
    let mut s = [0.0f32; 64 * 6];
    let board = pos.board();
    let occ = board.occupied();
    let white_bb = board.by_color(Color::White);
    let black_bb = board.by_color(Color::Black);
    let own_pawns = board.pawns() & white_bb;
    let opp_pawns = board.pawns() & black_bb;

    let mut own_mat = 0.0f32;
    let mut opp_mat = 0.0f32;
    let mut non_pawn_mat = 0.0f32;
    let mut own_mob = 0u32;
    let mut opp_mob = 0u32;
    let mut own_bishops = 0u32;
    let mut opp_bishops = 0u32;

    let own_kz = board.king_of(Color::White).map(king_zone).unwrap_or(Bitboard::EMPTY);
    let opp_kz = board.king_of(Color::Black).map(king_zone).unwrap_or(Bitboard::EMPTY);
    let mut attackers_on_own_k = 0u32;
    let mut attackers_on_opp_k = 0u32;

    let center_sqs = [Square::D4, Square::E4, Square::D5, Square::E5];
    let mut own_center = 0u32;
    let mut opp_center = 0u32;

    for sq_u8 in 0u8..64 {
        let sq = Square::new(sq_u8 as u32);
        let Some(piece) = board.piece_at(sq) else {
            continue;
        };
        let v = piece_val_f32(piece.role);
        let atk = attacks::attacks(sq, piece, occ);
        if piece.color == Color::White {
            own_mat += v;
            if piece.role == Role::Bishop {
                own_bishops += 1;
            }
            if matches!(piece.role, Role::Knight | Role::Bishop | Role::Rook | Role::Queen) {
                non_pawn_mat += v;
                own_mob += (atk & !white_bb).count() as u32;
            }
            if piece.role != Role::King && (atk & opp_kz).any() {
                attackers_on_opp_k += 1;
            }
            for &csq in &center_sqs {
                if atk.contains(csq) {
                    own_center += 1;
                }
            }
        } else {
            opp_mat += v;
            if piece.role == Role::Bishop {
                opp_bishops += 1;
            }
            if matches!(piece.role, Role::Knight | Role::Bishop | Role::Rook | Role::Queen) {
                non_pawn_mat += v;
                opp_mob += (atk & !black_bb).count() as u32;
            }
            if piece.role != Role::King && (atk & own_kz).any() {
                attackers_on_own_k += 1;
            }
            for &csq in &center_sqs {
                if atk.contains(csq) {
                    opp_center += 1;
                }
            }
        }

        // Hanging piece (spatial 4, 5)
        if piece.role != Role::King {
            let own_atk = board.attacks_to(sq, Color::White, occ).any();
            let opp_atk = board.attacks_to(sq, Color::Black, occ).any();
            if piece.color == Color::White && opp_atk && !own_atk {
                s[(sq_u8 as usize) * 6 + 4] = 1.0;
            } else if piece.color == Color::Black && own_atk && !opp_atk {
                s[(sq_u8 as usize) * 6 + 5] = 1.0;
            }
        }
    }

    // Pawn structure: passed, isolated, doubled
    let mut own_passed = 0u32;
    let mut opp_passed = 0u32;
    let mut own_isolated = 0u32;
    let mut opp_isolated = 0u32;
    let mut own_doubled = 0u32;
    let mut opp_doubled = 0u32;

    for f in 0i32..8 {
        let fm = file_mask(f);
        let oc = (own_pawns & fm).count() as u32;
        let ec = (opp_pawns & fm).count() as u32;
        if oc > 1 { own_doubled += oc - 1; }
        if ec > 1 { opp_doubled += ec - 1; }
    }

    for sq in own_pawns {
        let f = sq.file() as i32;
        let r = sq.rank() as i32;
        let adj_files = file_mask(f - 1) | file_mask(f + 1);
        if (own_pawns & adj_files).is_empty() {
            own_isolated += 1;
        }
        let span_files = adj_files | file_mask(f);
        let mut ahead = Bitboard::EMPTY;
        for rr in (r + 1)..8 {
            ahead |= Bitboard::from_rank(Rank::new(rr as u32));
        }
        if (opp_pawns & span_files & ahead).is_empty() {
            own_passed += 1;
            s[(sq as usize) * 6] = 1.0;
        }
    }

    for sq in opp_pawns {
        let f = sq.file() as i32;
        let r = sq.rank() as i32;
        let adj_files = file_mask(f - 1) | file_mask(f + 1);
        if (opp_pawns & adj_files).is_empty() {
            opp_isolated += 1;
        }
        let span_files = adj_files | file_mask(f);
        let mut ahead = Bitboard::EMPTY;
        for rr in 0..r {
            ahead |= Bitboard::from_rank(Rank::new(rr as u32));
        }
        if (own_pawns & span_files & ahead).is_empty() {
            opp_passed += 1;
            s[(sq as usize) * 6 + 1] = 1.0;
        }
    }

    // Outposts (spatial 2, 3)
    for sq_u8 in 0u8..64 {
        let sq = Square::new(sq_u8 as u32);
        let f = sq.file() as i32;
        let r = sq.rank() as i32;
        let adj_files = file_mask(f - 1) | file_mask(f + 1);
        if (3..=5).contains(&r) {
            let mut ahead = Bitboard::EMPTY;
            for rr in (r + 1)..8 {
                ahead |= Bitboard::from_rank(Rank::new(rr as u32));
            }
            let defended_by_own_p = (attacks::pawn_attacks(Color::Black, sq) & own_pawns).any();
            if defended_by_own_p && (opp_pawns & adj_files & ahead).is_empty() {
                s[(sq_u8 as usize) * 6 + 2] = 1.0;
            }
        }
        if (2..=4).contains(&r) {
            let mut ahead = Bitboard::EMPTY;
            for rr in 0..r {
                ahead |= Bitboard::from_rank(Rank::new(rr as u32));
            }
            let defended_by_opp_p = (attacks::pawn_attacks(Color::White, sq) & opp_pawns).any();
            if defended_by_opp_p && (own_pawns & adj_files & ahead).is_empty() {
                s[(sq_u8 as usize) * 6 + 3] = 1.0;
            }
        }
    }

    g[0] = ((own_mat - opp_mat) / 39.0).clamp(-1.0, 1.0);
    g[1] = (non_pawn_mat / 62.0).clamp(0.0, 1.0);
    g[2] = ((own_mob as f32) / 60.0).clamp(0.0, 1.0);
    g[3] = ((opp_mob as f32) / 60.0).clamp(0.0, 1.0);
    g[4] = if own_bishops >= 2 { 1.0 } else { 0.0 };
    g[5] = if opp_bishops >= 2 { 1.0 } else { 0.0 };
    g[6] = ((own_passed as f32) / 4.0).clamp(0.0, 1.0);
    g[7] = ((opp_passed as f32) / 4.0).clamp(0.0, 1.0);
    g[8] = ((own_isolated as f32) / 4.0).clamp(0.0, 1.0);
    g[9] = ((opp_isolated as f32) / 4.0).clamp(0.0, 1.0);
    g[10] = ((own_doubled as f32) / 4.0).clamp(0.0, 1.0);
    g[11] = ((opp_doubled as f32) / 4.0).clamp(0.0, 1.0);
    g[12] = ((attackers_on_own_k as f32) / 6.0).clamp(0.0, 1.0);
    g[13] = ((attackers_on_opp_k as f32) / 6.0).clamp(0.0, 1.0);
    g[14] = ((own_center as f32) / 12.0).clamp(0.0, 1.0);
    g[15] = ((opp_center as f32) / 12.0).clamp(0.0, 1.0);

    (g, s)
}
