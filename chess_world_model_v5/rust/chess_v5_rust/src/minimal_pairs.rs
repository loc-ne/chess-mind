use crate::action::{board_to_chess, chess_to_canonical_board};
use rand::rngs::SmallRng;
use rand::{Rng, SeedableRng};
use shakmaty::{Board, CastlingMode, Chess, Color, File, FromSetup, Piece, Position, Rank, Role, Setup, Square};
use std::num::NonZeroU32;

fn setup_valid_chess(b: Board, flags: u8, ep: u8) -> Option<Chess> {
    let mut cr = shakmaty::Bitboard::EMPTY;
    let wk_ok = b.piece_at(Square::E1) == Some(Piece { color: Color::White, role: Role::King });
    let bk_ok = b.piece_at(Square::E8) == Some(Piece { color: Color::Black, role: Role::King });
    if wk_ok && (flags & 1) != 0 && b.piece_at(Square::H1) == Some(Piece { color: Color::White, role: Role::Rook }) {
        cr |= shakmaty::Bitboard::from(Square::H1);
    }
    if wk_ok && (flags & 2) != 0 && b.piece_at(Square::A1) == Some(Piece { color: Color::White, role: Role::Rook }) {
        cr |= shakmaty::Bitboard::from(Square::A1);
    }
    if bk_ok && (flags & 4) != 0 && b.piece_at(Square::H8) == Some(Piece { color: Color::Black, role: Role::Rook }) {
        cr |= shakmaty::Bitboard::from(Square::H8);
    }
    if bk_ok && (flags & 8) != 0 && b.piece_at(Square::A8) == Some(Piece { color: Color::Black, role: Role::Rook }) {
        cr |= shakmaty::Bitboard::from(Square::A8);
    }

    let ep_sq = if ep < 8 {
        Some(Square::from_coords(File::new(ep as u32), Rank::Sixth))
    } else {
        None
    };

    let setup = Setup {
        board: b.clone(),
        promoted: shakmaty::Bitboard::EMPTY,
        pockets: None,
        turn: Color::White,
        castling_rights: cr,
        ep_square: ep_sq,
        remaining_checks: None,
        halfmoves: 0,
        fullmoves: NonZeroU32::MIN,
    };
    let pos = Chess::from_setup(setup, CastlingMode::Standard).ok()?;
    // Extra FIDE sanity: opponent king cannot be attacked when it's White's turn
    let occ = pos.board().occupied();
    if let Some(bk) = pos.board().king_of(Color::Black) {
        if pos.board().attacks_to(bk, Color::White, occ).any() {
            return None;
        }
    }
    // Check pawn count <= 8 per side
    if (pos.board().pawns() & pos.board().by_color(Color::White)).count() > 8
        || (pos.board().pawns() & pos.board().by_color(Color::Black)).count() > 8
    {
        return None;
    }
    Some(pos)
}

pub struct MutatedPair {
    pub valid: bool,
    pub board2: [u8; 64],
    pub flags2: u8,
    pub ep2: u8,
    pub mut_type: u8, // 1=shift, 2=pawn_add_remove, 3=minor_swap
}

pub fn mutate_one(board: &[u8], flags: u8, ep: u8, seed: u64) -> MutatedPair {
    let mut out = MutatedPair {
        valid: false,
        board2: [0u8; 64],
        flags2: 0,
        ep2: 8,
        mut_type: 0,
    };
    let Some(pos) = board_to_chess(board, flags, ep) else {
        return out;
    };
    let mut rng = SmallRng::seed_from_u64(seed);
    let base_board = pos.board();

    for _attempt in 0..32 {
        let roll: u8 = rng.gen_range(0..100);
        let mut b = base_board.clone();
        let m_type: u8;

        if roll < 45 {
            // 1. Shift 1 piece to an empty adjacent square (Chebyshev = 1)
            m_type = 1;
            let sqs: Vec<Square> = (0u8..64)
                .map(|i| Square::new(i as u32))
                .filter(|&sq| b.piece_at(sq).is_some())
                .collect();
            if sqs.is_empty() { continue; }
            let src = sqs[rng.gen_range(0..sqs.len())];
            let piece = b.piece_at(src).unwrap();
            let r = src.rank() as i32;
            let f = src.file() as i32;
            let mut cands = Vec::new();
            for dr in -1..=1 {
                for df in -1..=1 {
                    if dr == 0 && df == 0 { continue; }
                    let nr = r + dr;
                    let nf = f + df;
                    if (0..8).contains(&nr) && (0..8).contains(&nf) {
                        if piece.role == Role::Pawn && (nr == 0 || nr == 7) {
                            continue;
                        }
                        let dst = Square::from_coords(File::new(nf as u32), Rank::new(nr as u32));
                        if b.piece_at(dst).is_none() {
                            cands.push(dst);
                        }
                    }
                }
            }
            if cands.is_empty() { continue; }
            let dst = cands[rng.gen_range(0..cands.len())];
            b.discard_piece_at(src);
            b.set_piece_at(dst, piece);
        } else if roll < 80 {
            // 2. Add or remove 1 pawn on ranks 2..7
            m_type = 2;
            let pawns: Vec<Square> = b.pawns().into_iter().collect();
            if !pawns.is_empty() && rng.gen_bool(0.5) {
                let sq = pawns[rng.gen_range(0..pawns.len())];
                b.discard_piece_at(sq);
            } else {
                let color = if rng.gen_bool(0.5) { Color::White } else { Color::Black };
                let empties: Vec<Square> = (8u8..56)
                    .map(|i| Square::new(i as u32))
                    .filter(|&sq| b.piece_at(sq).is_none())
                    .collect();
                if empties.is_empty() { continue; }
                let dst = empties[rng.gen_range(0..empties.len())];
                b.set_piece_at(dst, Piece { color, role: Role::Pawn });
            }
        } else {
            // 3. Swap Bishop <-> Knight
            m_type = 3;
            let minors: Vec<Square> = (b.knights() | b.bishops()).into_iter().collect();
            if minors.is_empty() { continue; }
            let sq = minors[rng.gen_range(0..minors.is_empty().then_some(1).unwrap_or(minors.len()))];
            let p = b.piece_at(sq).unwrap();
            let new_role = if p.role == Role::Bishop { Role::Knight } else { Role::Bishop };
            b.set_piece_at(sq, Piece { color: p.color, role: new_role });
        }

        // Clear castling/ep if affected or simply preserve valid ones
        if let Some(new_pos) = setup_valid_chess(b, flags, 8) {
            let (b2, f2, e2) = chess_to_canonical_board(&new_pos);
            out.valid = true;
            out.board2 = b2;
            out.flags2 = f2;
            out.ep2 = e2;
            out.mut_type = m_type;
            return out;
        }
    }
    out
}
