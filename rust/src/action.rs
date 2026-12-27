use shakmaty::{Board, CastlingMode, Chess, Color, File, FromSetup, Piece, Position, Rank, Role, Setup, Square};
use std::collections::HashMap;
use std::num::NonZeroU32;
use std::sync::OnceLock;

pub const NUM_ACTIONS: usize = 1858;

pub struct ActionTables {
    pub move_to_id: HashMap<(u8, u8, u8), usize>,
    pub src: [u8; NUM_ACTIONS],
    pub dst: [u8; NUM_ACTIONS],
    pub promo: [u8; NUM_ACTIONS],
}

static TABLES: OnceLock<ActionTables> = OnceLock::new();

pub fn action_tables() -> &'static ActionTables {
    TABLES.get_or_init(|| {
        let mut move_to_id = HashMap::with_capacity(NUM_ACTIONS);
        let mut src = [0u8; NUM_ACTIONS];
        let mut dst = [0u8; NUM_ACTIONS];
        let mut promo = [0u8; NUM_ACTIONS];
        let mut idx = 0usize;

        let mut add = |s: u8, d: u8, p: u8| {
            move_to_id.insert((s, d, p), idx);
            src[idx] = s;
            dst[idx] = d;
            promo[idx] = p;
            idx += 1;
        };

        let dirs: [(i8, i8); 8] = [
            (1, 0), (-1, 0), (0, 1), (0, -1),
            (1, 1), (1, -1), (-1, 1), (-1, -1),
        ];
        for s in 0u8..64 {
            let r = (s / 8) as i8;
            let f = (s % 8) as i8;
            for (dr, df) in dirs {
                let mut nr = r + dr;
                let mut nf = f + df;
                while (0..8).contains(&nr) && (0..8).contains(&nf) {
                    add(s, (nr * 8 + nf) as u8, 0);
                    nr += dr;
                    nf += df;
                }
            }
        }
        let knights: [(i8, i8); 8] = [
            (2, 1), (2, -1), (-2, 1), (-2, -1),
            (1, 2), (1, -2), (-1, 2), (-1, -2),
        ];
        for s in 0u8..64 {
            let r = (s / 8) as i8;
            let f = (s % 8) as i8;
            for (dr, df) in knights {
                let nr = r + dr;
                let nf = f + df;
                if (0..8).contains(&nr) && (0..8).contains(&nf) {
                    add(s, (nr * 8 + nf) as u8, 0);
                }
            }
        }
        for f in 0i8..8 {
            let s = (6 * 8 + f) as u8;
            for df in [-1i8, 0, 1] {
                let nf = f + df;
                if (0..8).contains(&nf) {
                    let d = (7 * 8 + nf) as u8;
                    for p in 1u8..=3 {
                        add(s, d, p);
                    }
                }
            }
        }
        assert_eq!(idx, NUM_ACTIONS);
        ActionTables {
            move_to_id,
            src,
            dst,
            promo,
        }
    })
}

#[inline]
pub fn flip_sq(sq: u8) -> u8 {
    sq ^ 56
}

#[inline]
pub fn mirror_sq(sq: u8) -> u8 {
    sq ^ 7
}

#[inline]
pub fn action_id(u: u8, v: u8, promo: u8) -> Option<usize> {
    action_tables().move_to_id.get(&(u, v, promo)).copied()
}

pub fn move_to_canonical_aid(mv: &shakmaty::Move, is_black_turn: bool) -> Option<usize> {
    let (from, to, promo) = match *mv {
        shakmaty::Move::Castle { king, rook } => {
            let to_file = if rook.file() > king.file() { File::G } else { File::C };
            (king as u8, Square::from_coords(to_file, king.rank()) as u8, 0u8)
        }
        shakmaty::Move::Normal { from, to, promotion, .. } => {
            let p = match promotion {
                Some(Role::Knight) => 1,
                Some(Role::Bishop) => 2,
                Some(Role::Rook) => 3,
                _ => 0,
            };
            (from as u8, to as u8, p)
        }
        shakmaty::Move::EnPassant { from, to } => (from as u8, to as u8, 0),
        shakmaty::Move::Put { .. } => return None,
    };
    let (u, v) = if is_black_turn {
        (flip_sq(from), flip_sq(to))
    } else {
        (from, to)
    };
    action_id(u, v, promo)
}

#[inline]
pub fn code_to_piece(code: u8) -> Option<Piece> {
    match code {
        1 => Some(Piece { color: Color::White, role: Role::Pawn }),
        2 => Some(Piece { color: Color::White, role: Role::Knight }),
        3 => Some(Piece { color: Color::White, role: Role::Bishop }),
        4 => Some(Piece { color: Color::White, role: Role::Rook }),
        5 => Some(Piece { color: Color::White, role: Role::Queen }),
        6 => Some(Piece { color: Color::White, role: Role::King }),
        7 => Some(Piece { color: Color::Black, role: Role::Pawn }),
        8 => Some(Piece { color: Color::Black, role: Role::Knight }),
        9 => Some(Piece { color: Color::Black, role: Role::Bishop }),
        10 => Some(Piece { color: Color::Black, role: Role::Rook }),
        11 => Some(Piece { color: Color::Black, role: Role::Queen }),
        12 => Some(Piece { color: Color::Black, role: Role::King }),
        _ => None,
    }
}

#[inline]
pub fn piece_to_code(p: Piece, stm: Color) -> u8 {
    let r = match p.role {
        Role::Pawn => 1,
        Role::Knight => 2,
        Role::Bishop => 3,
        Role::Rook => 4,
        Role::Queen => 5,
        Role::King => 6,
    };
    if p.color == stm { r } else { r + 6 }
}

/// Convert canonical STM board (64 u8), flags (bits 0..3 castling: H1,A1,H8,A8), ep (0..7 or >=8)
/// into `shakmaty::Chess` (White to move).
pub fn board_to_chess(board: &[u8], flags: u8, ep: u8) -> Option<Chess> {
    if board.len() != 64 {
        return None;
    }
    let mut b = Board::empty();
    for (sq_idx, &code) in board.iter().enumerate() {
        if let Some(p) = code_to_piece(code) {
            b.set_piece_at(Square::new(sq_idx as u32), p);
        }
    }
    let mut cr = shakmaty::Bitboard::EMPTY;
    if (flags & 1) != 0 { cr |= shakmaty::Bitboard::from(Square::H1); }
    if (flags & 2) != 0 { cr |= shakmaty::Bitboard::from(Square::A1); }
    if (flags & 4) != 0 { cr |= shakmaty::Bitboard::from(Square::H8); }
    if (flags & 8) != 0 { cr |= shakmaty::Bitboard::from(Square::A8); }

    let ep_sq = if ep < 8 {
        Some(Square::from_coords(File::new(ep as u32), Rank::Sixth))
    } else {
        None
    };

    let setup = Setup {
        board: b,
        promoted: shakmaty::Bitboard::EMPTY,
        pockets: None,
        turn: Color::White,
        castling_rights: cr,
        ep_square: ep_sq,
        remaining_checks: None,
        halfmoves: 0,
        fullmoves: NonZeroU32::MIN,
    };
    Chess::from_setup(setup, CastlingMode::Standard).ok()
}

pub fn chess_to_canonical_board(pos: &Chess) -> ([u8; 64], u8, u8) {
    let stm = pos.turn();
    let opp = !stm;
    let is_black = stm == Color::Black;
    let b = pos.board();
    let mut out = [0u8; 64];
    for sq_idx in 0u8..64 {
        let sq = Square::new(sq_idx as u32);
        if let Some(p) = b.piece_at(sq) {
            let c_sq = if is_black { flip_sq(sq_idx) } else { sq_idx } as usize;
            out[c_sq] = piece_to_code(p, stm);
        }
    }
    let castles = pos.castles();
    let mut flags = 0u8;
    if castles.has(stm, shakmaty::CastlingSide::KingSide) { flags |= 1; }
    if castles.has(stm, shakmaty::CastlingSide::QueenSide) { flags |= 2; }
    if castles.has(opp, shakmaty::CastlingSide::KingSide) { flags |= 4; }
    if castles.has(opp, shakmaty::CastlingSide::QueenSide) { flags |= 8; }
    if pos.is_check() { flags |= 16; }

    let ep = match pos.ep_square(shakmaty::EnPassantMode::Legal) {
        Some(sq) => sq.file() as u8,
        None => 8u8,
    };
    (out, flags, ep)
}
