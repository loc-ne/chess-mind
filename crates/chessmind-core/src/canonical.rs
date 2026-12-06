use shakmaty::{
    fen::Fen, uci::UciMove, Bitboard, Board, CastlingMode, Chess, Color, EnPassantMode, Piece,
    Position, Role, Setup, Square,
};

/// Flip square vertically (rank 0..7 -> 7..0): sq ^ 56
#[inline]
pub fn flip_square(sq: Square) -> Square {
    Square::new(u32::from(sq) ^ 56)
}

/// Flip a UCI move vertically if Black was to move, and normalize standard castling.
pub fn canonicalize_uci(uci: &UciMove, flipped: bool) -> UciMove {
    match *uci {
        UciMove::Normal {
            from,
            to,
            promotion,
        } => {
            let f = if flipped { flip_square(from) } else { from };
            let t = if flipped { flip_square(to) } else { to };
            UciMove::Normal {
                from: f,
                to: t,
                promotion,
            }
        }
        UciMove::Put { role, to } => {
            let t = if flipped { flip_square(to) } else { to };
            UciMove::Put { role, to: t }
        }
        UciMove::Null => UciMove::Null,
    }
}

/// Convert a Move (possibly Chess960 castling) to standard UCI string (e.g. e1h1 -> e1g1).
pub fn move_to_standard_uci(m: &shakmaty::Move, flipped: bool) -> UciMove {
    let raw = match *m {
        shakmaty::Move::Castle { king, rook } => {
            let king_file = king.file();
            let rook_file = rook.file();
            let to_file = if rook_file > king_file {
                shakmaty::File::G
            } else {
                shakmaty::File::C
            };
            let to_sq = Square::from_coords(to_file, king.rank());
            UciMove::Normal {
                from: king,
                to: to_sq,
                promotion: None,
            }
        }
        _ => m.to_uci(CastlingMode::Standard),
    };
    canonicalize_uci(&raw, flipped)
}

/// Canonicalize position: if Black to move, flip ranks, swap colors, set turn to White.
/// Clock is always reset to 0 1.
pub fn canonicalize_position(pos: &Chess) -> (Chess, bool) {
    if pos.turn() == Color::White {
        let mut setup = pos.clone().into_setup(EnPassantMode::Legal);
        setup.halfmoves = 0;
        setup.fullmoves = std::num::NonZeroU32::new(1).unwrap();
        let norm = setup
            .position::<Chess>(CastlingMode::Chess960)
            .unwrap_or_else(|_| pos.clone());
        return (norm, false);
    }

    let mut new_board = Board::empty();
    for (sq, piece) in pos.board().iter() {
        new_board.set_piece_at(
            flip_square(sq),
            Piece {
                color: !piece.color,
                role: piece.role,
            },
        );
    }

    let mut new_castling = Bitboard::EMPTY;
    for color in [Color::White, Color::Black] {
        for side in [shakmaty::CastlingSide::KingSide, shakmaty::CastlingSide::QueenSide] {
            if let Some(sq) = pos.castles().rook(color, side) {
                new_castling.add(flip_square(sq));
            }
        }
    }

    let new_ep = pos.ep_square(EnPassantMode::Legal).map(flip_square);

    let setup = Setup {
        board: new_board,
        turn: Color::White,
        castling_rights: new_castling,
        ep_square: new_ep,
        halfmoves: 0,
        fullmoves: std::num::NonZeroU32::new(1).unwrap(),
        ..Setup::default()
    };

    let canon = setup
        .position::<Chess>(CastlingMode::Chess960)
        .expect("Canonicalized legal position must remain valid");
    (canon, true)
}

pub fn fen_to_canonical_string(pos: &Chess) -> String {
    let fen = Fen::from_position(pos.clone(), EnPassantMode::Legal);
    format!("{}", fen)
}

/// Parse FEN (supporting Chess960 castling) into Chess.
pub fn parse_fen_chess960(fen_str: &str) -> Result<Chess, String> {
    let fen: Fen = fen_str
        .parse()
        .map_err(|e| format!("Invalid FEN '{}': {}", fen_str, e))?;
    fen.into_position::<Chess>(CastlingMode::Chess960)
        .map_err(|e| format!("Illegal position '{}': {}", fen_str, e))
}

/// 64 tokens: 0 = empty, 1..6 = White P,N,B,R,Q,K, 7..12 = Black P,N,B,R,Q,K.
pub fn board_tokens(pos: &Chess) -> Vec<u8> {
    let mut tokens = vec![0u8; 64];
    for (sq, piece) in pos.board().iter() {
        let base = match piece.role {
            Role::Pawn => 1,
            Role::Knight => 2,
            Role::Bishop => 3,
            Role::Rook => 4,
            Role::Queen => 5,
            Role::King => 6,
        };
        let val = if piece.color == Color::White {
            base
        } else {
            base + 6
        };
        tokens[usize::from(sq)] = val;
    }
    tokens
}

/// Packed uint8: bits 0..3 = castling (WK, WQ, BK, BQ), bit 4 = has_ep, bits 5..7 = ep_file.
pub fn castling_ep_byte(pos: &Chess) -> u8 {
    let mut b = 0u8;
    let castles = pos.castles();
    if castles.has(Color::White, shakmaty::CastlingSide::KingSide) {
        b |= 1 << 0;
    }
    if castles.has(Color::White, shakmaty::CastlingSide::QueenSide) {
        b |= 1 << 1;
    }
    if castles.has(Color::Black, shakmaty::CastlingSide::KingSide) {
        b |= 1 << 2;
    }
    if castles.has(Color::Black, shakmaty::CastlingSide::QueenSide) {
        b |= 1 << 3;
    }
    if let Some(ep) = pos.ep_square(EnPassantMode::Legal) {
        b |= 1 << 4;
        b |= ((u32::from(ep.file()) as u8) & 0x07) << 5;
    }
    b
}

/// FNV-1a 64-bit hash helper
#[inline]
pub fn fnv1a_64(bytes: &[u8]) -> u64 {
    let mut h: u64 = 0xcbf29ce484222325;
    for &b in bytes {
        h ^= b as u64;
        h = h.wrapping_mul(0x100000001b3);
    }
    h
}

/// pk_hash = 64-bit hash of Pawns + Kings positions (on canonical board).
pub fn compute_pk_hash(canon: &Chess) -> u64 {
    let mut buf = [0u8; 64];
    for (sq, piece) in canon.board().iter() {
        let code = match (piece.color, piece.role) {
            (Color::White, Role::Pawn) => 1,
            (Color::Black, Role::Pawn) => 2,
            (Color::White, Role::King) => 3,
            (Color::Black, Role::King) => 4,
            _ => 0,
        };
        buf[usize::from(sq)] = code;
    }
    fnv1a_64(&buf)
}

/// Split bucket in 0..1000 using salt + pk_hash.
pub fn split_bucket(salt: &str, pk_hash: u64) -> u64 {
    let mut data = Vec::with_capacity(salt.len() + 8);
    data.extend_from_slice(salt.as_bytes());
    data.extend_from_slice(&pk_hash.to_le_bytes());
    fnv1a_64(&data) % 1000
}

pub fn split_name(bucket: u64) -> &'static str {
    if bucket < 950 {
        "train"
    } else if bucket < 975 {
        "val"
    } else {
        "test"
    }
}

/// Phase calculation: P = 4*Q + 2*R + B + N (max 24).
/// 0 = Opening (P >= 22 && pawns >= 14), 2 = Endgame (P <= 10), 1 = Middlegame.
pub fn compute_phase(pos: &Chess) -> (u8, u32, u32) {
    let mut p_mat = 0u32;
    let mut pawns = 0u32;
    for (_sq, piece) in pos.board().iter() {
        match piece.role {
            Role::Queen => p_mat += 4,
            Role::Rook => p_mat += 2,
            Role::Bishop | Role::Knight => p_mat += 1,
            Role::Pawn => pawns += 1,
            Role::King => {}
        }
    }
    let phase = if p_mat >= 22 && pawns >= 14 {
        0
    } else if p_mat <= 10 {
        2
    } else {
        1
    };
    (phase, p_mat, pawns)
}
