use once_cell::sync::Lazy;
use shakmaty::{Move, Role, Square};
use std::collections::HashMap;

pub const NUM_ACTIONS: usize = 1858;
pub const LEGAL_MASK_BYTES: usize = (NUM_ACTIONS + 7) / 8; // 233

static TUPLE_TO_ID: Lazy<HashMap<(u8, u8, u8), u16>> = Lazy::new(|| {
    let mut map = HashMap::with_capacity(NUM_ACTIONS);
    let mut aid: u16 = 0;

    // 1. Base moves (Queen rays + Knight jumps): 1,792 moves
    for src in 0u8..64 {
        let sr = (src / 8) as i8;
        let sf = (src % 8) as i8;
        for dst in 0u8..64 {
            if src == dst {
                continue;
            }
            let dr = (dst / 8) as i8;
            let df = (dst % 8) as i8;
            let rd = (dr - sr).abs();
            let fd = (df - sf).abs();
            let is_queen = sr == dr || sf == df || rd == fd;
            let is_knight = (rd == 2 && fd == 1) || (rd == 1 && fd == 2);
            if is_queen || is_knight {
                map.insert((src, dst, 0u8), aid);
                aid += 1;
            }
        }
    }
    debug_assert_eq!(aid, 1792);

    // 2. Underpromotions (rank 6 -> rank 7, |df| <= 1, promo in {1:N, 2:B, 3:R}): 66 moves
    for sf in 0i8..8 {
        let src = (6 * 8 + sf) as u8;
        for df in [sf - 1, sf, sf + 1] {
            if (0..8).contains(&df) {
                let dst = (7 * 8 + df) as u8;
                for pcode in [1u8, 2u8, 3u8] {
                    map.insert((src, dst, pcode), aid);
                    aid += 1;
                }
            }
        }
    }
    debug_assert_eq!(aid as usize, NUM_ACTIONS);
    map
});

#[inline]
pub fn flip_sq(sq: u8) -> u8 {
    sq ^ 56
}

#[inline]
pub fn move_to_action_id(mv: &Move, is_black_turn: bool) -> u16 {
    let (from_sq, to_sq, promo_role) = match mv {
        Move::Normal { from, to, promotion, .. } => (*from, *to, *promotion),
        Move::EnPassant { from, to } => (*from, *to, None),
        Move::Castle { king, rook } => {
            // Standard UCI king destination for castling
            let king_u8 = u8::from(*king);
            let rook_u8 = u8::from(*rook);
            let dst_u8 = if rook_u8 > king_u8 {
                king_u8 + 2
            } else {
                king_u8 - 2
            };
            (*king, Square::new(dst_u8 as u32), None)
        }
        Move::Put { .. } => unreachable!("Standard chess has no Put moves"),
    };

    let mut src = u8::from(from_sq);
    let mut dst = u8::from(to_sq);
    if is_black_turn {
        src = flip_sq(src);
        dst = flip_sq(dst);
    }

    let pcode: u8 = match promo_role {
        None | Some(Role::Queen) => 0,
        Some(Role::Knight) => 1,
        Some(Role::Bishop) => 2,
        Some(Role::Rook) => 3,
        _ => 0,
    };

    *TUPLE_TO_ID
        .get(&(src, dst, pcode))
        .expect("Valid chess move must exist in 1,858 action table")
}
