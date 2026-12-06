use serde::{Deserialize, Serialize};
use shakmaty::{san::San, Bitboard, Chess, Color, File, Move, Position, Rank, Role, Square};

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct MaterialSide {
    #[serde(rename = "P")]
    pub p: u8,
    #[serde(rename = "N")]
    pub n: u8,
    #[serde(rename = "B")]
    pub b: u8,
    #[serde(rename = "R")]
    pub r: u8,
    #[serde(rename = "Q")]
    pub q: u8,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct MaterialPair {
    pub white: MaterialSide,
    pub black: MaterialSide,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct SideFiles {
    pub white: Vec<String>,
    pub black: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct KingInfo {
    pub sq: String,
    pub shield: u8,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct KingPair {
    pub white: KingInfo,
    pub black: KingInfo,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct BoardFacts {
    pub material: MaterialPair,
    pub balance_pawns: i8,
    pub open_files: Vec<String>,
    pub half_open: SideFiles,
    pub isolated: SideFiles,
    pub doubled: SideFiles,
    pub passed: SideFiles,
    pub king: KingPair,
    pub en_prise: SideFiles,
}

fn file_char(f: File) -> String {
    match f {
        File::A => "a",
        File::B => "b",
        File::C => "c",
        File::D => "d",
        File::E => "e",
        File::F => "f",
        File::G => "g",
        File::H => "h",
    }
    .to_string()
}

fn piece_value(role: Role) -> u8 {
    match role {
        Role::Pawn => 1,
        Role::Knight | Role::Bishop => 3,
        Role::Rook => 5,
        Role::Queen => 9,
        Role::King => 100,
    }
}

fn piece_letter(role: Role) -> &'static str {
    match role {
        Role::Pawn => "",
        Role::Knight => "N",
        Role::Bishop => "B",
        Role::Rook => "R",
        Role::Queen => "Q",
        Role::King => "K",
    }
}

pub fn extract_facts(pos: &Chess) -> BoardFacts {
    let board = pos.board();
    let mut w_mat = MaterialSide { p: 0, n: 0, b: 0, r: 0, q: 0 };
    let mut b_mat = MaterialSide { p: 0, n: 0, b: 0, r: 0, q: 0 };

    let mut w_pawns_on_file = [0u8; 8];
    let mut b_pawns_on_file = [0u8; 8];
    let mut w_king_sq = Square::E1;
    let mut b_king_sq = Square::E8;

    for (sq, piece) in board.iter() {
        let f_idx = usize::from(sq.file());
        match (piece.color, piece.role) {
            (Color::White, Role::Pawn) => { w_mat.p += 1; w_pawns_on_file[f_idx] += 1; }
            (Color::White, Role::Knight) => w_mat.n += 1,
            (Color::White, Role::Bishop) => w_mat.b += 1,
            (Color::White, Role::Rook) => w_mat.r += 1,
            (Color::White, Role::Queen) => w_mat.q += 1,
            (Color::White, Role::King) => w_king_sq = sq,
            (Color::Black, Role::Pawn) => { b_mat.p += 1; b_pawns_on_file[f_idx] += 1; }
            (Color::Black, Role::Knight) => b_mat.n += 1,
            (Color::Black, Role::Bishop) => b_mat.b += 1,
            (Color::Black, Role::Rook) => b_mat.r += 1,
            (Color::Black, Role::Queen) => b_mat.q += 1,
            (Color::Black, Role::King) => b_king_sq = sq,
        }
    }

    let mut open_files = Vec::new();
    let mut half_open_w = Vec::new();
    let mut half_open_b = Vec::new();
    let mut doubled_w = Vec::new();
    let mut doubled_b = Vec::new();

    for f_idx in 0..8usize {
        let fc = file_char(File::new(f_idx as u32));
        let wp = w_pawns_on_file[f_idx];
        let bp = b_pawns_on_file[f_idx];
        if wp == 0 && bp == 0 {
            open_files.push(fc.clone());
        } else if wp == 0 && bp > 0 {
            half_open_w.push(fc.clone());
        } else if bp == 0 && wp > 0 {
            half_open_b.push(fc.clone());
        }
        if wp >= 2 {
            doubled_w.push(fc.clone());
        }
        if bp >= 2 {
            doubled_b.push(fc);
        }
    }

    let mut isolated_w = Vec::new();
    let mut isolated_b = Vec::new();
    let mut passed_w = Vec::new();
    let mut passed_b = Vec::new();

    let w_pawns_bb = board.by_color(Color::White) & board.by_role(Role::Pawn);
    let b_pawns_bb = board.by_color(Color::Black) & board.by_role(Role::Pawn);

    for sq in w_pawns_bb {
        let f_idx = usize::from(sq.file());
        let r_idx = usize::from(sq.rank());
        let adj_has = (f_idx > 0 && w_pawns_on_file[f_idx - 1] > 0)
            || (f_idx < 7 && w_pawns_on_file[f_idx + 1] > 0);
        if !adj_has {
            isolated_w.push(sq.to_string());
        }
        let mut is_passed = true;
        for df in -1i32..=1 {
            let nf = f_idx as i32 + df;
            if (0..8).contains(&nf) {
                for r in (r_idx + 1)..8 {
                    let check_sq = Square::from_coords(File::new(nf as u32), Rank::new(r as u32));
                    if b_pawns_bb.contains(check_sq) {
                        is_passed = false;
                        break;
                    }
                }
            }
            if !is_passed { break; }
        }
        if is_passed {
            passed_w.push(sq.to_string());
        }
    }

    for sq in b_pawns_bb {
        let f_idx = usize::from(sq.file());
        let r_idx = usize::from(sq.rank());
        let adj_has = (f_idx > 0 && b_pawns_on_file[f_idx - 1] > 0)
            || (f_idx < 7 && b_pawns_on_file[f_idx + 1] > 0);
        if !adj_has {
            isolated_b.push(sq.to_string());
        }
        let mut is_passed = true;
        for df in -1i32..=1 {
            let nf = f_idx as i32 + df;
            if (0..8).contains(&nf) {
                for r in 0..r_idx {
                    let check_sq = Square::from_coords(File::new(nf as u32), Rank::new(r as u32));
                    if w_pawns_bb.contains(check_sq) {
                        is_passed = false;
                        break;
                    }
                }
            }
            if !is_passed { break; }
        }
        if is_passed {
            passed_b.push(sq.to_string());
        }
    }

    let calc_shield = |king_sq: Square, color: Color, pawns_bb: Bitboard| -> u8 {
        let kf = king_sq.file() as i32;
        let kr = king_sq.rank() as i32;
        let dir = if color == Color::White { 1 } else { -1 };
        let mut shield = 0u8;
        for df in -1..=1 {
            let nf = kf + df;
            if !(0..8).contains(&nf) { continue; }
            let mut found = false;
            for step in 1..=2 {
                let nr = kr + dir * step;
                if (0..8).contains(&nr) {
                    let sq = Square::from_coords(File::new(nf as u32), Rank::new(nr as u32));
                    if pawns_bb.contains(sq) {
                        found = true;
                        break;
                    }
                }
            }
            if found { shield += 1; }
        }
        shield
    };

    let w_shield = calc_shield(w_king_sq, Color::White, w_pawns_bb);
    let b_shield = calc_shield(b_king_sq, Color::Black, b_pawns_bb);

    // En prise: attacked by enemy and (undefended or attacked by lower-value piece)
    let occupied = board.occupied();
    let mut en_prise_w = Vec::new();
    let mut en_prise_b = Vec::new();
    for (sq, piece) in board.iter() {
        if piece.role == Role::King { continue; }
        let attackers = board.attacks_to(sq, !piece.color, occupied);
        if attackers.is_empty() { continue; }
        let defenders = board.attacks_to(sq, piece.color, occupied);
        let my_val = piece_value(piece.role);
        let mut min_att_val = 100u8;
        for att_sq in attackers {
            if let Some(att_p) = board.piece_at(att_sq) {
                min_att_val = min_att_val.min(piece_value(att_p.role));
            }
        }
        if defenders.is_empty() || min_att_val < my_val {
            let label = format!("{}{}", piece_letter(piece.role), sq);
            if piece.color == Color::White {
                en_prise_w.push(label);
            } else {
                en_prise_b.push(label);
            }
        }
    }

    let balance_pawns = w_mat.p as i8 - b_mat.p as i8;

    BoardFacts {
        material: MaterialPair { white: w_mat, black: b_mat },
        balance_pawns,
        open_files,
        half_open: SideFiles { white: half_open_w, black: half_open_b },
        isolated: SideFiles { white: isolated_w, black: isolated_b },
        doubled: SideFiles { white: doubled_w, black: doubled_b },
        passed: SideFiles { white: passed_w, black: passed_b },
        king: KingPair {
            white: KingInfo { sq: w_king_sq.to_string(), shield: w_shield },
            black: KingInfo { sq: b_king_sq.to_string(), shield: b_shield },
        },
        en_prise: SideFiles { white: en_prise_w, black: en_prise_b },
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct StateDiffEvent {
    pub ply: usize,
    pub side: String,
    pub event: String,
    pub piece: String,
    pub sq: String,
}

fn role_name(role: Role) -> &'static str {
    match role {
        Role::Pawn => "pawn",
        Role::Knight => "knight",
        Role::Bishop => "bishop",
        Role::Rook => "rook",
        Role::Queen => "queen",
        Role::King => "king",
    }
}

/// Replay a SAN PV and emit capture events as `state_diff` plus net pawn material delta for side 0.
pub fn compute_state_diff(start_pos: &Chess, pv_san: &[String]) -> Result<(Vec<StateDiffEvent>, i32), String> {
    let mut pos = start_pos.clone();
    let side0 = pos.turn();
    let mut events = Vec::new();
    let mut delta_pawns: i32 = 0;

    for (idx, san_str) in pv_san.iter().enumerate() {
        let san: San = san_str
            .parse()
            .map_err(|e| format!("Invalid SAN '{}': {}", san_str, e))?;
        let mv = san
            .to_move(&pos)
            .map_err(|e| format!("Illegal SAN '{}': {}", san_str, e))?;

        match &mv {
            Move::Normal { to, capture: Some(cap_role), .. } => {
                let victim_color = !pos.turn();
                let side_str = if victim_color == Color::White { "White" } else { "Black" };
                events.push(StateDiffEvent {
                    ply: idx + 1,
                    side: side_str.to_string(),
                    event: "loses".to_string(),
                    piece: role_name(*cap_role).to_string(),
                    sq: to.to_string(),
                });
                let val = piece_value(*cap_role) as i32;
                if victim_color == side0 {
                    delta_pawns -= val;
                } else {
                    delta_pawns += val;
                }
            }
            Move::EnPassant { to, .. } => {
                let victim_color = !pos.turn();
                let side_str = if victim_color == Color::White { "White" } else { "Black" };
                let cap_sq = Square::from_coords(to.file(), pos.turn().fold_wb(Rank::Fifth, Rank::Fourth));
                events.push(StateDiffEvent {
                    ply: idx + 1,
                    side: side_str.to_string(),
                    event: "loses".to_string(),
                    piece: "pawn".to_string(),
                    sq: cap_sq.to_string(),
                });
                if victim_color == side0 {
                    delta_pawns -= 1;
                } else {
                    delta_pawns += 1;
                }
            }
            _ => {}
        }
        pos.play_unchecked(&mv);
    }

    Ok((events, delta_pawns))
}
