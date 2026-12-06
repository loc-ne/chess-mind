use std::collections::HashMap;
use serde::{Deserialize, Serialize};
use shakmaty::{File, Rank, Square};

pub const MOTIFS: [&str; 18] = [
    "fork",
    "pin",
    "skewer",
    "discoveredAttack",
    "doubleCheck",
    "deflection",
    "attraction",
    "clearance",
    "interference",
    "intermezzo",
    "quietMove",
    "xRayAttack",
    "trappedPiece",
    "hangingPiece",
    "sacrifice",
    "capturingDefender",
    "zugzwang",
    "backRankMate",
];

pub fn motif_index(token: &str) -> Option<usize> {
    let canonical = match token {
        "discoveredCheck" => "discoveredAttack",
        other => other,
    };
    MOTIFS.iter().position(|&m| m == canonical)
}

pub fn encode_motif_mask(themes: &str) -> u32 {
    let mut mask = 0u32;
    for tok in themes.split_whitespace() {
        if let Some(idx) = motif_index(tok) {
            mask |= 1u32 << idx;
        }
    }
    mask
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ActionVocab {
    pub actions: Vec<String>,
    #[serde(skip)]
    pub index: HashMap<String, i16>,
}

impl ActionVocab {
    /// Build the exact 1858-action canonical vocabulary (White-to-move).
    /// 1792 Queen/Knight moves + 66 underpromotions (n, b, r on rank 7 -> rank 8).
    pub fn build() -> Self {
        let mut actions = Vec::with_capacity(1858);

        let queen_dirs: [(i32, i32); 8] = [
            (1, 0),
            (-1, 0),
            (0, 1),
            (0, -1),
            (1, 1),
            (1, -1),
            (-1, 1),
            (-1, -1),
        ];
        let knight_deltas: [(i32, i32); 8] = [
            (2, 1),
            (2, -1),
            (-2, 1),
            (-2, -1),
            (1, 2),
            (1, -2),
            (-1, 2),
            (-1, -2),
        ];

        for from_idx in 0..64u32 {
            let from_sq = Square::new(from_idx);
            let fx = from_sq.file() as i32;
            let fy = from_sq.rank() as i32;

            // Queen rays
            for (dx, dy) in queen_dirs {
                for step in 1..8 {
                    let tx = fx + dx * step;
                    let ty = fy + dy * step;
                    if (0..8).contains(&tx) && (0..8).contains(&ty) {
                        let to_sq = Square::from_coords(
                            File::new(tx as u32),
                            Rank::new(ty as u32),
                        );
                        actions.push(format!("{}{}", from_sq, to_sq));
                    }
                }
            }

            // Knight jumps
            for (dx, dy) in knight_deltas {
                let tx = fx + dx;
                let ty = fy + dy;
                if (0..8).contains(&tx) && (0..8).contains(&ty) {
                    let to_sq = Square::from_coords(
                        File::new(tx as u32),
                        Rank::new(ty as u32),
                    );
                    actions.push(format!("{}{}", from_sq, to_sq));
                }
            }
        }

        // 66 underpromotions: rank 7 (index 6) -> rank 8 (index 7)
        for fx in 0..8i32 {
            let from_sq = Square::from_coords(File::new(fx as u32), Rank::Seventh);
            for df in [-1i32, 0, 1] {
                let tx = fx + df;
                if (0..8).contains(&tx) {
                    let to_sq = Square::from_coords(File::new(tx as u32), Rank::Eighth);
                    for promo in ['n', 'b', 'r'] {
                        actions.push(format!("{}{}{}", from_sq, to_sq, promo));
                    }
                }
            }
        }

        assert_eq!(actions.len(), 1858, "Action space must be exactly 1858");

        let mut index = HashMap::with_capacity(1858);
        for (i, a) in actions.iter().enumerate() {
            index.insert(a.clone(), i as i16);
        }

        Self { actions, index }
    }

    /// Map a canonical UCI move string (e.g. "e2e4", "e7e8q", "e7e8n") to action id in 0..1858.
    pub fn get_id(&self, uci_str: &str) -> Option<i16> {
        if let Some(&id) = self.index.get(uci_str) {
            return Some(id);
        }
        // Queen promotion maps to the base move without 'q'
        if uci_str.len() == 5 && uci_str.ends_with('q') {
            return self.index.get(&uci_str[..4]).copied();
        }
        None
    }
}
