use chessmind_core::canonical::{
    canonicalize_position, compute_phase, compute_pk_hash, fen_to_canonical_string,
    move_to_standard_uci, parse_fen_chess960, split_bucket,
};
use chessmind_core::features::{compute_state_diff, extract_facts};
use chessmind_core::verifier::{verify_b2_sample, CounterfactualToolOutput, HypotheticalEval, MoveEval};
use chessmind_core::vocab::{encode_motif_mask, motif_index, ActionVocab, MOTIFS};
use chessmind_core::wdl::{cp_to_wdl, mate_to_wdl};
use shakmaty::{Chess, Position};

#[test]
fn test_vocab_1858_and_10k_random_positions() {
    let vocab = ActionVocab::build();
    assert_eq!(vocab.actions.len(), 1858);

    // 18 motifs + alias
    assert_eq!(MOTIFS.len(), 18);
    assert_eq!(motif_index("discoveredCheck"), motif_index("discoveredAttack"));
    assert_ne!(encode_motif_mask("discoveredCheck"), 0);
    assert_eq!(encode_motif_mask("discoveredCheck"), encode_motif_mask("discoveredAttack"));

    // Generate 10,000 reachable legal positions via deterministic LCG playouts
    let mut seed: u64 = 20261206;
    let mut next_rand = || -> usize {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (seed >> 33) as usize
    };

    let mut pos = Chess::default();
    let mut tested = 0usize;
    while tested < 10_000 {
        let legals = pos.legal_moves();
        if legals.is_empty() || pos.is_insufficient_material() {
            pos = Chess::default();
            continue;
        }
        let (canon, flipped) = canonicalize_position(&pos);
        let canon_legals = canon.legal_moves();
        assert_eq!(legals.len(), canon_legals.len(), "Canonical must preserve legal move count");

        for m in &legals {
            let uci_canon = move_to_standard_uci(m, flipped).to_string();
            assert!(
                vocab.get_id(&uci_canon).is_some(),
                "Legal move {} (from {:?}) missing from 1858 vocab! FEN={}",
                uci_canon,
                m,
                fen_to_canonical_string(&canon)
            );
        }

        let pick = next_rand() % legals.len();
        pos.play_unchecked(&legals[pick]);
        tested += 1;
    }
}

#[test]
fn test_canonical_en_passant_and_castling() {
    // Black to move with legal en passant available on e3 (black pawn on d4) and castling rights
    let fen = "r3k2r/ppp1pppp/8/8/3pP3/8/PPPP1PPP/R3K2R b KQkq e3 0 1";
    let pos = parse_fen_chess960(fen).unwrap();
    let (canon, flipped) = canonicalize_position(&pos);
    assert!(flipped);
    let canon_fen = fen_to_canonical_string(&canon);
    assert!(canon_fen.contains(" w KQkq e6 0 1"), "Got: {}", canon_fen);
    let _ = compute_pk_hash(&canon);
    let _ = split_bucket("chessmind-v3", compute_pk_hash(&canon));
}

#[test]
fn test_chess960_castling_uci_normalization() {
    let fen = "r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1";
    let pos = parse_fen_chess960(fen).unwrap();
    let legals = pos.legal_moves();
    let castle_k = legals.iter().find(|m| m.is_castle() && m.to_uci(shakmaty::CastlingMode::Chess960).to_string() == "e1h1").unwrap();
    let std_uci = move_to_standard_uci(castle_k, false).to_string();
    assert_eq!(std_uci, "e1g1");
}

#[test]
fn test_wdl_sums_to_one() {
    for cp in (-1000..=1000).step_by(25) {
        let [w, d, l] = cp_to_wdl(cp);
        let s = w + d + l;
        assert!((s - 1.0).abs() < 1e-5, "WDL sum={} at cp={}", s, cp);
    }
    let [mw, md, ml] = mate_to_wdl(3);
    assert!((mw + md + ml - 1.0).abs() < 1e-5);
}

#[test]
fn test_section_5_and_6_2_example() {
    let fen = "r1bq1rk1/pp2bppp/2n1pn2/3p4/2PP4/2N1PN2/PP2BPPP/R1BQ1RK1 w - - 0 9";
    let pos = parse_fen_chess960(fen).unwrap();
    let (phase, p_mat, pawns) = compute_phase(&pos);
    assert_eq!(p_mat, 24);
    assert_eq!(pawns, 15);
    assert_eq!(phase, 0); // Opening

    let facts = extract_facts(&pos);
    assert_eq!(facts.balance_pawns, 1);
    assert_eq!(facts.half_open.black, vec!["c"]);
    assert_eq!(facts.king.white.sq, "g1");
    assert_eq!(facts.king.white.shield, 3);
    assert_eq!(facts.king.black.sq, "g8");
    assert_eq!(facts.king.black.shield, 3);
    assert!(facts.en_prise.white.is_empty());
    assert!(facts.en_prise.black.is_empty());

    let pv_san: Vec<String> = ["e4", "dxe4", "Ng5", "Nxd4", "Ngxe4", "Nxe4", "Nxe4", "b6"]
        .iter()
        .map(|s| s.to_string())
        .collect();
    let (diff, delta) = compute_state_diff(&pos, &pv_san).unwrap();
    assert_eq!(delta, -1);
    assert_eq!(diff.len(), 5);

    let tool_out = CounterfactualToolOutput {
        side_to_move: "White".into(),
        engine: "stockfish-19".into(),
        nnue: "nn-1a298aa575a0.nnue".into(),
        depth: 20,
        best: MoveEval { san: "b3".into(), eval_cp: 207 },
        planned: MoveEval { san: "Na4".into(), eval_cp: 145 },
        hypothetical: HypotheticalEval {
            san: "e4".into(),
            eval_cp: -47,
            pv_san,
            refutation_is_forced: false,
            refutation_gap_cp: 78,
            material_delta_pawns: -1,
        },
        state_diff: diff,
    };
    let prompt = "<BOARD_TOKENS> Nếu tôi đẩy tốt e4 thay vì đi Na4 thì có ổn không?";
    let reply = "Không nên. Đẩy e4 làm đánh giá thế cờ tụt xuống -0.47, kém xa Na4 (+1.45) và b3 (+2.07).";
    verify_b2_sample(&pos, prompt, &tool_out, reply).unwrap();
}
