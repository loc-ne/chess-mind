use std::collections::{HashMap, HashSet};
use std::fs::File;
use std::io::{BufRead, BufReader, BufWriter, Write};

use chessmind_core::canonical::parse_fen_chess960;
use chessmind_core::features::{extract_facts, BoardFacts};

use crate::schema::{read_parquet_rows, write_parquet_rows, DatasetARow};

pub fn run_merge_split() -> Result<(), Box<dyn std::error::Error>> {
    let mut all_rows: Vec<DatasetARow> = Vec::new();
    if std::path::Path::new("output/a_eval.parquet").exists() {
        let ev = read_parquet_rows("output/a_eval.parquet")?;
        println!("Loaded {} rows from output/a_eval.parquet", ev.len());
        all_rows.extend(ev);
    }
    if std::path::Path::new("output/a_puzzle.parquet").exists() {
        let pz = read_parquet_rows("output/a_puzzle.parquet")?;
        println!("Loaded {} rows from output/a_puzzle.parquet", pz.len());
        all_rows.extend(pz);
    }

    // Load Dataset C exclusions
    let mut c_fens: HashSet<String> = HashSet::new();
    if let Ok(f) = File::open("output/c_fens.txt") {
        for l in BufReader::new(f).lines() {
            c_fens.insert(l?);
        }
    }
    let mut c_game_ids: HashSet<String> = HashSet::new();
    if let Ok(f) = File::open("output/c_game_ids.txt") {
        for l in BufReader::new(f).lines() {
            c_game_ids.insert(l?);
        }
    }

    // Load puzzle -> GameId map and collect GameIds in val/test/C
    let mut puz_to_gid: HashMap<String, String> = HashMap::new();
    let mut forbidden_train_gids: HashSet<String> = c_game_ids;
    if let Ok(f) = File::open("output/puzzle_game_ids.tsv") {
        for l in BufReader::new(f).lines() {
            let line = l?;
            let parts: Vec<&str> = line.split('\t').collect();
            if parts.len() >= 4 {
                let pid = parts[0].to_string();
                let gid = parts[1].to_string();
                let split = parts[3];
                if !gid.is_empty() {
                    if split == "val" || split == "test" {
                        forbidden_train_gids.insert(gid.clone());
                    }
                    puz_to_gid.insert(pid, gid);
                }
            }
        }
    }

    let mut seen_fens: HashSet<String> = HashSet::with_capacity(all_rows.len());
    let mut pk_counts: HashMap<u64, usize> = HashMap::new();
    let mut merged: Vec<DatasetARow> = Vec::with_capacity(all_rows.len());
    let mut dropped_c = 0usize;
    let mut dropped_gid = 0usize;
    let mut dropped_dup = 0usize;
    let mut dropped_cap = 0usize;

    for r in all_rows {
        if c_fens.contains(&r.fen_canonical) {
            dropped_c += 1;
            continue;
        }
        if r.source == "puzzle" && r.split == "train" {
            if let Some(gid) = puz_to_gid.get(&r.puzzle_id) {
                if forbidden_train_gids.contains(gid) {
                    dropped_gid += 1;
                    continue;
                }
            }
        }
        if !seen_fens.insert(r.fen_canonical.clone()) {
            dropped_dup += 1;
            continue;
        }
        let cnt = pk_counts.entry(r.pk_hash).or_insert(0);
        if *cnt >= 20 {
            dropped_cap += 1;
            continue;
        }
        *cnt += 1;
        merged.push(r);
    }

    println!(
        "Merged {} rows (dropped: C={}, GameId_purge={}, dedup={}, pk_cap={})",
        merged.len(),
        dropped_c,
        dropped_gid,
        dropped_dup,
        dropped_cap
    );

    // Export A.train FENs for B1 generation
    let mut train_w = BufWriter::new(File::create("output/a_train_fens.tsv")?);
    for r in &merged {
        if r.split == "train" {
            writeln!(train_w, "{}\t{}", r.fen_canonical, r.phase)?;
        }
    }
    train_w.flush()?;

    write_parquet_rows("output/chess_encoder_multitask.parquet", &merged)?;
    println!("Wrote output/chess_encoder_multitask.parquet");
    Ok(())
}

pub fn run_audit() -> Result<(), Box<dyn std::error::Error>> {
    let rows = read_parquet_rows("output/chess_encoder_multitask.parquet")?;
    let mut c_fens: HashSet<String> = HashSet::new();
    if let Ok(f) = File::open("output/c_fens.txt") {
        for l in BufReader::new(f).lines() {
            c_fens.insert(l?);
        }
    }

    let mut split_pks: [HashSet<u64>; 3] = [HashSet::new(), HashSet::new(), HashSet::new()];
    let mut split_counts = [0usize; 3];
    let mut phase_counts = [0usize; 3];
    let mut c_overlap = 0usize;
    let mut wdl_err = 0usize;
    let mut pol_err = 0usize;

    for r in &rows {
        if c_fens.contains(&r.fen_canonical) {
            c_overlap += 1;
        }
        let s_idx = match r.split.as_str() {
            "train" => 0,
            "val" => 1,
            _ => 2,
        };
        split_counts[s_idx] += 1;
        split_pks[s_idx].insert(r.pk_hash);
        if (r.phase as usize) < 3 {
            phase_counts[r.phase as usize] += 1;
        }
        if r.has_wdl {
            let sum: f32 = r.wdl.iter().sum();
            if (sum - 1.0).abs() > 1e-4 {
                wdl_err += 1;
            }
        }
        if r.has_policy {
            let sum: f32 = r.policy_probs.iter().sum();
            if (sum - 1.0).abs() > 1e-4 {
                pol_err += 1;
            }
        }
    }

    let tv_overlap = split_pks[0].intersection(&split_pks[1]).count();
    let tt_overlap = split_pks[0].intersection(&split_pks[2]).count();
    let vt_overlap = split_pks[1].intersection(&split_pks[2]).count();

    println!("=== AUDIT REPORT (N = {}) ===", rows.len());
    println!("  Splits: train={}, val={}, test={}", split_counts[0], split_counts[1], split_counts[2]);
    println!("  Phases: Open={}, Mid={}, End={}", phase_counts[0], phase_counts[1], phase_counts[2]);
    println!("  pk_hash overlap: train-val={}, train-test={}, val-test={}", tv_overlap, tt_overlap, vt_overlap);
    println!("  C overlap: {}", c_overlap);
    println!("  WDL sum errors: {}, Policy sum errors: {}", wdl_err, pol_err);

    if tv_overlap + tt_overlap + vt_overlap + c_overlap + wdl_err + pol_err > 0 {
        return Err("Audit failed: non-zero leakage or label error".into());
    }
    println!("AUDIT PASSED 100% (ZERO LEAKAGE)");
    Ok(())
}

fn format_b1_vi(facts: &BoardFacts, variant: usize) -> String {
    let w = &facts.material.white;
    let b = &facts.material.black;
    let bal = match facts.balance_pawns {
        0 => format!("Hai bên cân bằng về số tốt (mỗi bên {} tốt)", w.p),
        d if d > 0 => format!("Trắng hơn {} tốt ({} tốt so với {} tốt)", d, w.p, b.p),
        d => format!("Đen hơn {} tốt ({} tốt so với {} tốt)", -d, b.p, w.p),
    };
    let mat_desc = format!(
        "Vật chất: Trắng có {} Hậu, {} Xe, {} Tượng, {} Mã; Đen có {} Hậu, {} Xe, {} Tượng, {} Mã.",
        w.q, w.r, w.b, w.n, b.q, b.r, b.b, b.n
    );

    let open_desc = if facts.open_files.is_empty() {
        "Không có cột mở hoàn toàn.".to_string()
    } else {
        format!("Cột mở hoàn toàn: {}.", facts.open_files.join(", "))
    };
    let half_w = if facts.half_open.white.is_empty() { "không có".to_string() } else { facts.half_open.white.join(", ") };
    let half_b = if facts.half_open.black.is_empty() { "không có".to_string() } else { facts.half_open.black.join(", ") };
    let half_desc = format!("Cột nửa mở — Trắng: {}; Đen: {}.", half_w, half_b);

    let pawn_struct = format!(
        "Cấu trúc tốt: tốt cô lập [Trắng: {}, Đen: {}]; tốt chồng [Trắng: {}, Đen: {}]; tốt thông [Trắng: {}, Đen: {}].",
        if facts.isolated.white.is_empty() { "không" } else { "có" }.to_string()
            + &if facts.isolated.white.is_empty() { String::new() } else { format!(" ({})", facts.isolated.white.join(", ")) },
        if facts.isolated.black.is_empty() { "không".to_string() } else { facts.isolated.black.join(", ") },
        if facts.doubled.white.is_empty() { "không".to_string() } else { facts.doubled.white.join(", ") },
        if facts.doubled.black.is_empty() { "không".to_string() } else { facts.doubled.black.join(", ") },
        if facts.passed.white.is_empty() { "không".to_string() } else { facts.passed.white.join(", ") },
        if facts.passed.black.is_empty() { "không".to_string() } else { facts.passed.black.join(", ") },
    );

    let king = format!(
        "An toàn vua: Vua Trắng ở {} ({} tốt che chắn), Vua Đen ở {} ({} tốt che chắn).",
        facts.king.white.sq, facts.king.white.shield, facts.king.black.sq, facts.king.black.shield
    );
    let ep = if facts.en_prise.white.is_empty() && facts.en_prise.black.is_empty() {
        "Hiện không có quân nào bị đe dọa trực tiếp (en prise).".to_string()
    } else {
        format!(
            "Quân đang bị đe dọa: Trắng [{}], Đen [{}].",
            if facts.en_prise.white.is_empty() { "không".to_string() } else { facts.en_prise.white.join(", ") },
            if facts.en_prise.black.is_empty() { "không".to_string() } else { facts.en_prise.black.join(", ") },
        )
    };

    match variant % 3 {
        0 => format!("{}. {} {} {} {} {} {}", bal, mat_desc, open_desc, half_desc, pawn_struct, king, ep),
        1 => format!("{} {}. {} {} {} {} {}", mat_desc, bal, pawn_struct, open_desc, half_desc, king, ep),
        _ => format!("{} {} {} {}. {} {} {}", king, ep, bal, mat_desc, open_desc, half_desc, pawn_struct),
    }
}

fn format_b1_en(facts: &BoardFacts, variant: usize) -> String {
    let w = &facts.material.white;
    let b = &facts.material.black;
    let bal = match facts.balance_pawns {
        0 => format!("Pawns are equal ({} vs {})", w.p, b.p),
        d if d > 0 => format!("White is up {} pawn(s) ({} vs {})", d, w.p, b.p),
        d => format!("Black is up {} pawn(s) ({} vs {})", -d, b.p, w.p),
    };
    let open = if facts.open_files.is_empty() {
        "No fully open files.".to_string()
    } else {
        format!("Open files: {}.", facts.open_files.join(", "))
    };
    let half = format!(
        "Half-open files — White: {}, Black: {}.",
        if facts.half_open.white.is_empty() { "none".to_string() } else { facts.half_open.white.join(", ") },
        if facts.half_open.black.is_empty() { "none".to_string() } else { facts.half_open.black.join(", ") },
    );
    let pstruct = format!(
        "Pawn structure — isolated (W: {}, B: {}), doubled (W: {}, B: {}), passed (W: {}, B: {}).",
        if facts.isolated.white.is_empty() { "none".to_string() } else { facts.isolated.white.join(", ") },
        if facts.isolated.black.is_empty() { "none".to_string() } else { facts.isolated.black.join(", ") },
        if facts.doubled.white.is_empty() { "none".to_string() } else { facts.doubled.white.join(", ") },
        if facts.doubled.black.is_empty() { "none".to_string() } else { facts.doubled.black.join(", ") },
        if facts.passed.white.is_empty() { "none".to_string() } else { facts.passed.white.join(", ") },
        if facts.passed.black.is_empty() { "none".to_string() } else { facts.passed.black.join(", ") },
    );
    let king = format!(
        "King safety: White on {} (shield {}), Black on {} (shield {}).",
        facts.king.white.sq, facts.king.white.shield, facts.king.black.sq, facts.king.black.shield
    );
    let ep = if facts.en_prise.white.is_empty() && facts.en_prise.black.is_empty() {
        "No pieces are currently en prise.".to_string()
    } else {
        format!(
            "En prise pieces — White: [{}], Black: [{}].",
            if facts.en_prise.white.is_empty() { "none".to_string() } else { facts.en_prise.white.join(", ") },
            if facts.en_prise.black.is_empty() { "none".to_string() } else { facts.en_prise.black.join(", ") },
        )
    };
    if variant % 2 == 0 {
        format!("{}. Material: W(Q{} R{} B{} N{}) vs B(Q{} R{} B{} N{}). {} {} {} {} {}", bal, w.q, w.r, w.b, w.n, b.q, b.r, b.b, b.n, open, half, pstruct, king, ep)
    } else {
        format!("{} {} {}. Material: W(Q{} R{} B{} N{}) vs B(Q{} R{} B{} N{}). {} {} {}", king, ep, bal, w.q, w.r, w.b, w.n, b.q, b.r, b.b, b.n, open, half, pstruct)
    }
}

fn role_vi(r: shakmaty::Role) -> &'static str {
    match r {
        shakmaty::Role::Pawn => "Tốt",
        shakmaty::Role::Knight => "Mã",
        shakmaty::Role::Bishop => "Tượng",
        shakmaty::Role::Rook => "Xe",
        shakmaty::Role::Queen => "Hậu",
        shakmaty::Role::King => "Vua",
    }
}

fn role_en(r: shakmaty::Role) -> &'static str {
    match r {
        shakmaty::Role::Pawn => "Pawn",
        shakmaty::Role::Knight => "Knight",
        shakmaty::Role::Bishop => "Bishop",
        shakmaty::Role::Rook => "Rook",
        shakmaty::Role::Queen => "Queen",
        shakmaty::Role::King => "King",
    }
}

fn motif_vi(m: &str) -> &str {
    match m {
        "fork" => "đòn chĩa đôi (fork)",
        "pin" => "đòn ghim (pin)",
        "skewer" => "đòn xiên (skewer)",
        "discoveredAttack" => "tấn công mở (discoveredAttack)",
        "doubleCheck" => "chiếu đôi (doubleCheck)",
        "deflection" => "đánh lạc hướng (deflection)",
        "attraction" => "thu hút quân (attraction)",
        "clearance" => "dọn đường (clearance)",
        "interference" => "cắt đường (interference)",
        "intermezzo" => "nước trung gian (intermezzo)",
        "quietMove" => "nước yên lặng (quietMove)",
        "xRayAttack" => "tấn công xuyên thấu (xRayAttack)",
        "trappedPiece" => "bắt quân bị kẹt (trappedPiece)",
        "hangingPiece" => "ăn quân treo (hangingPiece)",
        "sacrifice" => "thí quân (sacrifice)",
        "capturingDefender" => "tiêu diệt quân phòng ngự (capturingDefender)",
        "zugzwang" => "ép bí nước đi (zugzwang)",
        "backRankMate" => "chiếu hết hàng cuối (backRankMate)",
        _ => m,
    }
}

pub fn run_gen_b1(target: usize) -> Result<(), Box<dyn std::error::Error>> {
    use chessmind_core::vocab::MOTIFS;
    use shakmaty::{Color, Position, Role, Square};

    let f = File::open("output/a_train_fens.tsv")?;
    let mut by_phase: [Vec<String>; 3] = [Vec::new(), Vec::new(), Vec::new()];
    let start_fen = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1";
    for l in BufReader::new(f).lines() {
        let line = l?;
        let parts: Vec<&str> = line.split('\t').collect();
        if parts.len() >= 2 && parts[0] != start_fen {
            let p: usize = parts[1].parse().unwrap_or(1);
            if p < 3 && by_phase[p].len() < target / 3 + 2000 {
                by_phase[p].push(parts[0].to_string());
            }
        }
    }

    // Load train puzzles for Motif positive samples
    let mut motif_puzzles: Vec<(String, u32)> = Vec::new();
    if std::path::Path::new("output/a_puzzle.parquet").exists() {
        let puz_rows = read_parquet_rows("output/a_puzzle.parquet")?;
        for r in puz_rows {
            if r.split == "train" && r.has_motif && r.motif_mask != 0 {
                motif_puzzles.push((r.fen_canonical, r.motif_mask));
            }
        }
    }

    // Pool of eval FENs for 50% full desc (40k), 25% focused QA (20k), and 25% negative motifs (5k)
    let mut eval_pool: Vec<String> = Vec::with_capacity(target);
    let max_len = by_phase.iter().map(|v| v.len()).max().unwrap_or(0);
    for i in 0..max_len {
        for p in 0..3 {
            if i < by_phase[p].len() {
                eval_pool.push(by_phase[p][i].clone());
            }
        }
    }

    let n_full = target / 2; // 50% = 40,000
    let n_focused = target / 4; // 25% = 20,000 (incl. 5,000 pure coord reading)
    let n_motif = target - n_full - n_focused; // 25% = 20,000 (75% pos, 25% neg)
    let n_coord = n_focused / 4; // 5,000 pure coordinate reading
    let n_motif_pos = (n_motif * 3) / 4; // 15,000 positive
    let n_motif_neg = n_motif - n_motif_pos; // 5,000 negative

    let vi_prompts = [
        "<board><BOARD_TOKENS></board> Lượt đi: Trắng. Hãy phân tích cấu trúc bàn cờ hiện tại: vật chất, cấu trúc tốt, cột mở và an toàn của vua.",
        "<board><BOARD_TOKENS></board> Lượt đi: Trắng. Đánh giá thế cờ này về tương quan lực lượng, tốt yếu/tốt thông, cột mở và các quân đang bị đe dọa.",
        "<board><BOARD_TOKENS></board> Lượt đi: Trắng. Mô tả chi tiết các đặc trưng chiến lược trên bàn cờ hiện tại (vật chất, tốt, vua, quân treo).",
    ];
    let en_prompts = [
        "<board><BOARD_TOKENS></board> Side to move: White. Analyze the current board structure: material, pawn structure, open files, and king safety.",
        "<board><BOARD_TOKENS></board> Side to move: White. Describe the positional features of this position, including pawns, files, king shields, and hanging pieces.",
    ];

    let mut out_w = BufWriter::new(File::create("output/llm_stage1_alignment.jsonl")?);
    let mut id_counter = 1usize;
    let mut eval_idx = 0usize;

    // 1. 50% Full Structural Descriptions (40,000)
    for _ in 0..n_full {
        if eval_idx >= eval_pool.len() { break; }
        let fen = &eval_pool[eval_idx];
        eval_idx += 1;
        let Ok(pos) = parse_fen_chess960(fen) else { continue };
        let facts = extract_facts(&pos);
        let is_en = id_counter % 5 == 0;
        let (lang, prompt, response) = if is_en {
            ("en", en_prompts[id_counter % en_prompts.len()], format_b1_en(&facts, id_counter))
        } else {
            ("vi", vi_prompts[id_counter % vi_prompts.len()], format_b1_vi(&facts, id_counter))
        };
        assert!(response.contains(&facts.king.white.sq) && response.contains(&facts.king.black.sq));
        writeln!(out_w, "{}", serde_json::json!({
            "id": format!("align_{:06}", id_counter),
            "task": "full_structure",
            "fen_canonical": fen,
            "lang": lang,
            "prompt": prompt,
            "facts": facts,
            "response": response
        }))?;
        id_counter += 1;
    }

    // 2. 25% Focused QA (20,000: 5,000 pure coordinate reading + 15,000 focused facts with negatives)
    for i in 0..n_focused {
        if eval_idx >= eval_pool.len() { break; }
        let fen = &eval_pool[eval_idx];
        eval_idx += 1;
        let Ok(pos) = parse_fen_chess960(fen) else { continue };
        let facts = extract_facts(&pos);
        let is_en = id_counter % 5 == 0;

        let (task, prompt, response) = if i < n_coord {
            // Pure coordinate reading: ask about a specific square or piece locations
            if i % 2 == 0 {
                let sq_idx = ((id_counter * 29 + 7) % 64) as u32;
                let sq = Square::new(sq_idx);
                let sq_s = sq.to_string();
                let piece_opt = pos.board().piece_at(sq);
                if is_en {
                    let ans = match piece_opt {
                        Some(p) => format!("Square {} is occupied by a {} {}.", sq_s, if p.color == Color::White { "White" } else { "Black" }, role_en(p.role)),
                        None => format!("Square {} is empty.", sq_s),
                    };
                    ("coord_square", format!("<board><BOARD_TOKENS></board> Side to move: White. Which piece is on square {}?", sq_s), ans)
                } else {
                    let ans = match piece_opt {
                        Some(p) => format!("Ô {} đang có quân {} {}.", sq_s, role_vi(p.role), if p.color == Color::White { "Trắng" } else { "Đen" }),
                        None => format!("Ô {} hiện đang trống.", sq_s),
                    };
                    ("coord_square", format!("<board><BOARD_TOKENS></board> Lượt đi: Trắng. Ô {} đang có quân gì?", sq_s), ans)
                }
            } else {
                let roles = [Role::Knight, Role::Bishop, Role::Rook, Role::Queen];
                let r = roles[i % roles.len()];
                let c = if (i / 4) % 2 == 0 { Color::White } else { Color::Black };
                let sqs: Vec<String> = pos.board().by_color(c).intersect(pos.board().by_role(r)).into_iter().map(|s| s.to_string()).collect();
                if is_en {
                    let c_s = if c == Color::White { "White" } else { "Black" };
                    let ans = if sqs.is_empty() {
                        format!("{} has no {}s left on the board.", c_s, role_en(r))
                    } else {
                        format!("{} {}(s) are on: {}.", c_s, role_en(r), sqs.join(", "))
                    };
                    ("coord_piece", format!("<board><BOARD_TOKENS></board> Side to move: White. On which squares are the {} {}s located?", c_s, role_en(r)), ans)
                } else {
                    let c_s = if c == Color::White { "Trắng" } else { "Đen" };
                    let ans = if sqs.is_empty() {
                        format!("Bên {} hiện không còn quân {} nào trên bàn cờ.", c_s, role_vi(r))
                    } else {
                        format!("Các quân {} {} đang đứng ở: {}.", role_vi(r), c_s, sqs.join(", "))
                    };
                    ("coord_piece", format!("<board><BOARD_TOKENS></board> Lượt đi: Trắng. Các quân {} {} đang đứng ở ô nào?", role_vi(r), c_s), ans)
                }
            }
        } else {
            // Focused structural QA (en_prise, open_files, king_safety) including negative answers
            match i % 3 {
                0 => {
                    if is_en {
                        let ans = if facts.en_prise.white.is_empty() && facts.en_prise.black.is_empty() {
                            "No pieces are currently hanging or en prise.".to_string()
                        } else {
                            format!("En prise pieces — White: [{}], Black: [{}].",
                                if facts.en_prise.white.is_empty() { "none".into() } else { facts.en_prise.white.join(", ") },
                                if facts.en_prise.black.is_empty() { "none".into() } else { facts.en_prise.black.join(", ") })
                        };
                        ("focused_en_prise", "<board><BOARD_TOKENS></board> Side to move: White. Which pieces are currently hanging (en prise)?".to_string(), ans)
                    } else {
                        let ans = if facts.en_prise.white.is_empty() && facts.en_prise.black.is_empty() {
                            "Hiện không có quân nào đang bị treo (en prise) trên bàn cờ.".to_string()
                        } else {
                            format!("Các quân đang bị đe dọa: Trắng [{}], Đen [{}].",
                                if facts.en_prise.white.is_empty() { "không".into() } else { facts.en_prise.white.join(", ") },
                                if facts.en_prise.black.is_empty() { "không".into() } else { facts.en_prise.black.join(", ") })
                        };
                        ("focused_en_prise", "<board><BOARD_TOKENS></board> Lượt đi: Trắng. Quân nào đang bị treo hoặc bị đe dọa trực tiếp?".to_string(), ans)
                    }
                }
                1 => {
                    if is_en {
                        let ans = if facts.open_files.is_empty() {
                            format!("There are no fully open files. Half-open files — White: {}, Black: {}.",
                                if facts.half_open.white.is_empty() { "none".into() } else { facts.half_open.white.join(", ") },
                                if facts.half_open.black.is_empty() { "none".into() } else { facts.half_open.black.join(", ") })
                        } else {
                            format!("Open files: {}.", facts.open_files.join(", "))
                        };
                        ("focused_files", "<board><BOARD_TOKENS></board> Side to move: White. Which files are open or half-open?".to_string(), ans)
                    } else {
                        let ans = if facts.open_files.is_empty() {
                            format!("Chưa có cột mở hoàn toàn. Cột nửa mở — Trắng: {}; Đen: {}.",
                                if facts.half_open.white.is_empty() { "không".into() } else { facts.half_open.white.join(", ") },
                                if facts.half_open.black.is_empty() { "không".into() } else { facts.half_open.black.join(", ") })
                        } else {
                            format!("Các cột mở hoàn toàn là: {}.", facts.open_files.join(", "))
                        };
                        ("focused_files", "<board><BOARD_TOKENS></board> Lượt đi: Trắng. Trên bàn cờ có cột nào đang mở hoặc nửa mở không?".to_string(), ans)
                    }
                }
                _ => {
                    if is_en {
                        let ans = format!("White king is on {} (pawn shield: {}), Black king is on {} (pawn shield: {}).",
                            facts.king.white.sq, facts.king.white.shield, facts.king.black.sq, facts.king.black.shield);
                        ("focused_king", "<board><BOARD_TOKENS></board> Side to move: White. Where are the kings and how safe are they?".to_string(), ans)
                    } else {
                        let ans = format!("Vua Trắng đứng ở {} (có {} tốt che chắn), Vua Đen đứng ở {} (có {} tốt che chắn).",
                            facts.king.white.sq, facts.king.white.shield, facts.king.black.sq, facts.king.black.shield);
                        ("focused_king", "<board><BOARD_TOKENS></board> Lượt đi: Trắng. Vua hai bên đang đứng ở đâu và độ an toàn thế nào?".to_string(), ans)
                    }
                }
            }
        };

        writeln!(out_w, "{}", serde_json::json!({
            "id": format!("align_{:06}", id_counter),
            "task": task,
            "fen_canonical": fen,
            "lang": if is_en { "en" } else { "vi" },
            "prompt": prompt,
            "facts": facts,
            "response": response
        }))?;
        id_counter += 1;
    }

    // 3a. Motif positive samples (15,000 from a_puzzle)
    for (fen, mask) in motif_puzzles.into_iter().take(n_motif_pos) {
        let Ok(pos) = parse_fen_chess960(&fen) else { continue };
        let facts = extract_facts(&pos);
        let is_en = id_counter % 5 == 0;
        let mut names_vi = Vec::new();
        let mut names_en = Vec::new();
        for (bit, &m) in MOTIFS.iter().enumerate() {
            if (mask & (1u32 << bit)) != 0 {
                names_vi.push(motif_vi(m));
                names_en.push(m);
            }
        }
        let (prompt, response) = if is_en {
            (
                "<board><BOARD_TOKENS></board> Side to move: White. What tactical motifs are present in this position?",
                format!("Key tactical motifs detected for the side to move: {}.", names_en.join(", ")),
            )
        } else {
            (
                "<board><BOARD_TOKENS></board> Lượt đi: Trắng. Thế cờ này tiềm ẩn những đòn chiến thuật nào?",
                format!("Bên đi có thể khai thác các đòn chiến thuật: {}.", names_vi.join(", ")),
            )
        };
        writeln!(out_w, "{}", serde_json::json!({
            "id": format!("align_{:06}", id_counter),
            "task": "motif_positive",
            "fen_canonical": fen,
            "lang": if is_en { "en" } else { "vi" },
            "prompt": prompt,
            "facts": facts,
            "response": response
        }))?;
        id_counter += 1;
    }

    // 3b. Motif negative samples (5,000 calm eval positions)
    for _ in 0..n_motif_neg {
        if eval_idx >= eval_pool.len() { break; }
        let fen = &eval_pool[eval_idx];
        eval_idx += 1;
        let Ok(pos) = parse_fen_chess960(fen) else { continue };
        let facts = extract_facts(&pos);
        let is_en = id_counter % 5 == 0;
        let (prompt, response) = if is_en {
            (
                "<board><BOARD_TOKENS></board> Side to move: White. What tactical motifs are present in this position?",
                "The position is relatively calm with no clear forced tactical motif or immediate trap available.",
            )
        } else {
            (
                "<board><BOARD_TOKENS></board> Lượt đi: Trắng. Thế cờ này tiềm ẩn những đòn chiến thuật nào?",
                "Thế cờ hiện chưa có đòn chiến thuật ép buộc hay bẫy rõ rệt nào; nên ưu tiên phát triển và củng cố vị trí.",
            )
        };
        writeln!(out_w, "{}", serde_json::json!({
            "id": format!("align_{:06}", id_counter),
            "task": "motif_negative",
            "fen_canonical": fen,
            "lang": if is_en { "en" } else { "vi" },
            "prompt": prompt,
            "facts": facts,
            "response": response
        }))?;
        id_counter += 1;
    }

    out_w.flush()?;
    println!("Generated {} Stage 1 Alignment (50/25/25 + negatives + coords) samples -> output/llm_stage1_alignment.jsonl", id_counter - 1);
    Ok(())
}
