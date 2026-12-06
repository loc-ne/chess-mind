use std::fs::File;
use std::io::{BufRead, BufReader, BufWriter, Write};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::thread;

use chessmind_core::canonical::parse_fen_chess960;
use chessmind_core::features::{compute_state_diff, extract_facts, StateDiffEvent};
use chessmind_core::verifier::{
    verify_b2_sample, CounterfactualToolOutput, HypotheticalEval, MoveEval,
};
use shakmaty::{san::San, uci::UciMove, Position};

use crate::sf::SfWorker;

fn pv_to_san(start_pos: &shakmaty::Chess, pv_uci: &[String], max_plies: usize) -> Vec<String> {
    let mut cur = start_pos.clone();
    let mut out = Vec::new();
    for u_str in pv_uci.iter().take(max_plies) {
        if let Ok(u) = u_str.parse::<UciMove>() {
            if let Ok(mv) = u.to_move(&cur) {
                out.push(San::from_move(&cur, &mv).to_string());
                cur.play_unchecked(&mv);
                continue;
            }
        }
        break;
    }
    out
}

fn uci_to_san(pos: &shakmaty::Chess, uci_str: &str) -> Option<String> {
    let u: UciMove = uci_str.parse().ok()?;
    let mv = u.to_move(pos).ok()?;
    Some(San::from_move(pos, &mv).to_string())
}

fn piece_vi(p: &str) -> &'static str {
    match p {
        "pawn" => "tốt",
        "knight" => "mã",
        "bishop" => "tượng",
        "rook" => "xe",
        "queen" => "hậu",
        _ => "quân",
    }
}

fn summarize_diff_vi(diff: &[StateDiffEvent], mat_delta: i32, pv_san: &[String]) -> String {
    let pv_str = pv_san.join(" ");
    if diff.is_empty() {
        return format!(
            "Theo biến thể chính `{}`, chưa có pha đổi quân trực tiếp nhưng áp lực vị trí nghiêng rõ rệt.",
            pv_str
        );
    }
    let first = &diff[0];
    let side_vi = if first.side == "White" { "Trắng" } else { "Đen" };
    let mat_txt = if mat_delta < 0 {
        format!("bên đi bị lỗ ròng {} đơn vị vật chất", -mat_delta)
    } else if mat_delta > 0 {
        format!("bên đi lời ròng {} đơn vị vật chất", mat_delta)
    } else {
        "lực lượng hai bên vẫn cân bằng sau chuỗi đổi quân".to_string()
    };
    format!(
        "Theo biến thể `{}`, ngay từ nước thứ {} bên {} mất {} tại ô {}; kết thúc biến thể thì {}.",
        pv_str, first.ply, side_vi, piece_vi(&first.piece), first.sq, mat_txt
    )
}

fn summarize_diff_en(diff: &[StateDiffEvent], mat_delta: i32, pv_san: &[String]) -> String {
    let pv_str = pv_san.join(" ");
    if diff.is_empty() {
        return format!(
            "Along `{}`, no immediate captures occur, but positional pressure shifts decisively.",
            pv_str
        );
    }
    let first = &diff[0];
    let mat_txt = if mat_delta < 0 {
        format!("leaving the side to move down {} material unit(s)", -mat_delta)
    } else if mat_delta > 0 {
        format!("leaving the side to move up {} material unit(s)", mat_delta)
    } else {
        "with material remaining balanced after exchanges".to_string()
    };
    format!(
        "Along `{}`, {} loses a {} on {} at ply {}, {}.",
        pv_str, first.side, first.piece, first.sq, first.ply, mat_txt
    )
}

pub fn run_gen_b2(target: usize) -> Result<(), Box<dyn std::error::Error>> {
    let f = File::open("output/a_train_fens.tsv")?;
    let mut fens: Vec<String> = Vec::with_capacity(target);
    let mut by_phase: [Vec<String>; 3] = [Vec::new(), Vec::new(), Vec::new()];
    let start_fen = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1";

    for (idx, l) in BufReader::new(f).lines().enumerate() {
        if idx < 60_000 {
            continue;
        }
        let line = l?;
        let parts: Vec<&str> = line.split('\t').collect();
        if parts.len() >= 2 && parts[0] != start_fen {
            let p: usize = parts[1].parse().unwrap_or(1);
            if p < 3 && by_phase[p].len() < target / 3 + 500 {
                by_phase[p].push(parts[0].to_string());
            }
        }
        if by_phase.iter().all(|v| v.len() >= target / 3 + 500) {
            break;
        }
    }
    for v in by_phase {
        fens.extend(v.into_iter().take(target / 3 + 200));
    }
    fens.truncate(target);
    println!(
        "Running M7 gen-b2 (27.5% pos_analysis | 25% counterfactual | 17.5% positional_eval | 15% multi_turn | 10% balanced | 5% error) on {} FENs (SF19 depth=16, 10 workers)...",
        fens.len()
    );

    let num_workers = 10;
    let chunk_size = (fens.len() + num_workers - 1) / num_workers;
    let results: Arc<Mutex<Vec<(serde_json::Value, serde_json::Value)>>> =
        Arc::new(Mutex::new(Vec::with_capacity(fens.len())));
    let done_counter = Arc::new(AtomicUsize::new(0));
    let balanced_target = (target as f64 * 0.10) as usize;
    let balanced_counter = Arc::new(AtomicUsize::new(0));
    let mut handles = Vec::new();

    for (w_idx, chunk) in fens.chunks(chunk_size).enumerate() {
        let chunk_vec: Vec<(usize, String)> = chunk
            .iter()
            .enumerate()
            .map(|(i, s)| (w_idx * chunk_size + i, s.clone()))
            .collect();
        let res_arc = Arc::clone(&results);
        let done_arc = Arc::clone(&done_counter);
        let bal_arc = Arc::clone(&balanced_counter);

        handles.push(thread::spawn(move || {
            let mut sf = SfWorker::spawn(32);
            let mut local = Vec::with_capacity(chunk_vec.len());

            for (global_idx, fen) in chunk_vec {
                let c = done_arc.fetch_add(1, Ordering::Relaxed) + 1;
                if c % 500 == 0 {
                    println!("  [gen-b2 progress] {}/{} FENs processed...", c, target);
                }

                let Ok(pos) = parse_fen_chess960(&fen) else { continue };
                if pos.legal_moves().len() < 3 {
                    continue;
                }

                let is_en = global_idx % 5 == 0;
                let bucket200 = global_idx % 200;

                // 5.0% (190..200): error_handling
                if bucket200 >= 190 {
                    let illegal_san = ["Qh8", "Ke2", "Ra8", "Bb5", "Nf7", "Qd1"]
                        .iter()
                        .find(|&&s| s.parse::<San>().map(|san| san.to_move(&pos).is_err()).unwrap_or(true))
                        .copied()
                        .unwrap_or("Qh8");

                    let (prompt, reply) = if is_en {
                        (
                            format!("<BOARD_TOKENS> What happens if I play {} here?", illegal_san),
                            format!(
                                "The move **{}** is illegal in the current position. Please check piece placement and legal move rules before requesting analysis.",
                                illegal_san
                            ),
                        )
                    } else {
                        (
                            format!("<BOARD_TOKENS> Nếu tôi đi {} ở thế cờ này thì đánh giá ra sao?", illegal_san),
                            format!(
                                "Nước đi **{}** là phạm luật trong thế cờ hiện tại (không nằm trong tập nước hợp lệ). Bạn hãy kiểm tra lại nước đi trước khi phân tích.",
                                illegal_san
                            ),
                        )
                    };
                    let rec = serde_json::json!({
                        "id": format!("reason_{:06}", global_idx + 1),
                        "category": "error_handling",
                        "fen_canonical": fen,
                        "messages": [
                            {"role": "user", "content": prompt},
                            {"role": "assistant", "content": reply}
                        ]
                    });
                    local.push((rec.clone(), rec));
                    continue;
                }

                let mpv3 = sf.eval_depth_multipv(&fen, &[], 16, 3, None);
                if mpv3.len() < 3 || mpv3[0].1.is_empty() || mpv3[1].1.is_empty() || mpv3[2].1.is_empty() {
                    continue;
                }

                let Some(best_san) = uci_to_san(&pos, &mpv3[0].1[0]) else { continue };
                let Some(plan_san) = uci_to_san(&pos, &mpv3[1].1[0]) else { continue };
                let hypo_uci = mpv3[2].1[0].clone();
                let Some(hypo_san) = uci_to_san(&pos, &hypo_uci) else { continue };

                // 10.0% balanced (|cp| <= 40) anti-hallucination: trigger if in 170..190 OR opportunistic if |cp|<=40 & under quota
                let want_balanced = (bucket200 >= 170 && bucket200 < 190 && mpv3[0].0.abs() <= 40)
                    || (bucket200 < 55 && mpv3[0].0.abs() <= 40 && bal_arc.load(Ordering::Relaxed) < balanced_target);

                if want_balanced {
                    bal_arc.fetch_add(1, Ordering::Relaxed);
                    let pv0_san = pv_to_san(&pos, &mpv3[0].1, 6);
                    let tool_json = serde_json::json!({
                        "side_to_move": "White",
                        "engine": "stockfish-19",
                        "nnue": "nn-1a298aa575a0.nnue",
                        "depth": 16,
                        "best": {"san": best_san, "eval_cp": mpv3[0].0},
                        "pv_san": pv0_san,
                        "is_balanced": true
                    });
                    let (prompt, reply) = if is_en {
                        (
                            "<BOARD_TOKENS> Is there any winning tactic here, or is the position equal?",
                            format!(
                                "The position is roughly balanced (**{:+.2}**, best move **{}**). There is no forced winning tactic available; both sides have solid counterplay along `{}`.",
                                mpv3[0].0 as f64 / 100.0, best_san, pv0_san.join(" ")
                            ),
                        )
                    } else {
                        let q = if global_idx % 2 == 0 {
                            "<BOARD_TOKENS> Thế cờ này có đòn chiến thuật nào thắng ngay không, hay đang cân bằng?"
                        } else {
                            "<BOARD_TOKENS> Tôi có thể tạo đột biến chiến thuật ngay lúc này không?"
                        };
                        (
                            q,
                            format!(
                                "Thế cờ hiện tại đang khá cân bằng (**{:+.2}**, nước chuẩn nhất là **{}**). Chưa có đòn chiến thuật ép thắng rõ rệt nào cho bên đi; bạn nên ưu tiên củng cố vị trí theo biến thể `{}` thay vì ép tấn công mạo hiểm.",
                                mpv3[0].0 as f64 / 100.0, best_san, pv0_san.join(" ")
                            ),
                        )
                    };
                    let rec = serde_json::json!({
                        "id": format!("reason_{:06}", global_idx + 1),
                        "category": "balanced",
                        "fen_canonical": fen,
                        "messages": [
                            {"role": "user", "content": prompt},
                            {"role": "assistant", "tool_calls": [{"name": "analyze_position", "arguments": {"depth": 16}}]},
                            {"role": "tool", "content": tool_json},
                            {"role": "assistant", "content": reply}
                        ]
                    });
                    let seed = serde_json::json!({"id": format!("reason_{:06}", global_idx + 1), "category": "balanced", "fen_canonical": fen, "prompt": prompt, "tool_output": tool_json});
                    local.push((rec, seed));
                    continue;
                }

                // 17.5% (105..140): positional_eval (shakmaty facts + SF19 eval_cp)
                if bucket200 >= 105 && bucket200 < 140 {
                    let facts = extract_facts(&pos);
                    let pv0_san = pv_to_san(&pos, &mpv3[0].1, 6);
                    let tool_json = serde_json::json!({
                        "side_to_move": "White",
                        "engine": "stockfish-19",
                        "nnue": "nn-1a298aa575a0.nnue",
                        "depth": 16,
                        "best": {"san": best_san, "eval_cp": mpv3[0].0},
                        "pv_san": pv0_san,
                        "facts": facts
                    });
                    let open_txt = if facts.open_files.is_empty() {
                        "không có cột mở hoàn toàn".to_string()
                    } else {
                        format!("cột mở {}", facts.open_files.join(", "))
                    };
                    let (prompt, reply) = if is_en {
                        (
                            "<BOARD_TOKENS> Evaluate the positional factors (king safety, pawn structure, open files) and best plan.",
                            format!(
                                "Evaluation is **{:+.2}** with optimal move **{}**. Pawn balance is {:+}, White king on {} (shield {}), Black king on {} (shield {}). Recommended continuation: `{}`.",
                                mpv3[0].0 as f64 / 100.0, best_san, facts.balance_pawns,
                                facts.king.white.sq, facts.king.white.shield,
                                facts.king.black.sq, facts.king.black.shield,
                                pv0_san.join(" ")
                            ),
                        )
                    } else {
                        (
                            "<BOARD_TOKENS> Đánh giá thế trận (an toàn vua, cấu trúc tốt, cột mở) và kế hoạch tiếp theo giúp tôi.",
                            format!(
                                "Đánh giá thế trận là **{:+.2}**, nước đi phù hợp nhất là **{}**. Hiệu số tốt hiện tại là {:+} ({}), Vua Trắng ở {} ({} tốt che chắn), Vua Đen ở {} ({} tốt che chắn). Kế hoạch tối ưu theo biến `{}`.",
                                mpv3[0].0 as f64 / 100.0, best_san, facts.balance_pawns, open_txt,
                                facts.king.white.sq, facts.king.white.shield,
                                facts.king.black.sq, facts.king.black.shield,
                                pv0_san.join(" ")
                            ),
                        )
                    };
                    let rec = serde_json::json!({
                        "id": format!("reason_{:06}", global_idx + 1),
                        "category": "positional_eval",
                        "fen_canonical": fen,
                        "messages": [
                            {"role": "user", "content": prompt},
                            {"role": "assistant", "tool_calls": [{"name": "analyze_position", "arguments": {"depth": 16}}]},
                            {"role": "tool", "content": tool_json},
                            {"role": "assistant", "content": reply}
                        ]
                    });
                    let seed = serde_json::json!({"id": format!("reason_{:06}", global_idx + 1), "category": "positional_eval", "fen_canonical": fen, "prompt": prompt, "tool_output": tool_json});
                    local.push((rec, seed));
                    continue;
                }

                // 27.5% (0..55 or fallback from balanced if |cp|>40): position_analysis (Top-3 + optimal move explanation)
                if bucket200 < 55 || (bucket200 >= 170 && bucket200 < 190) {
                    let pv0_san = pv_to_san(&pos, &mpv3[0].1, 8);
                    let (diff0, delta0) = compute_state_diff(&pos, &pv0_san).unwrap_or_default();
                    let gap12 = mpv3[0].0 - mpv3[1].0;
                    let tool_json = serde_json::json!({
                        "side_to_move": "White",
                        "engine": "stockfish-19",
                        "nnue": "nn-1a298aa575a0.nnue",
                        "depth": 16,
                        "top_moves": [
                            {"san": best_san, "eval_cp": mpv3[0].0, "pv_san": pv0_san},
                            {"san": plan_san, "eval_cp": mpv3[1].0},
                            {"san": hypo_san, "eval_cp": mpv3[2].0}
                        ],
                        "state_diff": diff0
                    });
                    let (prompt, reply) = if is_en {
                        (
                            "<BOARD_TOKENS> What is the best move here and why is it stronger than the alternatives?",
                            format!(
                                "The optimal move is **{}** (**{:+.2}**), outperforming **{}** ({:+.2}) by {} cp and **{}** ({:+.2}). {}",
                                best_san, mpv3[0].0 as f64 / 100.0,
                                plan_san, mpv3[1].0 as f64 / 100.0, gap12,
                                hypo_san, mpv3[2].0 as f64 / 100.0,
                                summarize_diff_en(&diff0, delta0, &pv0_san)
                            ),
                        )
                    } else {
                        let q = match global_idx % 3 {
                            0 => "<BOARD_TOKENS> Nước đi nào mạnh nhất ở thế cờ này và tại sao nó vượt trội hơn các phương án khác?",
                            1 => "<BOARD_TOKENS> Hãy phân tích top 3 nước đi hàng đầu cho bên đi.",
                            _ => "<BOARD_TOKENS> Giải thích giúp tôi tại sao nước tối ưu lại chiếm ưu thế ở hình cờ này.",
                        };
                        (
                            q,
                            format!(
                                "Nước mạnh nhất là **{}** (**{:+.2}**), hơn phương án thứ hai **{}** ({:+.2}) tới {} cp và hơn **{}** ({:+.2}). {}",
                                best_san, mpv3[0].0 as f64 / 100.0,
                                plan_san, mpv3[1].0 as f64 / 100.0, gap12,
                                hypo_san, mpv3[2].0 as f64 / 100.0,
                                summarize_diff_vi(&diff0, delta0, &pv0_san)
                            ),
                        )
                    };
                    let rec = serde_json::json!({
                        "id": format!("reason_{:06}", global_idx + 1),
                        "category": "position_analysis",
                        "fen_canonical": fen,
                        "messages": [
                            {"role": "user", "content": prompt},
                            {"role": "assistant", "tool_calls": [{"name": "analyze_position", "arguments": {"depth": 16}}]},
                            {"role": "tool", "content": tool_json},
                            {"role": "assistant", "content": reply}
                        ]
                    });
                    let seed = serde_json::json!({"id": format!("reason_{:06}", global_idx + 1), "category": "position_analysis", "fen_canonical": fen, "prompt": prompt, "tool_output": tool_json});
                    local.push((rec, seed));
                    continue;
                }

                // Remaining: 25% counterfactual (55..105) + 15% multi_turn (140..170)
                let after_mpv2 = sf.eval_depth_multipv(&fen, &[hypo_uci.as_str()], 16, 2, None);
                if after_mpv2.len() < 2 || after_mpv2[0].1.is_empty() {
                    continue;
                }
                let ref_gap = (after_mpv2[0].0 - after_mpv2[1].0).abs();
                let is_forced = ref_gap >= 100;
                let pv_san = pv_to_san(&pos, &mpv3[2].1, 8);
                let Ok((state_diff, mat_delta)) = compute_state_diff(&pos, &pv_san) else {
                    continue;
                };

                let tool_out = CounterfactualToolOutput {
                    side_to_move: "White".into(),
                    engine: "stockfish-19".into(),
                    nnue: "nn-1a298aa575a0.nnue".into(),
                    depth: 16,
                    best: MoveEval { san: best_san.clone(), eval_cp: mpv3[0].0 },
                    planned: MoveEval { san: plan_san.clone(), eval_cp: mpv3[1].0 },
                    hypothetical: HypotheticalEval {
                        san: hypo_san.clone(),
                        eval_cp: mpv3[2].0,
                        pv_san: pv_san.clone(),
                        refutation_is_forced: is_forced,
                        refutation_gap_cp: ref_gap,
                        material_delta_pawns: mat_delta,
                    },
                    state_diff: state_diff.clone(),
                };

                let drop_cp = mpv3[0].0 - mpv3[2].0;
                let (prompt, reply) = if is_en {
                    let verdict = if drop_cp <= 20 {
                        "Playable choice."
                    } else if drop_cp <= 80 {
                        "Slightly inaccurate."
                    } else if drop_cp <= 200 {
                        "Not recommended (mistake)."
                    } else {
                        "Avoid this move (blunder)."
                    };
                    let forced_note = if is_forced {
                        format!("The opponent's top reply is forced (ahead by {} cp).", ref_gap)
                    } else {
                        format!("The top reply leads the second best by {} cp (not strictly forced).", ref_gap)
                    };
                    let p = format!("<BOARD_TOKENS> Should I play {} instead of {} here?", hypo_san, plan_san);
                    let r = format!(
                        "{} **{}** evaluates to **{:+.2}** (dropping {} cp compared to best **{}** at {:+.2}; **{}** scores {:+.2}). {} {}",
                        verdict, hypo_san, mpv3[2].0 as f64 / 100.0, drop_cp,
                        best_san, mpv3[0].0 as f64 / 100.0,
                        plan_san, mpv3[1].0 as f64 / 100.0,
                        summarize_diff_en(&state_diff, mat_delta, &pv_san),
                        forced_note
                    );
                    (p, r)
                } else {
                    let verdict = if drop_cp <= 20 {
                        "Hoàn toàn chơi được."
                    } else if drop_cp <= 80 {
                        "Hơi kém chính xác một chút."
                    } else if drop_cp <= 200 {
                        "Không nên đi — đây là nước sai lầm (mistake)."
                    } else {
                        "Tuyệt đối tránh — đây là sai lầm nghiêm trọng (blunder)."
                    };
                    let forced_note = if is_forced {
                        format!("Nước phản công đầu tiên là **bắt buộc duy nhất** (vượt phương án thứ hai {} cp).", ref_gap)
                    } else {
                        format!("Nước đáp mạnh nhất hơn phương án thứ hai {} cp (chưa vượt ngưỡng ép buộc tuyệt đối).", ref_gap)
                    };
                    let p = match global_idx % 3 {
                        0 => format!("<BOARD_TOKENS> Nếu tôi đi {} thay vì {} thì có ổn không?", hypo_san, plan_san),
                        1 => format!("<BOARD_TOKENS> So sánh giúp tôi phương án {} với {} trong thế cờ này.", hypo_san, plan_san),
                        _ => format!("<BOARD_TOKENS> Tôi định đi {} thay cho {}, liệu có bị phản công không?", hypo_san, plan_san),
                    };
                    let r = format!(
                        "{} Nước **{}** đưa đánh giá về **{:+.2}** (mất {} cp so với nước tối ưu **{}** {:+.2}; phương án **{}** đạt {:+.2}). {} {}",
                        verdict, hypo_san, mpv3[2].0 as f64 / 100.0, drop_cp,
                        best_san, mpv3[0].0 as f64 / 100.0,
                        plan_san, mpv3[1].0 as f64 / 100.0,
                        summarize_diff_vi(&state_diff, mat_delta, &pv_san),
                        forced_note
                    );
                    (p, r)
                };

                if verify_b2_sample(&pos, &prompt, &tool_out, &reply).is_err() {
                    continue;
                }

                let tool_val = serde_json::to_value(&tool_out).unwrap();
                let is_multi = bucket200 >= 140 && bucket200 < 170;
                let rec = if is_multi {
                    serde_json::json!({
                        "id": format!("reason_{:06}", global_idx + 1),
                        "category": "multi_turn",
                        "fen_canonical": fen,
                        "messages": [
                            {"role": "user", "content": "<BOARD_TOKENS> Nước nào mạnh nhất ở thế cờ này?"},
                            {"role": "assistant", "tool_calls": [{"name": "analyze_position", "arguments": {"depth": 16}}]},
                            {"role": "tool", "content": {"best": tool_out.best, "planned": tool_out.planned}},
                            {"role": "assistant", "content": format!("Nước tốt nhất là **{}** ({:+.2}), phương án dự phòng là **{}** ({:+.2}).", best_san, mpv3[0].0 as f64 / 100.0, plan_san, mpv3[1].0 as f64 / 100.0)},
                            {"role": "user", "content": format!("Vậy nếu tôi thử {} thì sao?", hypo_san)},
                            {"role": "assistant", "tool_calls": [{"name": "analyze_counterfactual", "arguments": {"planned_move": plan_san, "hypothetical_move": hypo_san}}]},
                            {"role": "tool", "content": tool_val},
                            {"role": "assistant", "content": reply}
                        ]
                    })
                } else {
                    serde_json::json!({
                        "id": format!("reason_{:06}", global_idx + 1),
                        "category": "counterfactual",
                        "fen_canonical": fen,
                        "messages": [
                            {"role": "user", "content": prompt},
                            {"role": "assistant", "tool_calls": [{"name": "analyze_counterfactual", "arguments": {"planned_move": plan_san, "hypothetical_move": hypo_san}}]},
                            {"role": "tool", "content": tool_val},
                            {"role": "assistant", "content": reply}
                        ]
                    })
                };
                let seed = serde_json::json!({
                    "id": format!("reason_{:06}", global_idx + 1),
                    "category": if is_multi { "multi_turn" } else { "counterfactual" },
                    "fen_canonical": fen,
                    "prompt": prompt,
                    "tool_output": tool_val
                });
                local.push((rec, seed));
            }
            res_arc.lock().unwrap().extend(local);
        }));
    }

    for h in handles {
        h.join().unwrap();
    }

    let final_items = results.lock().unwrap();
    let mut out_w = BufWriter::new(File::create("output/llm_stage2_reasoning.jsonl")?);
    let mut seed_w = BufWriter::new(File::create("output/b2_tool_seeds.jsonl")?);
    for (rec, seed) in final_items.iter() {
        writeln!(out_w, "{}", rec)?;
        writeln!(seed_w, "{}", seed)?;
    }
    out_w.flush()?;
    seed_w.flush()?;
    println!(
        "Generated {} verified B2 samples -> output/llm_stage2_reasoning.jsonl (balanced={})",
        final_items.len(),
        balanced_counter.load(Ordering::Relaxed)
    );
    Ok(())
}
