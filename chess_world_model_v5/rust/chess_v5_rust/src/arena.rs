//! Đấu search với search bằng model GIẢ, để lọc ý tưởng khi không có GPU. KHÔNG suy ra Elo của v5.
//! Model giả bắt chước kiểu sai của v5: value sai CÓ HỆ THỐNG theo cấu trúc tốt + ô vua, cộng nhiễu từng thế; q_wdl = 1 - v(con) + nhiễu;
//! policy = softmax(q nhiễu), và một phần nước bị "mù" (prior ~0). Hai bên dùng chung một model.
//!   A="sweep=8" B="" NODES=400 GAMES=200 cargo test --release arena -- --ignored --nocapture
//! Độ mơ hồ sd do model giả báo chỉ khớp MỘT PHẦN với sai số thật (hạng r 0.39 khi cùng mức điểm; value head của v5_main: 0.335).
//! Chỉnh model giả: SYS, NOISE (logit), QN (nhiễu q), BLIND (tỉ lệ nước mù), SEED, LIE=1 (sd báo bừa).
use super::*;
use std::sync::atomic::{AtomicUsize, Ordering};

fn env(k: &str, d: f64) -> f64 {
    std::env::var(k).ok().and_then(|x| x.parse().ok()).unwrap_or(d)
}

#[derive(Clone, Copy)]
struct Fake {
    sys: f64,
    noise: f64,
    qn: f64,
    blind: f64,
    seed: u64,
    lie: bool, // giả dược: sd báo bừa, không dính tới sai số thật
}

fn mix(mut z: u64) -> u64 {
    z = z.wrapping_add(0x9E37_79B9_7F4A_7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

fn unit(h: u64) -> f64 {
    (mix(h) >> 11) as f64 / (1u64 << 53) as f64
}

/// Xấp xỉ N(0, 1) từ hash.
fn gauss(h: u64) -> f64 {
    ((0..6).map(|k| unit(h ^ (k + 1) * 0x1234_5678_9ABC)).sum::<f64>() - 3.0) * 1.414
}

impl Fake {
    /// Điểm thật (đơn vị tốt), góc nhìn Trắng: chất quân, vị trí, tốt thông, sức ép quanh vua.
    fn score(pos: &Chess) -> f64 {
        let b = pos.board();
        let occ = b.occupied();
        let kings = [b.king_of(Color::White).unwrap(), b.king_of(Color::Black).unwrap()];
        let mut s = 0.0;
        for (sq, pc) in b.clone() {
            let w = pc.color == Color::White;
            let (f, r) = (sq as i32 % 8, if w { sq as i32 / 8 } else { 7 - sq as i32 / 8 });
            let center = 3.5 - ((f as f64 - 3.5).abs() + (r as f64 - 3.5).abs()) / 2.0;
            let hit = attacks::attacks(sq, pc, occ);
            let zone = attacks::king_attacks(kings[w as usize]); // vua đối phương
            let x = match pc.role {
                shakmaty::Role::Pawn => 1.0 + 0.02 * (r * r) as f64 + 0.03 * center,
                shakmaty::Role::King => if occ.count() > 14 { -0.12 * r as f64 - 0.05 * center } else { 0.1 * center },
                role => see_val(role) as f64 + 0.04 * hit.count() as f64 + 0.05 * center + 0.12 * (hit & zone).count() as f64,
            };
            s += if w { x } else { -x };
        }
        s
    }

    /// Value của model giả theo bên đi.
    fn value(&self, pos: &Chess) -> f64 {
        let mess = (0.6 * gauss(zhash(pos) ^ self.seed ^ 0xF06)).exp() / 1.2; // thế này rối cỡ nào
        let w = pos.turn().is_white();
        let mut s = Self::score(pos) * if w { 1.0 } else { -1.0 } + 0.2;
        // mạng thật thấy quân treo: cộng phần ăn quân lời nhất
        let gain = pos.capture_moves().iter().map(|m| see_move(pos, m)).max().unwrap_or(0).clamp(0, 9);
        s += 0.7 * gain as f64;
        let b = pos.board();
        let k = |c: Color| b.king_of(c).unwrap() as u64;
        let key = (b.pawns().0 ^ mix(b.white().0 & b.pawns().0)) ^ mix(k(Color::White) << 8 | k(Color::Black)) ^ self.seed;
        let err = mess * (self.sys * gauss(key) * if w { 1.0 } else { -1.0 } + self.noise * gauss(zhash(pos) ^ self.seed));
        1.0 / (1.0 + (-(0.55 * s + err)).exp())
    }

    /// sd model giả tự báo: biết `mess` nhưng có nhiễu.
    fn sd(&self, pos: &Chess) -> f64 {
        let h = zhash(pos) ^ self.seed;
        FOG_SD * (0.6 * gauss(h ^ if self.lie { 0xF08 } else { 0xF06 }) + 0.4 * gauss(h ^ 0xF07)).exp()
    }

    fn eval(&self, pos: &Chess, moves: &MoveList, l: usize, p: &mut [f32], q: &mut [f32]) -> f64 {
        let h = zhash(pos) ^ self.seed;
        let mut sum = 0.0;
        for (i, m) in moves.iter().enumerate() {
            let mut c = pos.clone();
            c.play_unchecked(m);
            let t = if c.is_checkmate() { 1.0 } else { 1.0 - self.value(&c) };
            let hm = mix(h ^ mix(m.to() as u64 * 64 + m.from().map_or(0, |x| x as u64) + 7));
            q[i] = (t + self.qn * gauss(hm)).clamp(0.0, 1.0) as f32;
            let blind = if unit(hm ^ 99) < self.blind { 6.0 } else { 0.0 };
            let x = ((t + 0.04 * gauss(hm ^ 55)) / 0.05 - blind).exp();
            p[i] = x as f32;
            sum += x;
        }
        debug_assert!(moves.len() <= l);
        p[..moves.len()].iter_mut().for_each(|x| *x = (*x as f64 / sum) as f32);
        self.value(pos)
    }
}

fn prm_of(spec: &str) -> Params {
    let mut p = Params {
        c_puct: 0.5, fpu: 0.15, q_init: 0.5, vl_batch: 8, tb: None, tb_max: 0, cache: Cache::new(0), contempt: 0.0,
        memory: Memory { lambda: 0.0, kappa: 30.0, alpha: 0.5, decay: 0.7 },
        light: Light { eps0: 0.0, eps1: 0.0, sigma: 0.1, tau: 3.0, beta: 1.0 },
        reflex: Reflex { beta: 5.0, kappa: 20.0, decay: 0.5 },
        forget: 8.0, anchor: 1.0, root_c: 1.0, fog: 0.0, sweep: 0.0, live: false, grow: 0.0, duel: 0.0, sharp: 0.0, crowd: 0.0, trap: 0.0, scl: 0.0, haste: 0.0, vloss: 1.0, haste_q: 0.8,
    };
    let mut light = 2.0;
    for kv in spec.split(',').filter(|x| !x.is_empty()) {
        let (k, v) = kv.split_once('=').unwrap();
        let v: f64 = v.parse().unwrap();
        match k {
            "c_puct" => p.c_puct = v, "fpu" => p.fpu = v, "q_init" => p.q_init = v, "light" => light = v,
            "memory" => p.memory.lambda = v, "reflex" => p.reflex.beta = v, "forget" => p.forget = v,
            "anchor" => p.anchor = v, "root_c" => p.root_c = v, "fog" => p.fog = v,
            "sweep" => p.sweep = v, "live" => p.live = v != 0.0, "grow" => p.grow = v, "duel" => p.duel = v,
            _ => panic!("tham số lạ {k}"),
        }
    }
    (p.light.eps0, p.light.eps1) = (0.03 * light, 0.12 * light); // như search_v5.py
    p
}

fn think(old: &mut Option<Tree>, fen: &str, ucis: &[String], nodes: u64, prm: &Params, md: &Fake) -> String {
    let mut t = Tree::new(fen, ucis, Some(nodes)).unwrap();
    if let Some(o) = old {
        t.graft_from(o, &ucis[o.ucis.len()..], 1.0);
        t.inherit_memory(o, &prm.memory);
        t.inherit_reflex(o, &prm.reflex);
    }
    while !t.done {
        t.collect(prm);
        let jobs = t.batches.back().unwrap();
        let l = jobs.iter().map(|j| j.moves.len()).max().unwrap_or(1);
        let (mut v, mut p, mut q) = (vec![], vec![0f32; jobs.len() * l], vec![f32::NAN; jobs.len() * l]);
        for (k, j) in jobs.iter().enumerate() {
            v.push(md.eval(&j.pos, &j.moves, l, &mut p[k * l..(k + 1) * l], &mut q[k * l..(k + 1) * l]) as f32);
        }
        let d = vec![0.0f32; v.len()];
        let sd: Vec<f32> = jobs.iter().map(|j| md.sd(&j.pos) as f32).collect();
        t.apply(&v, &d, &sd, &[], &p, &q, l, prm);
    }
    let m = move_uci(&t.e_move[t.chosen(prm.duel)]);
    *old = Some(t);
    m
}

/// Điểm của A.
fn game(fen: &str, a_white: bool, nodes: u64, a: &Params, b: &Params, md: &Fake) -> f64 {
    let mut pos: Chess = fen.parse::<Fen>().unwrap().into_position(CastlingMode::Standard).unwrap();
    let (mut ucis, mut ta, mut tb): (Vec<String>, _, _) = (vec![], None, None);
    let mut seen: HashMap<u64, u8> = HashMap::new();
    while ucis.len() < 240 {
        let legal = pos.legal_moves();
        let a_moves = pos.turn().is_white() == a_white;
        if legal.is_empty() {
            return if !pos.is_check() { 0.5 } else if a_moves { 0.0 } else { 1.0 };
        }
        let n = seen.entry(zhash(&pos)).or_insert(0);
        *n += 1;
        if *n >= 3 || pos.halfmoves() >= 100 || pos.is_insufficient_material() {
            return 0.5;
        }
        let u = if legal.len() == 1 {
            move_uci(&legal[0])
        } else if a_moves {
            think(&mut ta, fen, &ucis, nodes, a, md)
        } else {
            think(&mut tb, fen, &ucis, nodes, b, md)
        };
        pos.play_unchecked(&u.parse::<UciMove>().unwrap().to_move(&pos).unwrap());
        ucis.push(u);
    }
    0.5
}

#[test]
#[ignore]
fn arena() {
    let get = |k: &str| std::env::var(k).unwrap_or_default();
    let (sa, sb) = (get("A"), get("B"));
    let md = Fake { sys: env("SYS", 0.45), noise: env("NOISE", 0.25), qn: env("QN", 0.07), blind: env("BLIND", 0.03), seed: env("SEED", 1.0) as u64, lie: env("LIE", 0.0) != 0.0 };
    let (nodes, pairs, off) = (env("NODES", 400.0) as u64, env("GAMES", 200.0) as usize / 2, env("OFF", 0.0) as usize);
    let fens: Vec<String> = std::fs::read_to_string(get("BOOK")).expect("BOOK=balanced_1000.epd").lines()
        .map(|l| format!("{} 0 1", l.split_whitespace().take(4).collect::<Vec<_>>().join(" "))).collect();
    let next = AtomicUsize::new(0);
    let out = Mutex::new(Vec::new());
    std::thread::scope(|s| {
        for _ in 0..env("THREADS", 3.0) as usize {
            s.spawn(|| {
                let (a, b) = (prm_of(&sa), prm_of(&sb));
                loop {
                    let k = next.fetch_add(1, Ordering::Relaxed);
                    if k >= pairs {
                        break;
                    }
                    let f = &fens[(off + k) % fens.len()];
                    let md = Fake { seed: mix(md.seed ^ (off + k) as u64), ..md }; // mỗi cặp ván một kiểu sai khác
                    let r = [game(f, true, nodes, &a, &b, &md), game(f, false, nodes, &a, &b, &md)];
                    out.lock().unwrap().push(r);
                }
            });
        }
    });
    let r = out.into_inner().unwrap();
    let n = r.len() as f64;
    let m = r.iter().map(|x| (x[0] + x[1]) / 2.0).sum::<f64>() / n;
    let se = (r.iter().map(|x| ((x[0] + x[1]) / 2.0 - m).powi(2)).sum::<f64>() / (n - 1.0) / n).sqrt();
    let elo = |x: f64| -400.0 * (1.0 / x.clamp(1e-3, 0.999) - 1.0).log10();
    let c = |x: f64| r.iter().flatten().filter(|&&y| y == x).count();
    println!("[{sa}] vs [{sb}] {nodes}n seed{}: +{} ={} -{} => {:+.0} ({:+.0}..{:+.0})", md.seed, c(1.0), c(0.5), c(0.0), elo(m), elo(m - 1.96 * se), elo(m + 1.96 * se));
}

/// In hạng r giữa sd model giả báo và |value - value không lỗi| khi cùng mức điểm (v5_main thật: 0.335).
#[test]
#[ignore]
fn fog_signal() {
    let md = Fake { sys: 0.45, noise: 0.25, qn: 0.07, blind: 0.03, seed: 1, lie: env("LIE", 0.0) != 0.0 };
    let clean = Fake { sys: 0.0, noise: 0.0, ..md };
    let mut x: Vec<(f64, f64, f64)> = Vec::new();
    for f in std::fs::read_to_string(std::env::var("BOOK").unwrap()).unwrap().lines() {
        let f = format!("{} 0 1", f.split_whitespace().take(4).collect::<Vec<_>>().join(" "));
        let mut pos: Chess = f.parse::<Fen>().unwrap().into_position(CastlingMode::Standard).unwrap();
        for k in 0..40u64 {
            let l = pos.legal_moves();
            if l.is_empty() {
                break;
            }
            pos.play_unchecked(&l[(mix(zhash(&pos) ^ k) % l.len() as u64) as usize].clone());
            let v = md.value(&pos);
            x.push(((v - 0.5).abs(), md.sd(&pos), (v - clean.value(&pos)).abs()));
        }
    }
    x.sort_by(|a, b| a.0.total_cmp(&b.0));
    let rank = |v: Vec<f64>| {
        let mut o: Vec<usize> = (0..v.len()).collect();
        o.sort_by(|&a, &b| v[a].total_cmp(&v[b]));
        let mut r = vec![0.0; v.len()];
        o.iter().enumerate().for_each(|(k, &i)| r[i] = k as f64 / v.len() as f64 - 0.5);
        r
    };
    let c: Vec<f64> = x.chunks(x.len() / 5 + 1).map(|g| {
        let (a, b) = (rank(g.iter().map(|t| t.1).collect()), rank(g.iter().map(|t| t.2).collect()));
        a.iter().zip(&b).map(|(p, q)| p * q).sum::<f64>() / a.iter().map(|p| p * p).sum::<f64>()
    }).collect();
    let mae = x.iter().map(|t| t.2).sum::<f64>() / x.len() as f64;
    println!("fog_signal: hạng r = {:.3}, MAE value = {mae:.3}, {} thế", c.iter().sum::<f64>() / c.len() as f64, x.len());
}
