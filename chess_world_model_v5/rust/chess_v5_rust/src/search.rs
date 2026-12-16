//! Search PUCT cho v5 bằng Rust (port từ v4.1 `chess_wm_loader/src/search.rs`).
//!
//! Python chỉ gọi model: start(thế cờ) -> { collect() -> GPU -> apply(values, priors, qinit) }* -> results()
//! - Lá được chấm bằng W + 0.5D (Python tính từ head WDL), value ∈ [0, 1] theo bên đi tại nút.
//! - Nước chưa thăm: Q khởi tạo = q_init * q_wdl(s, a) + (1 - q_init) * FPU (q_wdl NaN = không có => FPU).
//! - Đầu vào model như lúc train (REC_CTX): thế hiện tại + 7 thế trước (góc nhìn bên đi hiện tại), 8 bit lặp, nhist.
//!
//! Thống kê cạnh (N, W) theo góc nhìn bên đi nước tại nút.

use crate::action::{chess_to_canonical_board, flip_sq, move_to_canonical_aid};
use numpy::ndarray::{Array1, Array2, Array3};
use numpy::{IntoPyArray, PyReadonlyArray1, PyReadonlyArray2, PyUntypedArrayMethods};
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyDict;
use rayon::prelude::*;
use shakmaty::fen::Fen;
use shakmaty::uci::UciMove;
use shakmaty::zobrist::{Zobrist64, ZobristHash};
use shakmaty::{CastlingMode, Chess, Color, EnPassantMode, Move, MoveList, Position};
use shakmaty_syzygy::{Tablebase, Wdl};
use std::collections::{HashMap, VecDeque};
use std::sync::{Arc, Mutex};

const SHARDS: usize = 64;
const NHIST: usize = 7;

struct CacheEntry {
    v: f32,
    d: f32, // xác suất hòa (cho contempt)
    p: Box<[f32]>,
    q: Box<[f32]>,
}

struct Cache {
    shards: Vec<Mutex<HashMap<(u64, u32), Arc<CacheEntry>>>>,
    cap: usize,
}

impl Cache {
    fn new(size: usize) -> Self {
        Self { shards: (0..SHARDS).map(|_| Mutex::new(HashMap::new())).collect(), cap: size.div_ceil(SHARDS) }
    }
    fn shard(&self, k: &(u64, u32)) -> &Mutex<HashMap<(u64, u32), Arc<CacheEntry>>> {
        &self.shards[(k.0 >> 32) as usize % SHARDS]
    }
    fn get(&self, k: &(u64, u32)) -> Option<Arc<CacheEntry>> {
        self.shard(k).lock().unwrap().get(k).cloned()
    }
    fn put(&self, k: (u64, u32), e: CacheEntry) {
        if self.cap == 0 {
            return;
        }
        let mut s = self.shard(&k).lock().unwrap();
        if s.len() >= self.cap {
            s.clear();
        }
        s.insert(k, Arc::new(e));
    }
    fn clear(&self) {
        for s in &self.shards {
            s.lock().unwrap().clear();
        }
    }
}

#[derive(Clone)]
struct Node {
    first: u32,
    n_moves: u16,
    v: f64,
    hash: u64,
    expanded: bool,
    terminal: bool,
    pending: bool,
}

/// Bàn cờ tuyệt đối: 1..6 quân Trắng, 7..12 quân Đen, ô theo a1 = 0.
type Abs = [u8; 64];

fn abs_board(pos: &Chess) -> Abs {
    let mut a = [0u8; 64];
    for (sq, pc) in pos.board().clone() {
        let r = pc.role as u8; // shakmaty: Pawn = 1 .. King = 6
        a[sq as usize] = if pc.color == Color::White { r } else { r + 6 };
    }
    a
}

/// Bàn tuyệt đối -> góc nhìn bên đi `stm` (Đen: lật dọc; 1..6 = quân của stm).
fn canon_of(a: &Abs, stm: Color) -> [u8; 64] {
    let black = stm == Color::Black;
    let mut o = [0u8; 64];
    for (s, &c) in a.iter().enumerate() {
        if c == 0 {
            continue;
        }
        let white_pc = c <= 6;
        let r = if white_pc { c } else { c - 6 };
        let mine = white_pc == !black;
        let d = if black { flip_sq(s as u8) } else { s as u8 } as usize;
        o[d] = if mine { r } else { r + 6 };
    }
    o
}

struct Job {
    node: u32,
    path: Vec<(u32, u32)>,
    key: Option<(u64, u32)>,
    moves: MoveList,
    aids: Vec<i16>,
    board: [u8; 64],
    flags: u8,
    ep: u8,
    hist: [[u8; 64]; NHIST],
    rep: u8,
    nhist: u8,
}

#[derive(Default, Clone)]
struct Stats {
    nodes: u64,
    gpu_evals: u64,
    cache_hits: u64,
    tb_hits: u64,
    terminal_hits: u64,
    collisions: u64,
    depth_sum: u64,
    max_depth: u64,
}

struct Tree {
    fen: String,
    ucis: Vec<String>,
    root_pos: Chess,
    history: Vec<u64>,  // hash các thế của ván, tính cả gốc
    h_abs: Vec<Abs>,    // tối đa 8 thế cuối của ván (tính cả gốc), cũ -> mới
    h_rep: Vec<u8>,     // cùng độ dài h_abs: thế đó là thế lặp
    n_plies: usize,     // số nửa nước đã đi trong ván tới gốc
    nodes: Vec<Node>,
    e_move: Vec<Move>,
    e_p: Vec<f64>,
    e_q: Vec<f32>, // q_wdl (W + 0.5D, góc nhìn bên đi tại nút); NaN = không có
    e_n: Vec<f64>,
    e_w: Vec<f64>,
    e_child: Vec<u32>,
    budget: Option<u64>,
    stats: Stats,
    batches: VecDeque<Vec<Job>>, // lá chờ GPU theo lượt collect (tối đa 2 lượt cùng lúc: CPU gom lượt sau khi GPU chấm lượt trước)
    root_sent: bool,
    reused: u64, // số lượt thăm giữ lại từ cây của nước trước
    root_v_raw: f64,
    idle: u32,
    done: bool,
}

struct Params {
    c_puct: f64,
    fpu: f64,
    q_init: f64,
    vl_batch: u64,
    tb: Option<Tablebase<Chess>>,
    tb_max: usize,
    cache: Cache,
    contempt: f64, // hòa kém hơn bao nhiêu với bên đi ở GỐC (dương = gốc không muốn hòa); hòa của đối phương tốt lên tương ứng
}

enum Descend {
    Collision,
    Revisit,
    New,
}

fn zhash(pos: &Chess) -> u64 {
    pos.zobrist_hash::<Zobrist64>(EnPassantMode::Legal).0
}

fn move_uci(m: &Move) -> String {
    m.to_uci(CastlingMode::Standard).to_string()
}

fn move_aid(m: &Move, black: bool) -> i16 {
    move_to_canonical_aid(m, black).expect("nước hợp lệ phải có action id") as i16
}

/// Lặp trong một dãy hash (cũ -> mới), python-chess is_repetition(2): thế cuối đã xuất hiện trước đó (cách 4, 6, ... nửa nước).
fn repeated_in(seq: &[u64], hmc: u32) -> bool {
    let n = seq.len() - 1;
    let h = seq[n];
    let mut back = 4;
    while back <= hmc as usize && back <= n {
        if seq[n - back] == h {
            return true;
        }
        back += 2;
    }
    false
}

impl Tree {
    fn new(fen: &str, ucis: &[String], budget: Option<u64>) -> Result<Self, String> {
        let mut pos: Chess = fen
            .parse::<Fen>()
            .map_err(|e| format!("{fen}: {e}"))?
            .into_position(CastlingMode::Standard)
            .map_err(|e| format!("{fen}: {e}"))?;
        let mut history = vec![zhash(&pos)];
        let mut hmcs = vec![pos.halfmoves()];
        let mut abs_all = vec![abs_board(&pos)];
        let skip = ucis.len().saturating_sub(NHIST); // chỉ cần bàn cờ của 8 thế cuối
        for (i, u) in ucis.iter().enumerate() {
            let m = u
                .parse::<UciMove>()
                .map_err(|e| format!("{u}: {e}"))?
                .to_move(&pos)
                .map_err(|e| format!("{fen} + {u}: {e}"))?;
            pos.play_unchecked(&m);
            history.push(zhash(&pos));
            hmcs.push(pos.halfmoves());
            if i + 1 >= skip {
                abs_all.push(abs_board(&pos));
            }
        }
        let n = history.len();
        let k0 = n - abs_all.len().min(NHIST + 1);
        let h_abs: Vec<Abs> = abs_all[abs_all.len() - (n - k0)..].to_vec();
        let h_rep: Vec<u8> = (k0..n).map(|i| repeated_in(&history[..=i], hmcs[i]) as u8).collect();
        let h = history[n - 1];
        let mut t = Tree {
            fen: fen.to_string(),
            ucis: ucis.to_vec(),
            root_pos: pos,
            history,
            h_abs,
            h_rep,
            n_plies: ucis.len(),
            nodes: Vec::with_capacity(4096),
            e_move: Vec::new(),
            e_p: Vec::new(),
            e_q: Vec::new(),
            e_n: Vec::new(),
            e_w: Vec::new(),
            e_child: Vec::new(),
            budget,
            stats: Stats::default(),
            batches: VecDeque::new(),
            root_sent: false,
            reused: 0,
            root_v_raw: 0.5,
            idle: 0,
            done: false,
        };
        t.nodes.push(Node { first: 0, n_moves: 0, v: 0.5, hash: h, expanded: false, terminal: false, pending: true });
        Ok(t)
    }

    fn repeated(&self, h: u64, hmc: u32, path: &[(u32, u32)]) -> bool {
        let d = path.len();
        let at = |back: usize| -> Option<u64> {
            if back <= d {
                Some(self.nodes[path[d - back].0 as usize].hash)
            } else {
                let n = self.history.len() - 1;
                (back - d <= n).then(|| self.history[n - (back - d)])
            }
        };
        let mut back = 4;
        while back <= hmc as usize {
            match at(back) {
                Some(x) if x == h => return true,
                None => return false,
                _ => {}
            }
            back += 2;
        }
        false
    }

    /// Job cho thế `pos` ở cuối đường đi; `line` = bàn tuyệt đối các thế trên đường đi (gốc không tính), cũ -> mới,
    /// không gồm `pos`. Thế trên đường đi trong cây không lặp (lặp = hòa, đã dừng ở đó).
    fn make_job(&self, pos: &Chess, line: &[Abs], moves: MoveList, node: u32, path: Vec<(u32, u32)>, key: Option<(u64, u32)>, rep0: u8) -> Job {
        let stm = pos.turn();
        let black = stm == Color::Black;
        let (board, flags, ep) = chess_to_canonical_board(pos);
        let aids = moves.iter().map(|m| move_aid(m, black)).collect();
        let mut hist = [[0u8; 64]; NHIST];
        let mut rep = rep0 & 1;
        let total = self.n_plies + 1 + line.len(); // số thế có thật trước pos: ván trước gốc + gốc + thế trong cây
        let nhist = total.min(NHIST);
        // thế k nửa nước trước pos: k <= line.len() -> line, k = line.len()+1 -> gốc, xa hơn -> lịch sử ván
        for k in 1..=nhist {
            let (a, r) = if k <= line.len() {
                (&line[line.len() - k], 0u8)
            } else {
                let back = k - line.len(); // 1 = gốc
                let i = self.h_abs.len() - back;
                (&self.h_abs[i], self.h_rep[i])
            };
            hist[k - 1] = canon_of(a, stm);
            rep |= r << k;
        }
        Job { node, path, key, aids, moves, board, flags, ep, hist, rep, nhist: nhist as u8 }
    }

    fn select(&self, node: u32, prm: &Params) -> u32 {
        let nd = &self.nodes[node as usize];
        let r = nd.first as usize..nd.first as usize + nd.n_moves as usize;
        let (mut n_sum, mut p_vis, mut any) = (0.0, 0.0, false);
        for i in r.clone() {
            n_sum += self.e_n[i];
            if self.e_n[i] > 0.0 {
                p_vis += self.e_p[i];
                any = true;
            }
        }
        let fpu = if any { nd.v - prm.fpu * f64::sqrt(p_vis) } else { nd.v };
        let sq = f64::max(n_sum, 1.0).sqrt();
        let (mut best, mut best_s) = (r.start, f64::NEG_INFINITY);
        for i in r {
            let n = self.e_n[i];
            let q = if n > 0.0 {
                self.e_w[i] / n
            } else {
                let qi = self.e_q[i];
                if qi.is_nan() { fpu } else { prm.q_init * qi as f64 + (1.0 - prm.q_init) * fpu }
            };
            let s = q + prm.c_puct * self.e_p[i] * (sq / (1.0 + n));
            if s > best_s {
                best = i;
                best_s = s;
            }
        }
        best as u32
    }

    /// leaf_value theo bên đi tại lá; draw = xác suất hòa của lá. Contempt: lá cùng bên với gốc (đường đi chẵn) thì hòa
    /// bị trừ contempt, lá của đối phương thì hòa được cộng.
    fn backup(&mut self, path: &[(u32, u32)], leaf_value: f64, draw: f64, contempt: f64) {
        let s = if path.len() % 2 == 0 { 1.0 } else { -1.0 };
        let leaf_value = leaf_value - s * contempt * draw;
        let mut v = 1.0 - leaf_value;
        for &(_, e) in path.iter().rev() {
            self.e_w[e as usize] += v;
            v = 1.0 - v;
        }
    }

    fn expand(&mut self, node: u32, moves: &MoveList, p: &[f32], q: &[f32], v: f64) {
        let first = self.e_move.len() as u32;
        for (k, m) in moves.iter().enumerate() {
            self.e_move.push(m.clone());
            self.e_p.push(p[k] as f64);
            self.e_q.push(q[k]);
            self.e_n.push(0.0);
            self.e_w.push(0.0);
            self.e_child.push(0);
        }
        let nd = &mut self.nodes[node as usize];
        nd.first = first;
        nd.n_moves = moves.len() as u16;
        nd.v = v;
        nd.expanded = true;
        nd.pending = false;
    }

    fn leaf_value(&self, pos: &Chess, legal: &MoveList, h: u64, path: &[(u32, u32)], prm: &Params) -> (Option<f64>, bool) {
        if legal.is_empty() {
            return (Some(if pos.is_check() { 0.0 } else { 0.5 }), false);
        }
        let hmc = pos.halfmoves();
        if pos.is_insufficient_material() || hmc >= 100 || self.repeated(h, hmc, path) {
            return (Some(0.5), false);
        }
        if let Some(tb) = &prm.tb {
            if pos.board().occupied().count() <= prm.tb_max && pos.castles().is_empty() {
                if let Ok(w) = tb.probe_wdl_after_zeroing(pos) {
                    let v = match w {
                        Wdl::Win => 1.0,
                        Wdl::Loss => 0.0,
                        _ => 0.5,
                    };
                    return (Some(v), true);
                }
            }
        }
        (None, false)
    }

    fn descend(&mut self, prm: &Params) -> Descend {
        let mut pos = self.root_pos.clone();
        let mut path: Vec<(u32, u32)> = Vec::with_capacity(16);
        let mut line: Vec<Abs> = Vec::with_capacity(16); // bàn tuyệt đối các thế đã qua (không gồm gốc, không gồm lá)
        let mut node = 0u32;
        loop {
            let e = self.select(node, prm);
            self.e_n[e as usize] += 1.0;
            if !path.is_empty() {
                line.push(abs_board(&pos));
            }
            path.push((node, e));
            pos.play_unchecked(&self.e_move[e as usize]);
            let child = self.e_child[e as usize];
            if child == 0 {
                break;
            }
            let c = &self.nodes[child as usize];
            if c.pending {
                for &(_, e) in &path {
                    self.e_n[e as usize] -= 1.0;
                }
                return Descend::Collision;
            }
            if c.terminal {
                let v = c.v;
                self.stats.nodes += 1;
                self.stats.terminal_hits += 1;
                self.depth(path.len());
                self.backup(&path, v, (v == 0.5) as u8 as f64, prm.contempt);
                return Descend::Revisit;
            }
            node = child;
        }
        self.depth(path.len());
        let h = zhash(&pos);
        let legal = pos.legal_moves();
        let (exact, from_tb) = self.leaf_value(&pos, &legal, h, &path, prm);
        let id = self.nodes.len() as u32;
        self.e_child[path.last().unwrap().1 as usize] = id;
        self.nodes.push(Node {
            first: 0, n_moves: 0, v: exact.unwrap_or(0.5), hash: h, expanded: false, terminal: exact.is_some(),
            pending: exact.is_none(),
        });
        if let Some(v) = exact {
            self.stats.tb_hits += from_tb as u64;
            self.stats.nodes += 1;
            self.stats.terminal_hits += 1;
            self.backup(&path, v, (v == 0.5) as u8 as f64, prm.contempt);
            return Descend::New;
        }
        let hmc = pos.halfmoves();
        let key = (hmc < 80).then_some((h, hmc / 10));
        if let Some(hit) = key.as_ref().and_then(|k| prm.cache.get(k)) {
            if hit.p.len() == legal.len() {
                self.expand(id, &legal, &hit.p, &hit.q, hit.v as f64);
                self.stats.nodes += 1;
                self.stats.cache_hits += 1;
                self.backup(&path, hit.v as f64, hit.d as f64, prm.contempt);
                return Descend::New;
            }
        }
        // gốc là thế "1 nửa nước trước" của con đầu tiên: line chỉ chứa thế trong cây sau gốc
        let job = self.make_job(&pos, &line, legal, id, path, key, 0);
        self.batches.back_mut().expect("collect() mở lượt trước khi descend").push(job);
        Descend::New
    }

    fn depth(&mut self, d: usize) {
        self.stats.depth_sum += d as u64;
        self.stats.max_depth = self.stats.max_depth.max(d as u64);
    }

    fn collect(&mut self, prm: &Params) {
        self.batches.push_back(Vec::new());
        if self.done {
            return;
        }
        if !self.nodes[0].expanded {
            if self.root_sent {
                return; // gốc đang chờ GPU ở lượt trước
            }
            self.root_sent = true;
            let legal = self.root_pos.legal_moves();
            let rep0 = *self.h_rep.last().unwrap();
            // gốc: thế trước nó đều thuộc lịch sử ván => line rỗng, và bỏ chính gốc khỏi h_abs
            let mut j = self.make_job(&self.root_pos.clone(), &[], legal, 0, Vec::new(), None, rep0);
            // make_job coi h_abs.last() là "1 nửa nước trước" => với gốc phải lùi thêm 1
            let stm = self.root_pos.turn();
            let nh = self.n_plies.min(NHIST);
            j.hist = [[0u8; 64]; NHIST];
            j.rep = rep0 & 1;
            for k in 1..=nh {
                let i = self.h_abs.len() - 1 - k;
                j.hist[k - 1] = canon_of(&self.h_abs[i], stm);
                j.rep |= self.h_rep[i] << k;
            }
            j.nhist = nh as u8;
            self.batches.back_mut().unwrap().push(j);
            return;
        }
        for _ in 0..64 {
            let left = self.budget.map(|b| b.saturating_sub(self.stats.nodes));
            if left == Some(0) {
                self.done = true;
                return;
            }
            let want = left.map_or(prm.vl_batch, |l| l.min(prm.vl_batch));
            let mut n_new = 0;
            for _ in 0..want {
                match self.descend(prm) {
                    Descend::Collision => {
                        self.stats.collisions += 1;
                        break;
                    }
                    Descend::Revisit => {}
                    Descend::New => n_new += 1,
                }
            }
            self.idle = if n_new == 0 { self.idle + 1 } else { 0 };
            if self.idle >= 4 {
                let b = self.most_visited();
                if self.e_n[b] > 0.0 && self.e_w[b] / self.e_n[b] >= 0.99 {
                    self.done = true;
                }
            }
            if self.done || !self.batches.back().unwrap().is_empty() {
                return;
            }
        }
    }

    /// Giữ lại cây: đi theo `extra` (các nửa nước đã đi từ gốc cũ) trong cây `old`; nhánh tới được và đã mở thì chép
    /// cả nhánh (N, W, prior, q) làm cây của gốc mới. Trả số lượt thăm giữ lại (0 = không dùng lại được).
    fn graft_from(&mut self, old: &Tree, extra: &[String]) -> u64 {
        let mut node = 0usize;
        for u in extra {
            let nd = &old.nodes[node];
            if !nd.expanded {
                return 0;
            }
            let r = nd.first as usize..nd.first as usize + nd.n_moves as usize;
            let Some(e) = r.into_iter().find(|&e| move_uci(&old.e_move[e]) == *u) else { return 0 };
            let c = old.e_child[e] as usize;
            if c == 0 {
                return 0;
            }
            node = c;
        }
        let rn = &old.nodes[node];
        if !rn.expanded || rn.terminal || rn.hash != self.nodes[0].hash {
            return 0;
        }
        self.nodes.clear();
        self.e_move.clear();
        self.e_p.clear();
        self.e_q.clear();
        self.e_n.clear();
        self.e_w.clear();
        self.e_child.clear();
        self.nodes.push(rn.clone());
        let mut q: VecDeque<(usize, usize)> = VecDeque::from([(node, 0usize)]);
        while let Some((o, ni)) = q.pop_front() {
            let on = &old.nodes[o];
            let first = self.e_move.len() as u32;
            for e in on.first as usize..on.first as usize + on.n_moves as usize {
                self.e_move.push(old.e_move[e].clone());
                self.e_p.push(old.e_p[e]);
                self.e_q.push(old.e_q[e]);
                self.e_n.push(old.e_n[e]);
                self.e_w.push(old.e_w[e]);
                let c = old.e_child[e] as usize;
                let child = if c != 0 && !old.nodes[c].pending {
                    let id = self.nodes.len();
                    self.nodes.push(old.nodes[c].clone());
                    q.push_back((c, id));
                    id as u32
                } else {
                    0
                };
                self.e_child.push(child);
            }
            self.nodes[ni].first = first;
        }
        let r = 0..self.nodes[0].n_moves as usize;
        let n: f64 = r.map(|i| self.e_n[self.nodes[0].first as usize + i]).sum();
        self.root_sent = true;
        self.root_v_raw = self.nodes[0].v;
        self.reused = n as u64;
        self.reused
    }

    /// Dừng sớm: nước nhiều lượt thăm nhất ở gốc không thể bị vượt dù `remaining` lượt thăm nữa đều dồn cho nước thứ hai.
    fn unbeatable(&self, remaining: f64) -> bool {
        let nd = &self.nodes[0];
        if !nd.expanded {
            return false; // gốc chưa được chấm
        }
        if nd.n_moves < 2 {
            return true;
        }
        let r = nd.first as usize..nd.first as usize + nd.n_moves as usize;
        let (mut a, mut b) = (0.0f64, 0.0f64);
        for i in r {
            let n = self.e_n[i];
            if n > a {
                b = a;
                a = n;
            } else if n > b {
                b = n;
            }
        }
        a - b > remaining
    }

    fn most_visited(&self) -> usize {
        let nd = &self.nodes[0];
        let r = nd.first as usize..nd.first as usize + nd.n_moves as usize;
        let mut b = r.start;
        for i in r {
            if self.e_n[i] > self.e_n[b] {
                b = i;
            }
        }
        b
    }

    fn apply(&mut self, values: &[f32], draws: &[f32], priors: &[f32], qinit: &[f32], l: usize, prm: &Params) {
        for (k, j) in self.batches.pop_front().unwrap_or_default().into_iter().enumerate() {
            let v = values[k];
            let d = draws.get(k).copied().unwrap_or(0.0);
            let n = j.moves.len();
            let p = &priors[k * l..k * l + n];
            let q = &qinit[k * l..k * l + n];
            self.expand(j.node, &j.moves, p, q, v as f64);
            if let Some(key) = j.key {
                prm.cache.put(key, CacheEntry { v, d, p: p.into(), q: q.into() });
            }
            if j.node == 0 {
                self.root_v_raw = v as f64;
            }
            self.backup(&j.path, v as f64, d as f64, prm.contempt);
            self.stats.nodes += 1;
            self.stats.gpu_evals += 1;
        }
    }
}

/// Bể cây search v5. Cache dùng chung giữa các cây và các nước.
#[pyclass]
pub struct PuctPoolV5 {
    prm: Params,
    trees: Vec<Tree>,
    counts: VecDeque<Vec<usize>>, // số lá mỗi cây của từng lượt đang chờ apply (cũ -> mới)
}

#[pymethods]
impl PuctPoolV5 {
    #[new]
    #[pyo3(signature = (c_puct, fpu, q_init, vl_batch, cache_size, syzygy_path=None))]
    fn new(c_puct: f64, fpu: f64, q_init: f64, vl_batch: u64, cache_size: usize, syzygy_path: Option<String>) -> PyResult<Self> {
        let mut tb_max = 0;
        let tb = match syzygy_path {
            Some(p) => {
                let mut t = Tablebase::new();
                t.add_directory(&p).map_err(|e| PyRuntimeError::new_err(format!("{p}: {e}")))?;
                tb_max = t.max_pieces().min(5);
                Some(t)
            }
            None => None,
        };
        Ok(Self {
            prm: Params { c_puct, fpu, q_init, vl_batch: vl_batch.max(1), tb, tb_max, cache: Cache::new(cache_size), contempt: 0.0 },
            trees: Vec::new(),
            counts: VecDeque::new(),
        })
    }

    /// positions: [(FEN đầu ván, [uci...])]. Thế cuối phải còn >= 2 nước hợp lệ.
    /// reuse: ván nào là đi tiếp (tối đa 8 nửa nước) của một cây cũ thì giữ lại nhánh tương ứng. Trả tổng lượt thăm giữ lại.
    #[pyo3(signature = (positions, nodes=None, reuse=true))]
    fn start(&mut self, py: Python<'_>, positions: Vec<(String, Vec<String>)>, nodes: Option<u64>, reuse: bool) -> PyResult<u64> {
        if !self.counts.is_empty() {
            return Err(PyRuntimeError::new_err("start() khi còn lượt chưa apply()"));
        }
        let old = std::mem::take(&mut self.trees);
        let index: HashMap<(&str, &[String]), usize> =
            old.iter().enumerate().map(|(i, t)| ((t.fen.as_str(), t.ucis.as_slice()), i)).collect();
        let r: Result<Vec<Tree>, String> = py.allow_threads(|| {
            positions
                .par_iter()
                .map(|(f, m)| {
                    let mut t = Tree::new(f, m, nodes)?;
                    if reuse {
                        for d in 0..=m.len().min(8) {
                            if let Some(&i) = index.get(&(f.as_str(), &m[..m.len() - d])) {
                                t.graft_from(&old[i], &m[m.len() - d..]);
                                break;
                            }
                        }
                    }
                    Ok(t)
                })
                .collect()
        });
        self.trees = r.map_err(PyValueError::new_err)?;
        Ok(self.trees.iter().map(|t| t.reused).sum())
    }

    /// Mọi cây đã xong, hoặc nước dẫn đầu của mọi cây không thể bị vượt trong `remaining` lượt thăm nữa.
    fn can_stop(&self, remaining: f64) -> bool {
        self.trees.iter().all(|t| t.done || t.unbeatable(remaining))
    }

    /// Tổng lá mới đã chấm (mọi cây) từ lần start() gần nhất.
    fn total_nodes(&self) -> u64 {
        self.trees.iter().map(|t| t.stats.nodes).sum()
    }

    /// Quản lý thời gian (cây đầu tiên): (nước nhiều lượt thăm nhất, q của nó, nước q cao nhất trong các nước được thăm
    /// >= 10% số lượt của nước dẫn đầu, tổng lượt thăm ở gốc). None = gốc chưa mở.
    fn root_status(&self) -> Option<(String, f64, String, f64)> {
        let t = self.trees.first()?;
        let nd = &t.nodes[0];
        if !nd.expanded || nd.n_moves == 0 {
            return None;
        }
        let r = nd.first as usize..nd.first as usize + nd.n_moves as usize;
        let qn = |i: usize| t.e_w[i] / t.e_n[i].max(1.0);
        let mut b = r.start;
        for i in r.clone() {
            if t.e_n[i] > t.e_n[b] || (t.e_n[i] == t.e_n[b] && qn(i) > qn(b)) {
                b = i;
            }
        }
        let floor = (0.1 * t.e_n[b]).max(1.0);
        let mut bq = b;
        for i in r.clone() {
            if t.e_n[i] >= floor && qn(i) > qn(bq) {
                bq = i;
            }
        }
        let total: f64 = r.map(|i| t.e_n[i]).sum();
        Some((move_uci(&t.e_move[b]), qn(b), move_uci(&t.e_move[bq]), total))
    }

    /// Số lượt collect() đang chờ apply().
    fn pending(&self) -> usize {
        self.counts.len()
    }

    /// None = mọi cây xong. Ngược lại dict: board (N,64), flags (N,), ep (N,), hist (N,7,64), rep (N,) bit k = thế k nửa nước trước lặp,
    /// nhist (N,), aids (N,L) -1 = đệm. N có thể = 0: gọi lại.
    fn collect<'py>(&mut self, py: Python<'py>) -> PyResult<Option<Bound<'py, PyDict>>> {
        if self.counts.len() >= 2 {
            return Err(PyRuntimeError::new_err("collect(): đã có 2 lượt chờ apply()"));
        }
        let prm = &self.prm;
        let trees = &mut self.trees;
        py.allow_threads(|| trees.par_iter_mut().for_each(|t| t.collect(prm)));
        let n: usize = self.trees.iter().map(|t| t.batches.back().map_or(0, |b| b.len())).sum();
        if n == 0 {
            // lượt rỗng: bỏ, không cần apply (lượt đang chờ trước đó vẫn giữ nguyên)
            for t in self.trees.iter_mut() {
                t.batches.pop_back();
            }
            if self.trees.iter().all(|t| t.done) {
                return Ok(None);
            }
        }
        let jobs: Vec<&Job> = self.trees.iter().flat_map(|t| t.batches.back().into_iter().flatten()).collect();
        let jobs: Vec<&Job> = if n == 0 { Vec::new() } else { jobs };
        let l = jobs.iter().map(|j| j.aids.len()).max().unwrap_or(1).max(1);
        let mut aids = Array2::<i64>::from_elem((n, l), -1);
        let mut board = Array2::<u8>::zeros((n, 64));
        let mut hist = Array3::<u8>::zeros((n, NHIST, 64));
        for (i, j) in jobs.iter().enumerate() {
            aids.row_mut(i).iter_mut().zip(&j.aids).for_each(|(o, &a)| *o = a as i64);
            board.row_mut(i).iter_mut().zip(&j.board).for_each(|(o, &a)| *o = a);
            for k in 0..NHIST {
                for s in 0..64 {
                    hist[[i, k, s]] = j.hist[k][s];
                }
            }
        }
        let flags: Array1<u8> = jobs.iter().map(|j| j.flags).collect();
        let ep: Array1<u8> = jobs.iter().map(|j| j.ep).collect();
        let rep: Array1<u8> = jobs.iter().map(|j| j.rep).collect();
        let nhist: Array1<u8> = jobs.iter().map(|j| j.nhist).collect();
        if n > 0 {
            self.counts.push_back(self.trees.iter().map(|t| t.batches.back().map_or(0, |b| b.len())).collect());
        }
        let d = PyDict::new_bound(py);
        d.set_item("aids", aids.into_pyarray_bound(py))?;
        d.set_item("board", board.into_pyarray_bound(py))?;
        d.set_item("flags", flags.into_pyarray_bound(py))?;
        d.set_item("ep", ep.into_pyarray_bound(py))?;
        d.set_item("hist", hist.into_pyarray_bound(py))?;
        d.set_item("rep", rep.into_pyarray_bound(py))?;
        d.set_item("nhist", nhist.into_pyarray_bound(py))?;
        Ok(Some(d))
    }

    /// Contempt cho các search sau (theo bên đi ở gốc): 0.1 = hòa của gốc được chấm 0.4 thay vì 0.5.
    fn set_contempt(&mut self, contempt: f64) {
        self.prm.contempt = contempt;
    }

    /// values (N,), priors (N,L), qinit (N,L) cùng thứ tự với aids của collect(); qinit NaN = không có q_wdl.
    /// draws (N,): xác suất hòa của từng lá (cho contempt; bỏ trống = 0).
    #[pyo3(signature = (values, priors, qinit, draws=None))]
    fn apply(
        &mut self,
        py: Python<'_>,
        values: PyReadonlyArray1<'_, f32>,
        priors: PyReadonlyArray2<'_, f32>,
        qinit: PyReadonlyArray2<'_, f32>,
        draws: Option<PyReadonlyArray1<'_, f32>>,
    ) -> PyResult<()> {
        let v = values.as_slice()?;
        let dr: &[f32] = match &draws {
            Some(a) => a.as_slice()?,
            None => &[],
        };
        let p = priors.as_slice()?;
        let q = qinit.as_slice()?;
        let Some(counts) = self.counts.front() else {
            return Err(PyRuntimeError::new_err("apply() khi không có lượt nào chờ"));
        };
        let total: usize = counts.iter().sum();
        let l = priors.shape()[1];
        if v.len() != total || priors.shape()[0] != total || qinit.shape() != priors.shape() {
            return Err(PyValueError::new_err(format!("cần {total} thế, nhận {} / {:?} / {:?}", v.len(), priors.shape(), qinit.shape())));
        }
        let mut off = 0;
        let offs: Vec<usize> = counts.iter().map(|c| { let o = off; off += c; o }).collect();
        let prm = &self.prm;
        let trees = &mut self.trees;
        // mọi cây bỏ lượt cũ nhất (cây không có lá ở lượt đó: lượt rỗng)
        py.allow_threads(|| trees.par_iter_mut().zip(offs).for_each(|(t, o)| t.apply(&v[o..], if dr.is_empty() { &[] } else { &dr[o..] }, &p[o * l..], &q[o * l..], l, prm)));
        self.counts.pop_front();
        Ok(())
    }

    /// Mỗi cây: dict move, raw_move, q, v_raw, visits, pv, và thống kê.
    fn results<'py>(&self, py: Python<'py>) -> PyResult<Vec<Bound<'py, PyDict>>> {
        self.trees
            .iter()
            .map(|t| {
                let nd = &t.nodes[0];
                if !nd.expanded {
                    return Err(PyRuntimeError::new_err("gốc chưa được chấm"));
                }
                let r = nd.first as usize..nd.first as usize + nd.n_moves as usize;
                let qn = |i: usize| t.e_w[i] / t.e_n[i].max(1.0);
                let (mut best, mut raw) = (r.start, r.start);
                for i in r.clone() {
                    if t.e_n[i] > t.e_n[best] || (t.e_n[i] == t.e_n[best] && qn(i) > qn(best)) {
                        best = i;
                    }
                    if t.e_p[i] > t.e_p[raw] {
                        raw = i;
                    }
                }
                if !r.clone().any(|i| t.e_n[i] > 0.0) {
                    best = raw;
                }
                let d = PyDict::new_bound(py);
                d.set_item("move", move_uci(&t.e_move[best]))?;
                d.set_item("raw_move", move_uci(&t.e_move[raw]))?;
                d.set_item("q", if t.e_n[best] > 0.0 { qn(best) } else { nd.v })?;
                d.set_item("v_raw", t.root_v_raw)?;
                d.set_item("reused", t.reused)?;
                let visits = PyDict::new_bound(py);
                for i in r.filter(|&i| t.e_n[i] > 0.0) {
                    visits.set_item(move_uci(&t.e_move[i]), t.e_n[i] as u64)?;
                }
                d.set_item("visits", visits)?;
                // PV bắt đầu bằng đúng nước được chọn (bằng lượt thăm thì nước chọn theo q), sau đó theo lượt thăm
                let mut pv = vec![move_uci(&t.e_move[best])];
                let mut cur = t.e_child[best] as usize;
                while cur != 0 && pv.len() < 12 && t.nodes[cur].expanded {
                    let nd = &t.nodes[cur];
                    let r = nd.first as usize..nd.first as usize + nd.n_moves as usize;
                    let mut b = r.start;
                    r.for_each(|i| if t.e_n[i] > t.e_n[b] { b = i });
                    if t.e_n[b] <= 0.0 {
                        break;
                    }
                    pv.push(move_uci(&t.e_move[b]));
                    if t.e_child[b] == 0 {
                        break;
                    }
                    cur = t.e_child[b] as usize;
                }
                d.set_item("pv", pv)?;
                let s = &t.stats;
                for (k, x) in [
                    ("nodes", s.nodes), ("gpu_evals", s.gpu_evals), ("cache_hits", s.cache_hits), ("tb_hits", s.tb_hits),
                    ("terminal_hits", s.terminal_hits), ("collisions", s.collisions), ("depth_sum", s.depth_sum),
                    ("max_depth", s.max_depth),
                ] {
                    d.set_item(k, x)?;
                }
                Ok(d)
            })
            .collect()
    }

    fn clear_cache(&self) {
        self.prm.cache.clear();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn root_and_child_history_match_full_game() {
        // Ván: 6 nửa nước; gốc sau 4 nửa nước, rồi 2 nửa nước trong cây => job lá phải có lịch sử = 6 thế trước.
        let ucis: Vec<String> = ["e2e4", "e7e5", "g1f3", "b8c6", "f1b5", "a7a6"].iter().map(|s| s.to_string()).collect();
        let start = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1";
        let mut all = vec![start.parse::<Fen>().unwrap().into_position::<Chess>(CastlingMode::Standard).unwrap()];
        for u in &ucis {
            let p = all.last().unwrap().clone();
            let m = u.parse::<UciMove>().unwrap().to_move(&p).unwrap();
            let mut q = p.clone();
            q.play_unchecked(&m);
            all.push(q);
        }
        let t = Tree::new(start, &ucis[..4].to_vec(), None).unwrap();
        let line = vec![abs_board(&all[5])];
        let leaf = &all[6];
        let j = t.make_job(leaf, &line, leaf.legal_moves(), 1, vec![], None, 0);
        assert_eq!(j.nhist, 6);
        for k in 1..=6 {
            assert_eq!(j.hist[k - 1], canon_of(&abs_board(&all[6 - k]), leaf.turn()), "k = {k}");
        }
        assert_eq!(j.hist[6], [0u8; 64]);
        assert_eq!(j.board, canon_of(&abs_board(leaf), leaf.turn()));
    }

    #[test]
    fn unbeatable_needs_expanded_root() {
        let t = Tree::new("4k3/8/8/3q4/8/8/8/3RK3 w - - 0 1", &[], None).unwrap();
        assert!(!t.unbeatable(0.0));
    }

    #[test]
    fn repetition_bits() {
        let ucis: Vec<String> = ["g1f3", "g8f6", "f3g1", "f6g8", "g1f3"].iter().map(|s| s.to_string()).collect();
        let start = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1";
        let t = Tree::new(start, &ucis, None).unwrap();
        // gốc (sau Nf3 lần 2) lặp thế sau nửa nước 1
        assert_eq!(*t.h_rep.last().unwrap(), 1);
        // thế 1 nửa nước trước gốc (thế đầu ván lần 2) cũng lặp
        assert_eq!(t.h_rep[t.h_rep.len() - 2], 1);
    }
}
