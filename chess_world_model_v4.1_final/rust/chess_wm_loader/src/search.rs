//! G3 — Grounded MCTS-PUCT bằng Rust (cùng thuật toán với chess_wm/grounded_search.py, xem tests/test_g3.py).
//!
//! Python chỉ còn làm hai việc: gọi model trên GPU và xử lý gốc đặc biệt (một nước duy nhất / tablebase ở gốc).
//! Vòng lặp:  start(thế cờ) -> { collect() -> GPU -> apply(values, priors) }* -> results()
//! Mỗi cây gom tối đa `vl_batch` lá một lượt (virtual loss); các cây chạy song song bằng rayon.
//!
//! Mọi value ∈ [0, 1]; thống kê cạnh (N, W) theo góc nhìn của bên đi nước tại nút.

use crate::{action_id, flip_sq, role_idx};
use numpy::ndarray::{Array1, Array2, Array3, Array4};
use numpy::{IntoPyArray, PyReadonlyArray1, PyReadonlyArray2, PyUntypedArrayMethods};
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyDict;
use rayon::prelude::*;
use shakmaty::fen::Fen;
use shakmaty::uci::UciMove;
use shakmaty::zobrist::{Zobrist64, ZobristHash};
use shakmaty::{CastlingMode, CastlingSide, Chess, Color, EnPassantMode, Move, MoveList, Position, Role};
use shakmaty_syzygy::{Tablebase, Wdl};
use std::collections::HashMap;
use std::sync::{Arc, Mutex};

const SHARDS: usize = 64;

struct CacheEntry {
    v: f32,
    p: Box<[f32]>,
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
            return; // cache_size = 0: tắt cache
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

struct Node {
    first: u32,
    n_moves: u16,
    v: f64,
    hash: u64,
    expanded: bool,
    terminal: bool,
    pending: bool,
}

/// Một thế cờ chờ GPU. Đầu vào ở dạng gọn (lớp quân từng ô), Python dựng 19 + 16 kênh trên GPU.
struct Job {
    node: u32,
    path: Vec<(u32, u32)>, // (nút, chỉ số cạnh toàn cục)
    key: Option<(u64, u32)>,
    moves: MoveList,
    aids: Vec<i16>,
    board: [u8; 64],
    castling: [u8; 4],
    ep: u8,
    check: u8,
    hmc: f32,
    rep: u8,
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
    root_pos: Chess,
    history: Vec<u64>, // hash các thế của ván, tính cả gốc
    root_rep: u8,
    nodes: Vec<Node>,
    // Cạnh: mảng song song, nút giữ khoảng [first, first + n_moves)
    e_move: Vec<Move>,
    e_p: Vec<f64>,
    e_n: Vec<f64>,
    e_w: Vec<f64>,
    e_child: Vec<u32>, // 0 = chưa có (gốc là nút 0, không bao giờ là con)
    budget: Option<u64>,
    stats: Stats,
    jobs: Vec<Job>,
    root_v_raw: f64,
    idle: u32,
    done: bool,
    won: bool, // dừng vì đã thắng chắc: extend() không mở lại
}

struct Params {
    c_puct: f64,
    fpu: f64,
    vl_batch: u64,
    tb: Option<Tablebase<Chess>>,
    tb_max: usize,
    cache: Cache,
}

enum Descend {
    Collision,
    Revisit,
    New,
}

fn zhash(pos: &Chess) -> u64 {
    pos.zobrist_hash::<Zobrist64>(EnPassantMode::Legal).0
}

/// Bàn cờ dạng gọn, góc nhìn bên đi.
pub struct Compact {
    pub board: [u8; 64],
    pub castling: [u8; 4],
    pub ep: u8,
    pub check: u8,
}

pub fn compact(pos: &Chess) -> Compact {
    let turn = pos.turn();
    let black = turn == Color::Black;
    let mut board = [0u8; 64];
    for (sq, pc) in pos.board().clone() {
        let s = sq as u8;
        let c = if black { flip_sq(s) } else { s } as usize;
        board[c] = (role_idx(pc.role) + if pc.color == turn { 1 } else { 7 }) as u8;
    }
    let cs = pos.castles();
    let castling = [
        cs.has(turn, CastlingSide::KingSide) as u8,
        cs.has(turn, CastlingSide::QueenSide) as u8,
        cs.has(!turn, CastlingSide::KingSide) as u8,
        cs.has(!turn, CastlingSide::QueenSide) as u8,
    ];
    Compact { board, castling, ep: pos.ep_square(EnPassantMode::Legal).map_or(8, |s| s.file() as u8), check: pos.is_check() as u8 }
}

fn make_job(pos: &Chess, moves: MoveList, node: u32, path: Vec<(u32, u32)>, key: Option<(u64, u32)>, rep: u8) -> Job {
    let black = pos.turn() == Color::Black;
    let Compact { board, castling, ep, check } = compact(pos);
    let aids = moves.iter().map(|m| move_aid(m, black)).collect();
    Job {
        node,
        path,
        key,
        aids,
        moves,
        board,
        castling,
        ep,
        check,
        hmc: pos.halfmoves().min(100) as f32 / 100.0,
        rep,
    }
}

fn move_uci(m: &Move) -> String {
    m.to_uci(CastlingMode::Standard).to_string()
}

fn move_aid(m: &Move, black: bool) -> i16 {
    let (from, to, promo) = match *m {
        Move::Castle { king, rook } => {
            // ô đến của vua: cột g hoặc c, cùng hàng
            let side = if (rook as u8) > (king as u8) { 6 } else { 2 };
            (king as u8, (king as u8 & 56) | side, 0)
        }
        Move::Normal { from, to, promotion, .. } => (
            from as u8,
            to as u8,
            match promotion {
                Some(Role::Knight) => 1,
                Some(Role::Bishop) => 2,
                Some(Role::Rook) => 3,
                _ => 0,
            },
        ),
        Move::EnPassant { from, to } => (from as u8, to as u8, 0),
        Move::Put { .. } => unreachable!("cờ vua thường không có nước thả quân"),
    };
    let (u, v) = if black { (flip_sq(from), flip_sq(to)) } else { (from, to) };
    action_id(u, v, promo).expect("nước hợp lệ phải có action id") as i16
}

impl Tree {
    fn new(fen: &str, ucis: &[String], budget: Option<u64>) -> Result<Self, String> {
        let mut pos: Chess = fen
            .parse::<Fen>()
            .map_err(|e| format!("{fen}: {e}"))?
            .into_position(CastlingMode::Standard)
            .map_err(|e| format!("{fen}: {e}"))?;
        let mut history = vec![zhash(&pos)];
        for u in ucis {
            let m = u
                .parse::<UciMove>()
                .map_err(|e| format!("{u}: {e}"))?
                .to_move(&pos)
                .map_err(|e| format!("{fen} + {u}: {e}"))?;
            pos.play_unchecked(&m);
            history.push(zhash(&pos));
        }
        let mut t = Tree {
            root_rep: 0,
            nodes: Vec::with_capacity(1024),
            e_move: Vec::new(),
            e_p: Vec::new(),
            e_n: Vec::new(),
            e_w: Vec::new(),
            e_child: Vec::new(),
            budget,
            stats: Stats::default(),
            jobs: Vec::new(),
            root_v_raw: 0.5,
            idle: 0,
            done: false,
            won: false,
            root_pos: pos,
            history,
        };
        let h = *t.history.last().unwrap();
        t.root_rep = t.repeated(h, t.root_pos.halfmoves(), &[], true) as u8;
        t.nodes.push(Node { first: 0, n_moves: 0, v: 0.5, hash: h, expanded: false, terminal: false, pending: true });
        Ok(t)
    }

    /// Thế có hash `h` (đồng hồ 50 nước `hmc`) đã từng xuất hiện trong ván + đường đi chưa (python-chess is_repetition(2)).
    /// path: các nút từ gốc tới cha của thế này.
    fn repeated(&self, h: u64, hmc: u32, path: &[(u32, u32)], is_root: bool) -> bool {
        let at = |back: usize| -> Option<u64> {
            if is_root {
                let n = self.history.len() - 1;
                return (back <= n).then(|| self.history[n - back]);
            }
            let d = path.len(); // số nửa nước từ gốc tới thế này
            if back <= d {
                Some(self.nodes[path[d - back].0 as usize].hash)
            } else {
                let n = self.history.len() - 1;
                (back - d <= n).then(|| self.history[n - (back - d)])
            }
        };
        let mut back = 4; // lặp sớm nhất sau 4 nửa nước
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
            let q = if n > 0.0 { self.e_w[i] / n } else { fpu };
            let s = q + prm.c_puct * self.e_p[i] * (sq / (1.0 + n));
            if s > best_s {
                best = i;
                best_s = s;
            }
        }
        best as u32
    }

    /// Cộng W dọc đường đi; N đã được cộng lúc chọn (virtual loss).
    fn backup(&mut self, path: &[(u32, u32)], leaf_value: f64) {
        let mut v = 1.0 - leaf_value;
        for &(_, e) in path.iter().rev() {
            self.e_w[e as usize] += v;
            v = 1.0 - v;
        }
    }

    fn expand(&mut self, node: u32, moves: &MoveList, p: &[f32], v: f64) {
        let first = self.e_move.len() as u32;
        for (m, &pi) in moves.iter().zip(p) {
            self.e_move.push(m.clone());
            self.e_p.push(pi as f64);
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
        if pos.is_insufficient_material() || hmc >= 100 || self.repeated(h, hmc, path, false) {
            return (Some(0.5), false);
        }
        if let Some(tb) = &prm.tb {
            if pos.board().occupied().count() <= prm.tb_max && pos.castles().is_empty() {
                if let Ok(w) = tb.probe_wdl_after_zeroing(pos) {
                    let v = match w {
                        Wdl::Win => 1.0,
                        Wdl::Loss => 0.0,
                        _ => 0.5, // hòa, hoặc thắng/thua bị luật 50 nước biến thành hòa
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
        let mut node = 0u32;
        loop {
            let e = self.select(node, prm);
            self.e_n[e as usize] += 1.0;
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
                self.backup(&path, v);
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
            self.backup(&path, v);
            return Descend::New;
        }
        let hmc = pos.halfmoves();
        let key = (hmc < 80).then_some((h, hmc / 10)); // gần luật 50 nước: không cache
        if let Some(hit) = key.as_ref().and_then(|k| prm.cache.get(k)) {
            if hit.p.len() == legal.len() {
                self.expand(id, &legal, &hit.p, hit.v as f64);
                self.stats.nodes += 1;
                self.stats.cache_hits += 1;
                self.backup(&path, hit.v as f64);
                return Descend::New;
            }
        }
        self.jobs.push(make_job(&pos, legal, id, path, key, 0));
        Descend::New
    }

    fn depth(&mut self, d: usize) {
        self.stats.depth_sum += d as u64;
        self.stats.max_depth = self.stats.max_depth.max(d as u64);
    }

    /// Gom lá cho một lượt GPU. Không có lá nào cần GPU thì đi tiếp vài lượt luôn (toàn lá chính xác / cache).
    fn collect(&mut self, prm: &Params) {
        if self.done {
            return;
        }
        if !self.nodes[0].expanded {
            let legal = self.root_pos.legal_moves();
            let j = make_job(&self.root_pos, legal, 0, Vec::new(), None, self.root_rep);
            self.jobs.push(j);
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
            // Nhiều lượt liền chỉ thăm lại lá chính xác VÀ nước tốt nhất đã thắng chắc => thôi search
            self.idle = if n_new == 0 { self.idle + 1 } else { 0 };
            if self.idle >= 4 {
                let b = self.most_visited();
                if self.e_n[b] > 0.0 && self.e_w[b] / self.e_n[b] >= 0.99 {
                    self.done = true;
                    self.won = true;
                }
            }
            if self.done || !self.jobs.is_empty() {
                return;
            }
        }
    }

    /// k cạnh nhiều lượt thăm nhất ở gốc (bằng nhau thì q cao trước), chỉ lấy cạnh đã thăm.
    fn top_edges(&self, k: usize) -> Vec<usize> {
        let nd = &self.nodes[0];
        if !nd.expanded {
            return Vec::new();
        }
        let mut v: Vec<usize> = (nd.first as usize..nd.first as usize + nd.n_moves as usize).filter(|&i| self.e_n[i] > 0.0).collect();
        let key = |i: usize| (self.e_n[i], self.e_w[i] / self.e_n[i]);
        v.sort_by(|&a, &b| key(b).partial_cmp(&key(a)).unwrap()); // sắp ổn định: kết quả tất định
        v.truncate(k);
        v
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

    fn apply(&mut self, values: &[f32], priors: &[f32], l: usize, prm: &Params) {
        for (k, j) in std::mem::take(&mut self.jobs).into_iter().enumerate() {
            let v = values[k];
            let p = &priors[k * l..k * l + j.moves.len()];
            self.expand(j.node, &j.moves, p, v as f64);
            if let Some(key) = j.key {
                prm.cache.put(key, CacheEntry { v, p: p.into() });
            }
            if j.node == 0 {
                self.root_v_raw = v as f64;
            }
            self.backup(&j.path, v as f64);
            self.stats.nodes += 1;
            self.stats.gpu_evals += 1;
        }
    }
}

/// Bể cây search. Một đối tượng = một model (cache dùng chung giữa các cây và các nước của cùng model).
#[pyclass]
pub struct PuctPool {
    prm: Params,
    trees: Vec<Tree>,
    counts: Vec<usize>,
}

#[pymethods]
impl PuctPool {
    #[new]
    #[pyo3(signature = (c_puct, fpu, vl_batch, cache_size, syzygy_path=None))]
    fn new(c_puct: f64, fpu: f64, vl_batch: u64, cache_size: usize, syzygy_path: Option<String>) -> PyResult<Self> {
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
        let cache = Cache::new(cache_size);
        Ok(Self {
            prm: Params { c_puct, fpu, vl_batch: vl_batch.max(1), tb, tb_max, cache },
            trees: Vec::new(),
            counts: Vec::new(),
        })
    }

    /// positions: [(FEN đầu ván, [uci...])]. Thế cuối phải còn >= 2 nước hợp lệ.
    #[pyo3(signature = (positions, nodes=None))]
    fn start(&mut self, py: Python<'_>, positions: Vec<(String, Vec<String>)>, nodes: Option<u64>) -> PyResult<()> {
        let r: Result<Vec<Tree>, String> =
            py.allow_threads(|| positions.par_iter().map(|(f, m)| Tree::new(f, m, nodes)).collect());
        self.trees = r.map_err(PyValueError::new_err)?;
        self.counts.clear();
        Ok(())
    }

    /// None = mọi cây xong. Ngược lại dict các mảng (N có thể = 0: gọi lại).
    fn collect<'py>(&mut self, py: Python<'py>) -> PyResult<Option<Bound<'py, PyDict>>> {
        if !self.counts.is_empty() {
            return Err(PyRuntimeError::new_err("collect() khi chưa apply() lượt trước"));
        }
        let prm = &self.prm;
        let trees = &mut self.trees;
        py.allow_threads(|| trees.par_iter_mut().for_each(|t| t.collect(prm)));
        let n: usize = self.trees.iter().map(|t| t.jobs.len()).sum();
        if n == 0 && self.trees.iter().all(|t| t.done) {
            return Ok(None);
        }
        let jobs: Vec<&Job> = self.trees.iter().flat_map(|t| t.jobs.iter()).collect();
        let l = jobs.iter().map(|j| j.aids.len()).max().unwrap_or(1);
        let mut aids = Array2::<i16>::from_elem((n, l), -1);
        let mut board = Array2::<u8>::zeros((n, 64));
        let mut castling = Array2::<u8>::zeros((n, 4));
        let mut hist = Array2::<f32>::zeros((n, 3));
        for (i, j) in jobs.iter().enumerate() {
            aids.row_mut(i).iter_mut().zip(&j.aids).for_each(|(o, &a)| *o = a);
            board.row_mut(i).iter_mut().zip(&j.board).for_each(|(o, &a)| *o = a);
            castling.row_mut(i).iter_mut().zip(&j.castling).for_each(|(o, &a)| *o = a);
            hist[[i, 0]] = j.hmc;
            hist[[i, 1]] = j.rep as f32;
        }
        let ep: Array1<u8> = jobs.iter().map(|j| j.ep).collect();
        let check: Array1<u8> = jobs.iter().map(|j| j.check).collect();
        self.counts = self.trees.iter().map(|t| t.jobs.len()).collect();
        if n == 0 {
            self.counts.clear();
        }
        let d = PyDict::new_bound(py);
        d.set_item("aids", aids.into_pyarray_bound(py))?;
        d.set_item("board", board.into_pyarray_bound(py))?;
        d.set_item("castling", castling.into_pyarray_bound(py))?;
        d.set_item("hist", hist.into_pyarray_bound(py))?;
        d.set_item("ep", ep.into_pyarray_bound(py))?;
        d.set_item("check", check.into_pyarray_bound(py))?;
        Ok(Some(d))
    }

    fn apply(&mut self, py: Python<'_>, values: PyReadonlyArray1<'_, f32>, priors: PyReadonlyArray2<'_, f32>) -> PyResult<()> {
        let v = values.as_slice()?;
        let p = priors.as_slice()?;
        let total: usize = self.counts.iter().sum();
        let l = priors.shape()[1];
        if v.len() != total || priors.shape()[0] != total {
            return Err(PyValueError::new_err(format!("cần {total} giá trị, nhận {}", v.len())));
        }
        let mut off = 0;
        let offs: Vec<usize> = self.counts.iter().map(|c| { let o = off; off += c; o }).collect();
        let prm = &self.prm;
        let trees = &mut self.trees;
        py.allow_threads(|| {
            trees.par_iter_mut().zip(offs).filter(|(t, _)| !t.jobs.is_empty()).for_each(|(t, o)| t.apply(&v[o..], &p[o * l..], l, prm))
        });
        self.counts.clear();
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
                let searched = r.clone().any(|i| t.e_n[i] > 0.0);
                if !searched {
                    best = raw;
                }
                let d = PyDict::new_bound(py);
                d.set_item("move", move_uci(&t.e_move[best]))?;
                d.set_item("raw_move", move_uci(&t.e_move[raw]))?;
                d.set_item("q", if t.e_n[best] > 0.0 { qn(best) } else { nd.v })?;
                d.set_item("v_raw", t.root_v_raw)?;
                let visits = PyDict::new_bound(py);
                for i in r.filter(|&i| t.e_n[i] > 0.0) {
                    visits.set_item(move_uci(&t.e_move[i]), t.e_n[i] as u64)?;
                }
                d.set_item("visits", visits)?;
                let mut pv = Vec::new();
                let mut cur = 0usize;
                while pv.len() < 12 && t.nodes[cur].expanded {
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

    /// G4: mỗi cây, k nước nhiều lượt thăm nhất ở gốc và nước đáp chính của từng nước. Gọi khi không có lượt GPU đang chờ.
    /// Bàn cờ (T, 1 + 2k): gốc, k thế sau nước đi, k thế sau nước đáp; mask = có thật. aid/reply -1 = trống.
    /// stat (T, k, 8) theo bên đi ở gốc: [n, q, prior, value thế con, con là thế kết thúc, tỉ lệ thăm nước đáp, q nước đáp, prior nước đáp].
    /// depth > 2 (chặng 4.2): đi tiếp theo nước nhiều lượt thăm nhất. Bàn cờ (T, 1 + depth*k): ô của nước thứ l trên biến i = 1 + (l-1)*k + i,
    /// nên phần đầu luôn trùng bản depth = 2. line (T, k, depth, 4) theo bên đi ở gốc: [tỉ lệ thăm, q, prior, value thô của thế].
    #[pyo3(signature = (k, depth=2))]
    fn read<'py>(&self, py: Python<'py>, k: usize, depth: usize) -> PyResult<Bound<'py, PyDict>> {
        let depth = depth.max(2);
        if !self.counts.is_empty() {
            return Err(PyRuntimeError::new_err("read() khi chưa apply() lượt trước"));
        }
        let (nt, m) = (self.trees.len(), 1 + depth * k);
        let mut line = Array4::<f32>::zeros((nt, k, depth, 4));
        let mut board = Array3::<u8>::zeros((nt, m, 64));
        let mut castling = Array3::<u8>::zeros((nt, m, 4));
        let mut hist = Array3::<f32>::zeros((nt, m, 3));
        let mut ep = Array2::<u8>::from_elem((nt, m), 8);
        let mut check = Array2::<u8>::zeros((nt, m));
        let mut mask = Array2::<u8>::zeros((nt, m));
        let mut aid = Array2::<i16>::from_elem((nt, k), -1);
        let mut reply = Array2::<i16>::from_elem((nt, k), -1);
        let mut stat = Array3::<f32>::zeros((nt, k, 8));
        let mut root_v = Array1::<f32>::zeros(nt);
        let mut moves: Vec<Vec<String>> = Vec::with_capacity(nt);
        for (ti, t) in self.trees.iter().enumerate() {
            let mut put = |slot: usize, pos: &Chess, rep: u8| {
                let j = make_job(pos, MoveList::new(), 0, Vec::new(), None, rep);
                (0..64).for_each(|i| board[[ti, slot, i]] = j.board[i]);
                (0..4).for_each(|i| castling[[ti, slot, i]] = j.castling[i]);
                hist[[ti, slot, 0]] = j.hmc;
                hist[[ti, slot, 1]] = j.rep as f32;
                ep[[ti, slot]] = j.ep;
                check[[ti, slot]] = j.check;
                mask[[ti, slot]] = 1;
            };
            put(0, &t.root_pos, t.root_rep);
            root_v[ti] = t.root_v_raw as f32;
            let black = t.root_pos.turn().is_black();
            let top = t.top_edges(k);
            for (i, &e) in top.iter().enumerate() {
                let mut pos = t.root_pos.clone();
                pos.play_unchecked(&t.e_move[e]);
                put(1 + i, &pos, 0);
                aid[[ti, i]] = move_aid(&t.e_move[e], black);
                let c = &t.nodes[t.e_child[e] as usize];
                let mut st = [t.e_n[e], t.e_w[e] / t.e_n[e], t.e_p[e], 1.0 - c.v, c.terminal as u8 as f64, 0.0, 0.0, 0.0];
                if c.expanded {
                    let r = c.first as usize..c.first as usize + c.n_moves as usize;
                    let total: f64 = r.clone().map(|x| t.e_n[x]).sum();
                    let mut b = r.start;
                    r.for_each(|x| if t.e_n[x] > t.e_n[b] { b = x });
                    if t.e_n[b] > 0.0 {
                        pos.play_unchecked(&t.e_move[b]);
                        put(1 + k + i, &pos, 0);
                        reply[[ti, i]] = move_aid(&t.e_move[b], !black);
                        st[5] = t.e_n[b] / total;
                        st[6] = 1.0 - t.e_w[b] / t.e_n[b];
                        st[7] = t.e_p[b];
                    }
                }
                // Cả biến: bước 0 là nước ở gốc, sau đó luôn theo nước nhiều lượt thăm nhất
                let (mut at, mut edge, mut p) = (0usize, e, t.root_pos.clone());
                for l in 0..depth {
                    let nd = &t.nodes[at];
                    let r = nd.first as usize..nd.first as usize + nd.n_moves as usize;
                    let total: f64 = r.map(|x| t.e_n[x]).sum();
                    p.play_unchecked(&t.e_move[edge]);
                    if l >= 2 {
                        put(1 + l * k + i, &p, 0);
                    }
                    let ch = t.e_child[edge] as usize;
                    let mine = |x: f64| if l % 2 == 0 { x } else { 1.0 - x };
                    let row = [t.e_n[edge] / total, mine(t.e_w[edge] / t.e_n[edge]), t.e_p[edge], mine(1.0 - t.nodes[ch].v)];
                    row.iter().enumerate().for_each(|(x, &v)| line[[ti, i, l, x]] = v as f32);
                    let nc = &t.nodes[ch];
                    if ch == 0 || !nc.expanded || nc.n_moves == 0 {
                        break;
                    }
                    let r = nc.first as usize..nc.first as usize + nc.n_moves as usize;
                    let mut b = r.start;
                    r.for_each(|x| if t.e_n[x] > t.e_n[b] { b = x });
                    if t.e_n[b] <= 0.0 {
                        break;
                    }
                    at = ch;
                    edge = b;
                }
                st.iter().enumerate().for_each(|(x, &v)| stat[[ti, i, x]] = v as f32);
            }
            moves.push(top.iter().map(|&e| move_uci(&t.e_move[e])).collect());
        }
        let d = PyDict::new_bound(py);
        d.set_item("board", board.into_pyarray_bound(py))?;
        d.set_item("castling", castling.into_pyarray_bound(py))?;
        d.set_item("hist", hist.into_pyarray_bound(py))?;
        d.set_item("ep", ep.into_pyarray_bound(py))?;
        d.set_item("check", check.into_pyarray_bound(py))?;
        d.set_item("mask", mask.into_pyarray_bound(py))?;
        d.set_item("aid", aid.into_pyarray_bound(py))?;
        d.set_item("reply", reply.into_pyarray_bound(py))?;
        d.set_item("line", line.into_pyarray_bound(py))?;
        d.set_item("stat", stat.into_pyarray_bound(py))?;
        d.set_item("root_v", root_v.into_pyarray_bound(py))?;
        d.set_item("moves", moves)?;
        Ok(d)
    }

    /// Ghi prior mới (T, k) cho k nước mà read(k) trả về, cùng thứ tự (không search gì ở giữa).
    fn set_root_prior(&mut self, priors: PyReadonlyArray2<'_, f32>) -> PyResult<()> {
        let p = priors.as_array();
        if p.shape()[0] != self.trees.len() {
            return Err(PyValueError::new_err("sai số cây"));
        }
        for (t, row) in self.trees.iter_mut().zip(p.rows()) {
            for (i, e) in t.top_edges(row.len()).into_iter().enumerate() {
                t.e_p[e] = row[i] as f64;
            }
        }
        Ok(())
    }

    /// Search tiếp trên cùng cây tới tổng `nodes` (None = không giới hạn). Cây đã thắng chắc thì giữ nguyên.
    #[pyo3(signature = (nodes=None))]
    fn extend(&mut self, nodes: Option<u64>) {
        for t in self.trees.iter_mut() {
            t.budget = nodes;
            t.done = t.won;
        }
    }

    /// Giá trị tablebase (1 / 0.5 / 0) của bên đi; None = không có bảng. Dùng để kiểm tra.
    fn probe(&self, fen: &str) -> PyResult<Option<f64>> {
        let t = Tree::new(fen, &[], None).map_err(PyValueError::new_err)?;
        let (v, from_tb) = t.leaf_value(&t.root_pos, &t.root_pos.legal_moves(), t.nodes[0].hash, &[(0, 0)], &self.prm);
        Ok(v.filter(|_| from_tb))
    }

    fn clear_cache(&self) {
        self.prm.cache.clear();
    }
}
