//! Search PUCT cho v5 bằng Rust (port từ v4.1 `chess_wm_loader/src/search.rs`).
//!
//! Python chỉ gọi model: start(thế cờ) -> { collect() -> GPU -> apply(values, priors, qinit) }* -> results()
//! - Lá được chấm bằng W + 0.5D (Python tính từ head WDL), value ∈ [0, 1] theo bên đi tại nút.
//! - Nước chưa thăm: Q khởi tạo = q_init * q_wdl(s, a) + (1 - q_init) * FPU (q_wdl NaN = không có => FPU).
//! - Đầu vào model như lúc train (REC_CTX): thế hiện tại + 7 thế trước (góc nhìn bên đi hiện tại), 8 bit lặp, nhist.
//!
//! Thống kê cạnh (N, W) theo góc nhìn bên đi nước tại nút.
//!
//! "Trí nhớ ảo tưởng" (set_memory, mặc định TẮT): value của model sai có hệ thống theo kiểu thế. Mỗi nút đã đào sâu ghi
//! delta = Q_con - v_thô vào bảng theo khóa (cấu trúc tốt, chất quân, bên đi); lá mới cùng khóa được chấm
//! v' = v_thô + lambda * sum(w * delta) / (sum(w) + kappa), w = N^alpha. Q_con ở đây chỉ cộng value THÔ của lá (không contempt,
//! không phần đã sửa) nên bảng không tự khuếch đại. Bảng theo ván: sang nước sau thì giữ lại, phần cũ nhân decay.
//!
//! "Đèn soi góc chết" (set_light, mặc định TẮT): nước policy gán ~0 thì PUCT gần như không bao giờ thử. Prior dùng khi chọn nước:
//! P' = (1 - eps) * P + eps * T, T chỉ trên nước CƯỠNG BỨC (chiếu, ăn, phong cấp, dọa quân lớn hơn),
//! T ~ exp(max(SEE, 0) / tau + beta * (q_wdl - v)); eps = eps0 + eps1 * min(1, |Q_con - v_thô| / sigma) * n / (n + 4):
//! nút nào search thấy model đoán sai thì soi rộng hơn (n / (n + 4): vài lá đầu còn nhiễu).
//!
//! "Phản xạ" (set_reflex, mặc định TẮT): search dạy lại POLICY ngay trong ván. Nút có n = 8, 16, 32... lá đo policy đã bỏ lỡ gì:
//! A(s, a) = Q(s, a) - sum_b P(b) Q(b) / sum_b P(b), b chạy trên các nước đã thăm, P = prior GỐC của model, Q từ value thô.
//! Gom A (trọng số w = sqrt(số lá)) theo hai khóa: k1 = (bên, quân, ô đến); k2 = k1 + (quân, ô đến) của nước ngay trước.
//! Ước lượng co hai tầng: a1 = S1 / (D1 + kappa); a2 = (S2 + kappa * a1) / (D2 + kappa), S = sum(w * A), D = sum(w).
//! Prior của nút (tính lúc mở và lại ở mỗi mốc n): P' ~ P * exp(clamp(beta * a2, -3, 3)). Khi tính cho một nút thì TRỪ phần
//! chính nút đó góp: chỉ học từ chỗ khác trong cây, không tự khen mình.
//!
//! "Quên nước dở" (set_forget, mặc định TẮT): PUCT lấy trung bình mọi lượt thăm nên lượt phí vào nước dở vẫn kéo lệch điểm nút.
//! V(s) = (v0 + sum_b w_b Q_b) / (1 + sum_b w_b), w_b = m_b * exp(-gamma * sqrt(m_b) * max(0, Q* - Q_b)),
//! m_b = số lá đã về, Q* = max_b (Q_b - 0.15 / sqrt(m_b)): càng chắc là dở thì càng bị quên. gamma = 0: đúng trung bình thường.
//!
//! "Neo + dồn gốc" (set_focus, mặc định anchor = 1, root_c = 1 = như cũ): anchor = trọng số của điểm model tại chính nút (v0) trong V(s)
//! ở trên, tính như bấy nhiêu lá => nút ít lá bớt bị vài lá nhiễu lôi đi (chỉ có tác dụng khi forget > 0).
//! root_c: nhân c_puct riêng ở GỐC; < 1 = dồn lượt thăm cho các nước đang dẫn.
//!
//! "Sương mù" (set_fog, 0 = TẮT, cần forget > 0): value head (HL-Gauss 64 mức) cho cả phân bố; độ lệch chuẩn sd của nó = model mơ hồ cỡ nào.
//! Lá nặng w = clamp((FOG_SD / sd)^fog, 1/3, 3) thay vì 1 trong V(s) ở trên (cả m_b lẫn neo của nút đó); thế kết thúc / tablebase: w = 3.
//! Đo trên v5_main (4.964 thế có điểm Stockfish): cùng mức điểm, nửa có sd cao sai gấp 1.5 - 2.2 lần nửa có sd thấp.
//!
//! "Tổng kiểm" (set_sweep, 0 = TẮT): nút có >= sweep * (số nước) lượt thăm thì nước nào chưa thăm được thăm một lần (tốn <= 1 / sweep
//! ngân sách). Policy không giấu được nước nào ở nút quan trọng; nên bật forget để các lượt này không kéo lệch điểm nút.
//!
//! "Đấu tay đôi" (set_duel, 0 = TẮT): ở gốc, nước đang dẫn và đối thủ gần nhất (Q cao nhất trong các nước có >= 5% lượt của nó) mà
//! Q chênh < duel thì cứ hai lượt có một lượt dành cho nước ít thăm hơn, tới khi ngang nhau. Nước được đi: Q cao nhất trong các nước
//! có >= 50% lượt thăm của nước dẫn đầu. Sai số giống nhau của model ở hai nước anh em tự triệt tiêu khi so như vậy.
//!
//! "Rát" (set_sharp, 0 = TẮT): contempt kiểu lc0 (WDLRescale). Từ W, L suy ra mu (nhỉnh hơn) và s (độ rối, chặn ở 1.4) của mô hình logistic, rồi
//! mu' = mu + sharp * s^2 cho bên ở gốc. Thế chết gần như không đổi, thế rối được cộng nhiều. Khi bật thì thay cho contempt * D ở lá do model
//! chấm; hòa chắc chắn (lặp, 50 nước, tablebase) vẫn trừ contempt. Dấu theo contempt (ponder đổi dấu).
//!
//! "Giữ quân" (set_crowd, 0 = TẮT): bên ở gốc ghét hòa thêm crowd cho mỗi cặp quân (không kể tốt, vua) đã rời bàn, nên thế càng vơi
//! càng kém hấp dẫn khi còn dễ hòa; sắp thắng (D nhỏ) thì đổi quân gần như không bị phạt. Tính theo số quân tuyệt đối nên cây giữ lại vẫn đúng.
//!
//! "Dứt điểm" (set_haste, 0 = TẮT): như moves-left của lc0. Mỗi cạnh giữ trung bình số nửa nước còn lại M (head moves-left). Lúc CHỌN nhánh, Q được
//! cộng U = -haste * dấu(x) * 0.5 * clamp(0.0027 * (M_con - M_nút), ±0.0345) * (1.6521 a - 0.6521 a^2), x = 2Q - 1, a = max(0, |x| - haste_q) / (1 - haste_q),
//! chỉ khi chính nút có |x| > haste_q: đang hơn thì thích đường ngắn, đang kém thì kéo dài. Điểm Q lưu trong cây không đổi. lc0: haste 1, haste_q 0.8.
//!
//! "Gài bẫy" (set_trap, 0 = TẮT, cần forget > 0): đối thủ thật không đi hoàn hảo. Ở nút tới lượt ĐỐI THỦ của bên ở gốc, điểm nút trả lên là
//! V' = (1 - trap) * V + trap * min(V, sum_b P(b) Q(b) / sum_b P(b)), P = prior gốc của model, Q = điểm search (chưa thăm: q_wdl).
//! Thế mà các nước "tự nhiên" của đối thủ phần nhiều là dở thì được chấm cao hơn thế có nhiều cách đáp ổn. Nút của bên mình giữ nguyên.
//! Bên ở gốc suy từ độ sâu, nên chỉ dùng khi gốc là lượt mình (ponder: đặt 0).
//!
//! "Đóng băng địch" (set_scl, 0 = TẮT): search-contempt (Joshi 2025, arXiv 2504.07757). Nút tới lượt ĐỐI THỦ của bên ở gốc có >= scl lượt thăm thì
//! phân bố lượt thăm bị đóng băng; các lượt sau chia theo đúng tỉ lệ đó (bản tất định của lấy mẫu) và điểm nút là trung bình thường (không quên nước dở),
//! nên lỗi mà đối thủ hay mắc khi nghĩ ít được giữ trong điểm. Gốc phải là lượt mình (ponder: đặt 0).
//!
//! set_pace (mặc định như cũ): live = FPU tính từ điểm search hiện tại của nút thay vì value lúc mở nút (như lc0);
//! grow: c_puct nhân 1 + grow * 2.2315 * ln(1 + N / 38739), grow = 1 là đường tăng của lc0.

use crate::see::{see_move, see_val};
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
use shakmaty::{attacks, CastlingMode, Chess, Color, EnPassantMode, Move, MoveList, Position};
use shakmaty_syzygy::{Tablebase, Wdl};
use std::collections::{HashMap, VecDeque};
use std::sync::{Arc, Mutex};

const SHARDS: usize = 64;
const NHIST: usize = 7;

struct CacheEntry {
    v: f32,
    d: f32, // xác suất hòa (cho contempt)
    sd: f32, // độ bè của value head (cho "sương mù")
    m: f32,  // số nửa nước còn lại (cho "dứt điểm")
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
    v0: f64, // value lúc mở nút, đã tính contempt (cho "quên nước dở")
    v: f64, // value dùng trong search (đã sửa theo trí nhớ nếu bật)
    m0: f64, // số nửa nước còn lại model đoán tại nút (cho "dứt điểm")
    trust: f64, // trọng số w của chính nút theo "sương mù" (1 = bình thường)
    hash: u64,
    expanded: bool,
    terminal: bool,
    pending: bool,
    mem: NodeMem,
    frozen: bool, // đã đóng băng phân bố lượt thăm (e_f)
    lit: bool, // có ít nhất một nước cưỡng bức (e_t của nút cộng lại = 1)
}

/// Phần trí nhớ của một nút (chỉ dùng khi lambda > 0), góc nhìn bên đi tại nút.
#[derive(Clone, Copy, Default)]
struct NodeMem {
    key: u64,
    v_raw: f64,
    w: f64, // tổng value thô của các lá bên dưới
    n: f64, // số lá đã về (không tính virtual loss)
    c_num: f64, // phần nút này đang góp trong bảng
    c_den: f64,
}

struct Memory {
    lambda: f64,
    kappa: f64,
    alpha: f64,
    decay: f64,
}

impl Memory {
    fn on(&self) -> bool {
        self.lambda > 0.0
    }
}

struct Light {
    eps0: f64,
    eps1: f64,
    sigma: f64,
    tau: f64,
    beta: f64,
}

impl Light {
    fn on(&self) -> bool {
        self.eps0 > 0.0 || self.eps1 > 0.0
    }
}

struct Reflex {
    beta: f64,
    kappa: f64,
    decay: f64,
}

impl Reflex {
    fn on(&self) -> bool {
        self.beta > 0.0
    }
}

const REPLY: u32 = 1 << 31; // đánh dấu khóa k2

/// (quân, ô đến) của một nước, 9 bit, khác 0.
fn move_sig(m: &Move) -> u32 {
    ((m.role() as u32) << 6) | m.to() as u32
}

/// k2 của nước `m`; k1 = k2 & 0x3FF.
fn reflex_key(m: &Move, white: bool, prev: u32) -> u32 {
    REPLY | (prev << 10) | ((white as u32) << 9) | move_sig(m)
}

/// Nước cưỡng bức: ăn quân, phong cấp, chiếu, hoặc quân vừa đi dọa một quân đối phương có giá trị lớn hơn nó.
fn is_forcing(pos: &Chess, m: &Move) -> bool {
    if m.is_capture() || m.is_promotion() {
        return true;
    }
    let mut c = pos.clone();
    c.play_unchecked(m);
    if c.is_check() {
        return true;
    }
    if m.is_castle() {
        return false;
    }
    let Some(pc) = c.board().piece_at(m.to()) else { return false };
    let hit = attacks::attacks(m.to(), pc, c.board().occupied()) & c.board().by_color(c.turn());
    hit.into_iter().any(|s| c.board().role_at(s).is_some_and(|r| see_val(r) > see_val(pc.role)))
}

/// Khóa trí nhớ: vị trí tốt hai bên + số quân từng loại + bên đi.
fn mem_key(pos: &Chess) -> u64 {
    let b = pos.board();
    let mix = |h: u64, x: u64| {
        let z = (h ^ x).wrapping_mul(0x9E37_79B9_7F4A_7C15);
        let z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z ^ (z >> 27)
    };
    let mut h = 0x5EED_u64;
    let mut material = pos.turn().is_white() as u64;
    for c in [Color::White, Color::Black] {
        let side = b.by_color(c);
        h = mix(h, (b.pawns() & side).0);
        for bb in [b.knights(), b.bishops(), b.rooks(), b.queens()] {
            material = (material << 4) | (bb & side).count() as u64;
        }
    }
    mix(h, material)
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
    pos: Chess,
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
    mem_hits: u64,  // lá được sửa điểm theo trí nhớ
    mem_shift: f64, // tổng |phần sửa|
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
    e_raw: Vec<f64>, // prior gốc của model (e_p = prior dùng trong search, đã qua phản xạ nếu bật)
    e_m: Vec<f64>, // số lá đã về qua cạnh (e_n trừ virtual loss)
    e_f: Vec<f64>, // phân bố lượt thăm đã đóng băng (cho "đóng băng địch")
    e_l: Vec<f64>, // tổng số nửa nước còn lại, tính từ nút con, của các lá đó (cho "dứt điểm")
    e_k: Vec<f64>, // tổng trọng số "sương mù" của các lá đó (tắt: = e_m)
    e_key: Vec<u32>, // khóa phản xạ k2
    e_c: Vec<(f64, f64)>, // phần cạnh này đang góp vào bảng phản xạ (S, D)
    e_q: Vec<f32>, // q_wdl (W + 0.5D, góc nhìn bên đi tại nút); NaN = không có
    e_t: Vec<f32>, // T của đèn soi (0 = nước không cưỡng bức hoặc đèn tắt)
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
    reflex: HashMap<u32, (f64, f64)>, // khóa k1 / k2 -> (S, D)
    memory: HashMap<u64, (f64, f64)>, // khóa -> (sum w*delta, sum w)
}

struct Params {
    c_puct: f64,
    fpu: f64,
    q_init: f64,
    vl_batch: u64,
    tb: Option<Tablebase<Chess>>,
    tb_max: usize,
    cache: Cache,
    memory: Memory,
    light: Light,
    reflex: Reflex,
    forget: f64,
    anchor: f64,
    root_c: f64,
    fog: f64,
    sweep: f64,
    live: bool,
    grow: f64,
    duel: f64,
    sharp: f64,
    crowd: f64,
    trap: f64,
    scl: f64,
    haste: f64,
    vloss: f64,
    haste_q: f64,
    contempt: f64, // hòa kém hơn bao nhiêu với bên đi ở GỐC (dương = gốc không muốn hòa); hòa của đối phương tốt lên tương ứng
}

enum Descend {
    Collision,
    Revisit,
    New,
}

/// Độ bè (sd của value head) điển hình của v5_main trên thế thường: lá có sd này nặng đúng 1.
const FOG_SD: f64 = 0.06;

/// Trọng số của một lá theo "sương mù"; sd <= 0 = điểm chính xác.
fn fog_weight(fog: f64, sd: f64) -> f64 {
    if fog == 0.0 {
        1.0
    } else {
        (FOG_SD / sd.max(1e-6)).powf(fog).clamp(1.0 / 3.0, 3.0)
    }
}

/// Điểm của lá (góc nhìn bên đi tại lá) sau khi tính thái độ với hòa / thế rối. even = lá cùng bên với gốc.
/// gone = số cặp quân đã rời bàn (cho "giữ quân").
fn attitude(v: f64, d: f64, gone: f64, even: bool, prm: &Params) -> f64 {
    let sign = if even { 1.0 } else { -1.0 };
    if prm.sharp == 0.0 || d >= 0.999 || d < 1e-4 {
        return v - sign * (prm.contempt + prm.contempt.signum() * prm.crowd * gone) * d;
    }
    let logit = |p: f64| {
        let p = p.clamp(1e-4, 1.0 - 1e-4);
        (p / (1.0 - p)).ln()
    };
    let (a, b) = (-logit(1.0 - v - d / 2.0), -logit(v - d / 2.0));
    if a + b <= 1e-3 {
        return v;
    }
    let (s, mu) = ((2.0 / (a + b)).min(1.4), (a - b) / (a + b));
    let win = |mu: f64| {
        let f = |x: f64| 1.0 / (1.0 + (-x).exp());
        0.5 + 0.5 * (f((mu - 1.0) / s) - f((-mu - 1.0) / s))
    };
    // chỉ cộng phần chênh do dịch mu: sharp nhỏ thì về đúng v
    (v + win(mu + sign * prm.contempt.signum() * prm.sharp * s * s) - win(mu)).clamp(0.0, 1.0)
}

/// Dứt điểm (xem đầu file): phần cộng vào Q (thang [0, 1]) của nước có điểm q và dài hơn trung bình dm nửa nước.
fn haste_bonus(q: f64, dm: f64, prm: &Params) -> f64 {
    let x = 2.0 * q - 1.0;
    let a = ((x.abs() - prm.haste_q) / (1.0 - prm.haste_q)).max(0.0);
    -prm.haste * x.signum() * 0.5 * (0.0027 * dm).clamp(-0.0345, 0.0345) * (1.6521 * a - 0.6521 * a * a)
}

fn pairs_gone(pos: &Chess) -> f64 {
    let b = pos.board();
    (16.0 - (b.occupied() & !b.pawns()).count() as f64).max(0.0) / 2.0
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
            e_raw: Vec::new(),
            e_key: Vec::new(),
            e_m: Vec::new(),
            e_f: Vec::new(),
            e_l: Vec::new(),
            e_k: Vec::new(),
            e_c: Vec::new(),
            e_q: Vec::new(),
            e_t: Vec::new(),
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
            reflex: HashMap::new(),
            memory: HashMap::new(),
        };
        t.nodes.push(Node { first: 0, n_moves: 0, v0: 0.5, v: 0.5, m0: 0.0, trust: 1.0, hash: h, expanded: false, terminal: false, pending: true, mem: NodeMem::default(), frozen: false, lit: false });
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
        Job { node, pos: pos.clone(), path, key, aids, moves, board, flags, ep, hist, rep, nhist: nhist as u8 }
    }

    /// Đấu tay đôi: (nước dẫn đầu, đối thủ) ở gốc nếu hai nước còn sát nhau.
    fn rivals(&self, gap: f64) -> Option<(usize, usize)> {
        let nd = &self.nodes[0];
        if gap <= 0.0 || !nd.expanded || nd.n_moves < 2 {
            return None;
        }
        let a = self.most_visited();
        if self.e_m[a] < 20.0 {
            return None;
        }
        let q = |i: usize| self.e_w[i] / self.e_m[i];
        let r = nd.first as usize..nd.first as usize + nd.n_moves as usize;
        let b = r.filter(|&i| i != a && self.e_m[i] >= (0.05 * self.e_n[a]).max(4.0)).max_by(|&x, &y| q(x).total_cmp(&q(y)))?;
        (q(b) > q(a) - gap).then_some((a, b))
    }

    /// Nước được đi: nhiều lượt thăm nhất; khi bật đấu tay đôi thì Q cao nhất trong các nước có >= 50% số lượt đó.
    fn chosen(&self, duel: f64) -> usize {
        let a = self.most_visited();
        if duel <= 0.0 || self.e_m[a] <= 0.0 {
            return a;
        }
        let nd = &self.nodes[0];
        let r = nd.first as usize..nd.first as usize + nd.n_moves as usize;
        let q = |i: usize| self.e_w[i] / self.e_m[i];
        r.filter(|&i| self.e_m[i] > 0.0 && self.e_m[i] >= 0.5 * self.e_m[a]).max_by(|&x, &y| q(x).total_cmp(&q(y))).unwrap_or(a)
    }

    fn select(&self, node: u32, prm: &Params) -> u32 {
        if node == 0 && prm.duel > 0.0 && self.stats.nodes % 2 == 1 {
            if let Some((a, b)) = self.rivals(prm.duel) {
                if self.e_n[b] < self.e_n[a] {
                    return b as u32;
                }
            }
        }
        let nd = &self.nodes[node as usize];
        let r = nd.first as usize..nd.first as usize + nd.n_moves as usize;
        let (mut n_sum, mut p_vis, mut any) = (0.0, 0.0, false);
        let (mut w_sum, mut m_sum) = (nd.v0, 1.0);
        for i in r.clone() {
            n_sum += self.e_n[i];
            w_sum += self.e_w[i];
            m_sum += self.e_m[i];
            if self.e_n[i] > 0.0 {
                p_vis += self.e_p[i];
                any = true;
            }
        }
        if prm.sweep > 0.0 && n_sum >= prm.sweep * nd.n_moves as f64 {
            let hidden = r.clone().filter(|&i| self.e_n[i] == 0.0).max_by(|&a, &b| self.e_p[a].total_cmp(&self.e_p[b]));
            if let Some(i) = hidden {
                return i as u32;
            }
        }
        let base = if prm.live { w_sum / m_sum } else { nd.v };
        let fpu = if any { base - prm.fpu * f64::sqrt(p_vis) } else { base };
        let sq = f64::max(n_sum, 1.0).sqrt();
        let eps = if nd.lit { self.epsilon(&nd.mem, &prm.light) } else { 0.0 };
        let mut c_puct = if node == 0 { prm.c_puct * prm.root_c } else { prm.c_puct };
        if prm.grow > 0.0 {
            c_puct *= 1.0 + prm.grow * 2.2315 * (n_sum / 38739.0).ln_1p();
        }
        // dứt điểm: M trung bình của nút, chỉ tính khi thế đã nghiêng quá ngưỡng
        let hurry = (prm.haste > 0.0 && (2.0 * w_sum / m_sum - 1.0).abs() > prm.haste_q)
            .then(|| (nd.m0 + r.clone().map(|i| self.e_l[i] + self.e_m[i]).sum::<f64>()) / m_sum);
        let (mut best, mut best_s) = (r.start, f64::NEG_INFINITY);
        for i in r {
            let n = self.e_n[i];
            // lượt đang chờ GPU (n - e_m): vloss = 1 coi như thua, 0 = không đụng tới q (như lc0), chỉ làm giảm phần tò mò
            let seen = self.e_m[i] + prm.vloss * (n - self.e_m[i]);
            let q = if n > 0.0 && seen > 0.0 {
                self.e_w[i] / seen
            } else {
                let qi = self.e_q[i];
                if qi.is_nan() { fpu } else { prm.q_init * qi as f64 + (1.0 - prm.q_init) * fpu }
            };
            let p = if eps > 0.0 { (1.0 - eps) * self.e_p[i] + eps * self.e_t[i] as f64 } else { self.e_p[i] };
            let mut s = q + c_puct * p * (sq / (1.0 + n));
            if let Some(m) = hurry {
                if self.e_m[i] > 0.0 {
                    s += haste_bonus(self.e_w[i] / self.e_m[i], self.e_l[i] / self.e_m[i] + 1.0 - m, prm);
                }
            }
            if s > best_s {
                best = i;
                best_s = s;
            }
        }
        best as u32
    }

    /// leaf_value theo bên đi tại lá; draw = xác suất hòa của lá. Contempt: lá cùng bên với gốc (đường đi chẵn) thì hòa
    /// bị trừ contempt, lá của đối phương thì hòa được cộng.
    fn backup(&mut self, path: &[(u32, u32)], leaf_value: f64, draw: f64, gone: f64, weight: f64, ml: f64, prm: &Params) {
        let leaf_value = attitude(leaf_value, draw, gone, path.len() % 2 == 0, prm);
        let mut v = 1.0 - leaf_value;
        for (k, &(_, e)) in path.iter().enumerate().rev() {
            let e = e as usize;
            self.e_m[e] += 1.0;
            self.e_l[e] += ml + (path.len() - 1 - k) as f64;
            self.e_k[e] += weight;
            if prm.forget > 0.0 && k + 1 < path.len() {
                let c = path[k + 1].0;
                let v = if self.nodes[c as usize].frozen { self.plain(c, prm.anchor) } else { self.pooled(c, prm.forget, prm.anchor) };
                // nút ở độ sâu lẻ (k + 1) = lượt đối thủ của bên ở gốc
                let v = if prm.trap > 0.0 && k % 2 == 0 { v - prm.trap * (v - self.natural(c)).max(0.0) } else { v };
                self.e_w[e] = self.e_m[e] * (1.0 - v);
            } else {
                self.e_w[e] += v;
            }
            v = 1.0 - v;
        }
    }

    /// Điểm của nút khi đã quên bớt các nước dở (góc nhìn bên đi tại nút).
    fn pooled(&self, node: u32, gamma: f64, anchor: f64) -> f64 {
        let nd = &self.nodes[node as usize];
        let r = nd.first as usize..nd.first as usize + nd.n_moves as usize;
        let seen = || r.clone().filter(|&i| self.e_m[i] > 0.0).map(|i| (self.e_k[i], self.e_w[i] / self.e_m[i]));
        let top = seen().map(|(m, q)| q - 0.15 / m.sqrt()).fold(f64::NEG_INFINITY, f64::max);
        let anchor = anchor * nd.trust;
        let (mut a, mut b) = (anchor * nd.v0, anchor);
        for (m, q) in seen() {
            let w = m * (-gamma * m.sqrt() * (top - q).max(0.0)).exp();
            a += w * q;
            b += w;
        }
        a / b
    }

    /// Đóng băng địch: nút đủ scl lượt thăm thì chia lượt theo phân bố đã đóng băng; None = chưa đủ.
    fn habit(&mut self, node: u32, scl: f64) -> Option<u32> {
        let nd = &mut self.nodes[node as usize];
        let r = nd.first as usize..nd.first as usize + nd.n_moves as usize;
        let n: f64 = self.e_n[r.clone()].iter().sum();
        if !nd.frozen {
            if n < scl {
                return None;
            }
            nd.frozen = true;
            for i in r.clone() {
                self.e_f[i] = self.e_n[i] / n;
            }
        }
        let lag = |i: usize| self.e_f[i] * (n + 1.0) - self.e_n[i];
        r.filter(|&i| self.e_f[i] > 0.0).max_by(|&a, &b| lag(a).total_cmp(&lag(b))).map(|i| i as u32)
    }

    /// Điểm trung bình thường của nút (góc nhìn bên đi tại nút).
    fn plain(&self, node: u32, anchor: f64) -> f64 {
        let nd = &self.nodes[node as usize];
        let r = nd.first as usize..nd.first as usize + nd.n_moves as usize;
        let a = anchor * nd.trust;
        (a * nd.v0 + self.e_w[r.clone()].iter().sum::<f64>()) / (a + self.e_m[r].iter().sum::<f64>())
    }

    /// Điểm trung bình (góc nhìn bên đi tại nút) nếu bên đi chọn nước theo bản năng, tức theo prior gốc của model.
    fn natural(&self, node: u32) -> f64 {
        let nd = &self.nodes[node as usize];
        let (mut a, mut b) = (0.0, 0.0);
        for i in nd.first as usize..nd.first as usize + nd.n_moves as usize {
            let q = if self.e_m[i] > 0.0 { self.e_w[i] / self.e_m[i] } else { self.e_q[i] as f64 };
            if !q.is_nan() {
                a += self.e_raw[i] * q;
                b += self.e_raw[i];
            }
        }
        if b > 0.0 { a / b } else { nd.v0 }
    }

    fn epsilon(&self, m: &NodeMem, l: &Light) -> f64 {
        let wrong = if m.n > 0.0 { ((m.w / m.n - m.v_raw).abs() / l.sigma).min(1.0) * m.n / (m.n + 4.0) } else { 0.0 };
        l.eps0 + l.eps1 * wrong
    }

    /// Tính T cho các nước của nút vừa mở (gọi ngay sau expand).
    fn shine(&mut self, node: u32, pos: &Chess, raw: f64, l: &Light) {
        if !l.on() {
            return;
        }
        let nd = &self.nodes[node as usize];
        let r = nd.first as usize..nd.first as usize + nd.n_moves as usize;
        let mut sum = 0.0;
        for i in r.clone() {
            if !is_forcing(pos, &self.e_move[i]) {
                continue;
            }
            let dq = if self.e_q[i].is_nan() { 0.0 } else { self.e_q[i] as f64 - raw };
            let see = see_move(pos, &self.e_move[i]).clamp(0, 9) as f64;
            let t = (see / l.tau + l.beta * dq).exp();
            self.e_t[i] = t as f32;
            sum += t;
        }
        if sum > 0.0 {
            r.for_each(|i| self.e_t[i] = (self.e_t[i] as f64 / sum) as f32);
            self.nodes[node as usize].lit = true;
        }
    }

    /// Ghi value THÔ của một lá vào mọi nút trên đường đi (đèn soi cũng cần); nếu trí nhớ bật thì cập nhật phần góp trong bảng.
    fn remember(&mut self, path: &[(u32, u32)], raw_leaf: f64, prm: &Params) {
        let mem = &prm.memory;
        if !mem.on() && !prm.light.on() && !prm.reflex.on() {
            return;
        }
        let mut v = 1.0 - raw_leaf;
        for &(node, _) in path.iter().rev() {
            let m = &mut self.nodes[node as usize].mem;
            m.w += v;
            m.n += 1.0;
            if !mem.on() {
                v = 1.0 - v;
                continue;
            }
            let den = m.n.powf(mem.alpha);
            let num = den * (m.w / m.n - m.v_raw);
            let e = self.memory.entry(m.key).or_insert((0.0, 0.0));
            e.0 += num - m.c_num;
            e.1 += den - m.c_den;
            m.c_num = num;
            m.c_den = den;
            v = 1.0 - v;
        }
        if prm.reflex.on() {
            for &(node, _) in path.iter().rev() {
                let n = self.nodes[node as usize].mem.n as u64;
                if n >= 8 && n.is_power_of_two() {
                    self.learn(node);
                    self.reprior(node, &prm.reflex);
                }
            }
        }
    }

    /// Phản xạ: tính lại phần nút này góp vào bảng, từ value thô của các con (không contempt, không virtual loss).
    fn learn(&mut self, node: u32) {
        let nd = &self.nodes[node as usize];
        let r = nd.first as usize..nd.first as usize + nd.n_moves as usize;
        let mut seen: Vec<(usize, f64, f64)> = Vec::new();
        let (mut pq, mut ps) = (0.0, 0.0);
        for i in r {
            let c = &self.nodes[self.e_child[i] as usize];
            if self.e_child[i] == 0 || c.pending {
                continue;
            }
            let (q, n) = if c.terminal { (1.0 - c.v, self.e_n[i].max(1.0)) } else { (1.0 - (c.mem.v_raw + c.mem.w) / (1.0 + c.mem.n), 1.0 + c.mem.n) };
            let p = self.e_raw[i].max(1e-9);
            pq += p * q;
            ps += p;
            seen.push((i, q, n));
        }
        if seen.len() < 2 {
            return;
        }
        for (i, q, n) in seen {
            let w = n.sqrt();
            let new = (w * (q - pq / ps), w);
            let old = std::mem::replace(&mut self.e_c[i], new);
            for k in [self.e_key[i], self.e_key[i] & 0x3FF] {
                let e = self.reflex.entry(k).or_insert((0.0, 0.0));
                e.0 += new.0 - old.0;
                e.1 += new.1 - old.1;
            }
        }
    }

    /// Phản xạ: P' của nút từ prior gốc và bảng hiện tại (trừ phần nút này góp).
    fn reprior(&mut self, node: u32, x: &Reflex) {
        if !x.on() || self.reflex.is_empty() {
            return;
        }
        let nd = &self.nodes[node as usize];
        let r = nd.first as usize..nd.first as usize + nd.n_moves as usize;
        let (mut s0, mut s1) = (0.0, 0.0);
        for i in r.clone() {
            let own = self.e_c[i];
            let get = |k: u32| self.reflex.get(&k).map_or((0.0, 0.0), |t| (t.0 - own.0, (t.1 - own.1).max(0.0)));
            let (n1, d1) = get(self.e_key[i] & 0x3FF);
            let (n2, d2) = get(self.e_key[i]);
            let a = (n2 + x.kappa * n1 / (d1 + x.kappa)) / (d2 + x.kappa);
            self.e_p[i] = self.e_raw[i] * (x.beta * a).clamp(-3.0, 3.0).exp();
            s0 += self.e_raw[i];
            s1 += self.e_p[i];
        }
        if s1 > 0.0 {
            r.for_each(|i| self.e_p[i] *= s0 / s1);
        }
    }

    /// Nhận bảng phản xạ của nước trước: phần của các nút còn giữ thì nguyên vẹn, phần còn lại nhân decay.
    fn inherit_reflex(&mut self, old: &Tree, x: &Reflex) {
        if !x.on() {
            return;
        }
        let mut live: HashMap<u32, (f64, f64)> = HashMap::new();
        for (&k2, c) in self.e_key.iter().zip(&self.e_c).filter(|(_, c)| c.1 > 0.0) {
            for k in [k2, k2 & 0x3FF] {
                let e = live.entry(k).or_insert((0.0, 0.0));
                e.0 += c.0;
                e.1 += c.1;
            }
        }
        self.reflex = old
            .reflex
            .iter()
            .filter_map(|(&k, &(num, den))| {
                let (ln, ld) = live.get(&k).copied().unwrap_or((0.0, 0.0));
                let d = ld + x.decay * (den - ld).max(0.0);
                (ld > 0.0 || d >= 0.5).then_some((k, (ln + x.decay * (num - ln), d)))
            })
            .collect();
    }

    /// Value của lá sau khi sửa theo trí nhớ; đồng thời ghi khóa và value thô vào nút.
    fn corrected(&mut self, node: u32, pos: &Chess, raw: f64, mem: &Memory) -> f64 {
        self.nodes[node as usize].mem.v_raw = raw;
        if !mem.on() {
            return raw;
        }
        let key = mem_key(pos);
        self.nodes[node as usize].mem = NodeMem { key, v_raw: raw, ..NodeMem::default() };
        let Some(&(num, den)) = self.memory.get(&key) else { return raw };
        let v = (raw + mem.lambda * num / (den + mem.kappa)).clamp(0.0, 1.0);
        self.stats.mem_hits += 1;
        self.stats.mem_shift += (v - raw).abs();
        v
    }

    /// Nhận trí nhớ của cây trước cùng ván (gọi sau graft_from): phần của các nút còn giữ trong cây thì nguyên vẹn
    /// (chúng còn cập nhật tiếp), phần còn lại nhân decay, bỏ khóa gần như hết trọng số.
    fn inherit_memory(&mut self, old: &Tree, mem: &Memory) {
        if !mem.on() {
            return;
        }
        let mut live: HashMap<u64, (f64, f64)> = HashMap::new();
        for m in self.nodes.iter().map(|n| &n.mem).filter(|m| m.c_den > 0.0) {
            let e = live.entry(m.key).or_insert((0.0, 0.0));
            e.0 += m.c_num;
            e.1 += m.c_den;
        }
        self.memory = old
            .memory
            .iter()
            .filter_map(|(&k, &(num, den))| {
                let (ln, ld) = live.get(&k).copied().unwrap_or((0.0, 0.0));
                let d = ld + mem.decay * (den - ld).max(0.0);
                (ld > 0.0 || d >= 0.5).then_some((k, (ln + mem.decay * (num - ln), d)))
            })
            .collect();
    }

    fn expand(&mut self, node: u32, prev: Option<u32>, white: bool, moves: &MoveList, p: &[f32], q: &[f32], v: f64) {
        let first = self.e_move.len() as u32;
        let prev = prev.map_or(0, |e| move_sig(&self.e_move[e as usize]));
        for (k, m) in moves.iter().enumerate() {
            self.e_move.push(m.clone());
            self.e_p.push(p[k] as f64);
            self.e_raw.push(p[k] as f64);
            self.e_key.push(reflex_key(m, white, prev));
            self.e_c.push((0.0, 0.0));
            self.e_q.push(q[k]);
            self.e_t.push(0.0);
            self.e_n.push(0.0);
            self.e_m.push(0.0);
            self.e_f.push(0.0);
            self.e_l.push(0.0);
            self.e_k.push(0.0);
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
            // độ sâu lẻ = lượt đối thủ của bên ở gốc
            let habit = if prm.scl > 0.0 && path.len() % 2 == 1 { self.habit(node, prm.scl) } else { None };
            let e = habit.unwrap_or_else(|| self.select(node, prm));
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
                let (v, ml) = (c.v, c.m0);
                self.stats.nodes += 1;
                self.stats.terminal_hits += 1;
                self.depth(path.len());
                self.backup(&path, v, (v == 0.5) as u8 as f64, pairs_gone(&pos), fog_weight(prm.fog, 0.0), ml, prm);
                self.remember(&path, v, prm);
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
            first: 0, n_moves: 0, v0: 0.5, v: exact.unwrap_or(0.5), m0: 0.0, trust: 1.0, hash: h, expanded: false, terminal: exact.is_some(),
            pending: exact.is_none(), mem: NodeMem::default(), frozen: false, lit: false,
        });
        if let Some(v) = exact {
            // hết ván: còn 0 nửa nước; tablebase: không biết còn bao lâu, lấy theo nút cha
            let ml = if from_tb { self.nodes[path.last().unwrap().0 as usize].m0 } else { 0.0 };
            self.nodes[id as usize].m0 = ml;
            self.stats.tb_hits += from_tb as u64;
            self.stats.nodes += 1;
            self.stats.terminal_hits += 1;
            self.backup(&path, v, (v == 0.5) as u8 as f64, pairs_gone(&pos), fog_weight(prm.fog, 0.0), ml, prm);
            self.remember(&path, v, prm);
            return Descend::New;
        }
        let hmc = pos.halfmoves();
        let key = (hmc < 80).then_some((h, hmc / 10));
        if let Some(hit) = key.as_ref().and_then(|k| prm.cache.get(k)) {
            if hit.p.len() == legal.len() {
                let v = self.corrected(id, &pos, hit.v as f64, &prm.memory);
                let w = fog_weight(prm.fog, hit.sd as f64);
                self.nodes[id as usize].trust = w;
                self.nodes[id as usize].m0 = hit.m as f64;
                self.expand(id, path.last().map(|x| x.1), pos.turn().is_white(), &legal, &hit.p, &hit.q, v);
                self.reprior(id, &prm.reflex);
                self.shine(id, &pos, hit.v as f64, &prm.light);
                self.stats.nodes += 1;
                self.stats.cache_hits += 1;
                self.nodes[id as usize].v0 = attitude(v, hit.d as f64, pairs_gone(&pos), path.len() % 2 == 0, prm);
                self.backup(&path, v, hit.d as f64, pairs_gone(&pos), w, hit.m as f64, prm);
                self.remember(&path, hit.v as f64, prm);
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
    /// keep < 1: N và W nhân keep (Q không đổi, chỉ bớt trọng lượng) => kết quả nghĩ mới lật được ý kiến cũ.
    fn graft_from(&mut self, old: &Tree, extra: &[String], keep: f64) -> u64 {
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
        self.e_raw.clear();
        self.e_key.clear();
        self.e_c.clear();
        self.e_q.clear();
        self.e_t.clear();
        self.e_n.clear();
        self.e_m.clear();
        self.e_f.clear();
        self.e_l.clear();
        self.e_k.clear();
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
                self.e_raw.push(old.e_raw[e]);
                self.e_key.push(old.e_key[e]);
                self.e_c.push(old.e_c[e]);
                self.e_q.push(old.e_q[e]);
                self.e_t.push(old.e_t[e]);
                self.e_n.push(old.e_n[e] * keep);
                self.e_w.push(old.e_w[e] * keep);
                self.e_m.push(old.e_m[e] * keep);
                self.e_f.push(old.e_f[e]);
                self.e_l.push(old.e_l[e] * keep);
                self.e_k.push(old.e_k[e] * keep);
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
        self.root_v_raw = self.nodes[0].mem.v_raw;
        self.reused = (n / keep).round() as u64;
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

    fn apply(&mut self, values: &[f32], draws: &[f32], fogs: &[f32], plies: &[f32], priors: &[f32], qinit: &[f32], l: usize, prm: &Params) {
        for (k, j) in self.batches.pop_front().unwrap_or_default().into_iter().enumerate() {
            let v = values[k];
            let d = draws.get(k).copied().unwrap_or(0.0);
            let n = j.moves.len();
            let p = &priors[k * l..k * l + n];
            let q = &qinit[k * l..k * l + n];
            let vc = self.corrected(j.node, &j.pos, v as f64, &prm.memory);
            let sd = fogs.get(k).copied().unwrap_or(FOG_SD as f32);
            let w = fog_weight(prm.fog, sd as f64);
            let ml = plies.get(k).copied().unwrap_or(0.0);
            self.nodes[j.node as usize].trust = w;
            self.nodes[j.node as usize].m0 = ml as f64;
            self.expand(j.node, j.path.last().map(|x| x.1), j.pos.turn().is_white(), &j.moves, p, q, vc);
            self.reprior(j.node, &prm.reflex);
            self.shine(j.node, &j.pos, v as f64, &prm.light);
            if let Some(key) = j.key {
                prm.cache.put(key, CacheEntry { v, d, sd, m: ml, p: p.into(), q: q.into() });
            }
            if j.node == 0 {
                self.root_v_raw = v as f64;
            }
            self.nodes[j.node as usize].v0 = attitude(vc, d as f64, pairs_gone(&j.pos), j.path.len() % 2 == 0, prm);
            self.backup(&j.path, vc, d as f64, pairs_gone(&j.pos), w, ml as f64, prm);
            self.remember(&j.path, v as f64, prm);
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
            prm: Params { c_puct, fpu, q_init, vl_batch: vl_batch.max(1), tb, tb_max, cache: Cache::new(cache_size), contempt: 0.0,
                memory: Memory { lambda: 0.0, kappa: 30.0, alpha: 0.5, decay: 0.7 },
                light: Light { eps0: 0.0, eps1: 0.0, sigma: 0.1, tau: 3.0, beta: 1.0 },
                reflex: Reflex { beta: 0.0, kappa: 20.0, decay: 0.5 }, forget: 0.0, anchor: 1.0, root_c: 1.0, fog: 0.0, sweep: 0.0, live: false, grow: 0.0, duel: 0.0, sharp: 0.0, crowd: 0.0, trap: 0.0, scl: 0.0, haste: 0.0, vloss: 1.0, haste_q: 0.8 },
            trees: Vec::new(),
            counts: VecDeque::new(),
        })
    }

    /// positions: [(FEN đầu ván, [uci...])]. Thế cuối phải còn >= 2 nước hợp lệ.
    /// reuse: ván nào là đi tiếp (tối đa 8 nửa nước) của một cây cũ thì giữ lại nhánh tương ứng. Trả tổng lượt thăm giữ lại.
    /// keep: trọng lượng của lượt thăm cũ trong (0, 1]; 1 = như mới.
    #[pyo3(signature = (positions, nodes=None, reuse=true, keep=1.0))]
    fn start(&mut self, py: Python<'_>, positions: Vec<(String, Vec<String>)>, nodes: Option<u64>, reuse: bool, keep: f64) -> PyResult<u64> {
        if !(keep > 0.0 && keep <= 1.0) {
            return Err(PyValueError::new_err("start: keep phải trong (0, 1]"));
        }
        if !self.counts.is_empty() {
            return Err(PyRuntimeError::new_err("start() khi còn lượt chưa apply()"));
        }
        let old = std::mem::take(&mut self.trees);
        let mem = &self.prm.memory;
        let rfx = &self.prm.reflex;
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
                                t.graft_from(&old[i], &m[m.len() - d..], keep);
                                t.inherit_memory(&old[i], mem);
                                t.inherit_reflex(&old[i], rfx);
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
        self.trees.iter().all(|t| t.done || (t.unbeatable(remaining) && t.rivals(self.prm.duel).is_none()))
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

    /// Trí nhớ ảo tưởng (xem đầu file): lambda_ = 0 là tắt. Đổi tham số thì bỏ các cây đang giữ.
    #[pyo3(signature = (lambda_, kappa=30.0, alpha=0.5, decay=0.7))]
    fn set_memory(&mut self, lambda_: f64, kappa: f64, alpha: f64, decay: f64) -> PyResult<()> {
        if !self.counts.is_empty() {
            return Err(PyRuntimeError::new_err("set_memory() khi còn lượt chưa apply()"));
        }
        if !(0.0..=1.0).contains(&lambda_) || !(kappa > 0.0) || !(0.0..=1.0).contains(&alpha) || !(0.0..=1.0).contains(&decay) {
            return Err(PyValueError::new_err("set_memory: cần lambda, alpha, decay trong [0, 1] và kappa > 0"));
        }
        self.prm.memory = Memory { lambda: lambda_, kappa, alpha, decay };
        self.trees.clear();
        Ok(())
    }

    /// Đèn soi góc chết (xem đầu file): eps0 = eps1 = 0 là tắt. Đổi tham số thì bỏ các cây đang giữ.
    #[pyo3(signature = (eps0, eps1, sigma=0.1, tau=3.0, beta=1.0))]
    fn set_light(&mut self, eps0: f64, eps1: f64, sigma: f64, tau: f64, beta: f64) -> PyResult<()> {
        if !self.counts.is_empty() {
            return Err(PyRuntimeError::new_err("set_light() khi còn lượt chưa apply()"));
        }
        if !(eps0 >= 0.0) || !(eps1 >= 0.0) || !(eps0 + eps1 <= 1.0) || !(sigma > 0.0) || !(tau > 0.0) || !beta.is_finite() {
            return Err(PyValueError::new_err("set_light: cần eps0, eps1 >= 0, eps0 + eps1 <= 1, sigma > 0, tau > 0"));
        }
        self.prm.light = Light { eps0, eps1, sigma, tau, beta };
        self.trees.clear();
        Ok(())
    }

    /// Phản xạ (xem đầu file): beta = 0 là tắt. Đổi tham số thì bỏ các cây đang giữ.
    #[pyo3(signature = (beta, kappa=20.0, decay=0.5))]
    fn set_reflex(&mut self, beta: f64, kappa: f64, decay: f64) -> PyResult<()> {
        if !self.counts.is_empty() {
            return Err(PyRuntimeError::new_err("set_reflex() khi còn lượt chưa apply()"));
        }
        if !(beta >= 0.0 && beta.is_finite()) || !(kappa > 0.0) || !(0.0..=1.0).contains(&decay) {
            return Err(PyValueError::new_err("set_reflex: cần beta >= 0, kappa > 0, decay trong [0, 1]"));
        }
        self.prm.reflex = Reflex { beta, kappa, decay };
        self.trees.clear();
        Ok(())
    }

    /// Quên nước dở (xem đầu file): gamma = 0 là tắt. Đổi tham số thì bỏ các cây đang giữ.
    fn set_forget(&mut self, gamma: f64) -> PyResult<()> {
        if !self.counts.is_empty() {
            return Err(PyRuntimeError::new_err("set_forget() khi còn lượt chưa apply()"));
        }
        if !(gamma >= 0.0 && gamma.is_finite()) {
            return Err(PyValueError::new_err("set_forget: cần gamma >= 0"));
        }
        self.prm.forget = gamma;
        self.trees.clear();
        Ok(())
    }

    /// Neo + dồn gốc (xem đầu file): (1, 1) = như cũ. Đổi tham số thì bỏ các cây đang giữ.
    fn set_focus(&mut self, anchor: f64, root_c: f64) -> PyResult<()> {
        if !self.counts.is_empty() {
            return Err(PyRuntimeError::new_err("set_focus() khi còn lượt chưa apply()"));
        }
        if !(anchor > 0.0 && anchor.is_finite()) || !(root_c > 0.0 && root_c.is_finite()) {
            return Err(PyValueError::new_err("set_focus: cần anchor > 0, root_c > 0"));
        }
        (self.prm.anchor, self.prm.root_c) = (anchor, root_c);
        self.trees.clear();
        Ok(())
    }

    /// Sương mù (xem đầu file): 0 = tắt. Đổi tham số thì bỏ các cây đang giữ.
    fn set_fog(&mut self, fog: f64) -> PyResult<()> {
        if !self.counts.is_empty() {
            return Err(PyRuntimeError::new_err("set_fog() khi còn lượt chưa apply()"));
        }
        if !(0.0..=4.0).contains(&fog) {
            return Err(PyValueError::new_err("set_fog: cần fog trong [0, 4]"));
        }
        self.prm.fog = fog;
        self.trees.clear();
        Ok(())
    }

    /// Tổng kiểm (xem đầu file): 0 = tắt; nếu bật thì phải >= 2 (tốn nhiều nhất 1 / sweep ngân sách).
    fn set_sweep(&mut self, sweep: f64) -> PyResult<()> {
        if !self.counts.is_empty() {
            return Err(PyRuntimeError::new_err("set_sweep() khi còn lượt chưa apply()"));
        }
        if !(sweep == 0.0 || (sweep >= 2.0 && sweep.is_finite())) {
            return Err(PyValueError::new_err("set_sweep: cần 0 hoặc >= 2"));
        }
        self.prm.sweep = sweep;
        self.trees.clear();
        Ok(())
    }

    /// FPU theo điểm search hiện tại (live) và c_puct tăng theo lượt thăm (grow); (false, 0) = như cũ.
    fn set_pace(&mut self, live: bool, grow: f64) -> PyResult<()> {
        if !self.counts.is_empty() {
            return Err(PyRuntimeError::new_err("set_pace() khi còn lượt chưa apply()"));
        }
        if !(grow >= 0.0 && grow.is_finite()) {
            return Err(PyValueError::new_err("set_pace: cần grow >= 0"));
        }
        (self.prm.live, self.prm.grow) = (live, grow);
        self.trees.clear();
        Ok(())
    }

    /// Rát (xem đầu file): 0 = tắt, thử 0.1. Đổi tham số thì bỏ các cây đang giữ.
    fn set_sharp(&mut self, sharp: f64) -> PyResult<()> {
        if !self.counts.is_empty() {
            return Err(PyRuntimeError::new_err("set_sharp() khi còn lượt chưa apply()"));
        }
        if !(0.0..=1.0).contains(&sharp) {
            return Err(PyValueError::new_err("set_sharp: cần sharp trong [0, 1]"));
        }
        self.prm.sharp = sharp;
        self.trees.clear();
        Ok(())
    }

    /// Giữ quân (xem đầu file): 0 = tắt, thử 0.02. Không dùng chung với sharp. Đổi tham số thì bỏ các cây đang giữ.
    fn set_crowd(&mut self, crowd: f64) -> PyResult<()> {
        if !self.counts.is_empty() {
            return Err(PyRuntimeError::new_err("set_crowd() khi còn lượt chưa apply()"));
        }
        if !(0.0..=0.2).contains(&crowd) {
            return Err(PyValueError::new_err("set_crowd: cần crowd trong [0, 0.2]"));
        }
        self.prm.crowd = crowd;
        self.trees.clear();
        Ok(())
    }

    /// Đóng băng địch (xem đầu file): 0 = tắt, thử 8 - 100. Đổi tham số thì bỏ các cây đang giữ.
    fn set_scl(&mut self, scl: f64) -> PyResult<()> {
        if !self.counts.is_empty() {
            return Err(PyRuntimeError::new_err("set_scl() khi còn lượt chưa apply()"));
        }
        if !(scl == 0.0 || (scl >= 1.0 && scl.is_finite())) {
            return Err(PyValueError::new_err("set_scl: cần 0 hoặc >= 1"));
        }
        self.prm.scl = scl;
        self.trees.clear();
        Ok(())
    }

    /// Gài bẫy (xem đầu file): 0 = tắt, thử 0.1 - 0.3. Đổi tham số thì bỏ các cây đang giữ.
    fn set_trap(&mut self, trap: f64) -> PyResult<()> {
        if !self.counts.is_empty() {
            return Err(PyRuntimeError::new_err("set_trap() khi còn lượt chưa apply()"));
        }
        if !(0.0..=1.0).contains(&trap) {
            return Err(PyValueError::new_err("set_trap: cần trap trong [0, 1]"));
        }
        self.prm.trap = trap;
        self.trees.clear();
        Ok(())
    }

    /// Virtual loss khi chấm nhiều lá một lượt: 1 = lá đang chờ tính là thua (cách cũ), 0 = q chỉ tính lá đã về (như lc0).
    fn set_vloss(&mut self, vloss: f64) -> PyResult<()> {
        if self.pending() > 0 {
            return Err(PyRuntimeError::new_err("set_vloss() khi còn lượt chưa apply()"));
        }
        if !(0.0..=1.0).contains(&vloss) {
            return Err(PyValueError::new_err("set_vloss: cần vloss trong [0, 1]"));
        }
        self.prm.vloss = vloss;
        Ok(())
    }

    /// Dứt điểm (xem đầu file): haste 0 = tắt, 1 = mức lc0; haste_q = ngưỡng |2Q - 1| bắt đầu có tác dụng. Đổi tham số thì bỏ các cây đang giữ và cache
    /// (mục cache ghi lúc tắt không có số nước còn lại).
    #[pyo3(signature = (haste, haste_q=0.8))]
    fn set_haste(&mut self, haste: f64, haste_q: f64) -> PyResult<()> {
        if !self.counts.is_empty() {
            return Err(PyRuntimeError::new_err("set_haste() khi còn lượt chưa apply()"));
        }
        if !(0.0..=20.0).contains(&haste) || !(0.0..1.0).contains(&haste_q) {
            return Err(PyValueError::new_err("set_haste: cần haste trong [0, 20], haste_q trong [0, 1)"));
        }
        if haste > 0.0 && self.prm.haste == 0.0 {
            self.prm.cache.clear();
        }
        (self.prm.haste, self.prm.haste_q) = (haste, haste_q);
        self.trees.clear();
        Ok(())
    }

    /// Đấu tay đôi (xem đầu file): khoảng chênh Q coi là "sát nhau", vd 0.03; 0 = tắt.
    fn set_duel(&mut self, duel: f64) -> PyResult<()> {
        if !self.counts.is_empty() {
            return Err(PyRuntimeError::new_err("set_duel() khi còn lượt chưa apply()"));
        }
        if !(0.0..=1.0).contains(&duel) {
            return Err(PyValueError::new_err("set_duel: cần duel trong [0, 1]"));
        }
        self.prm.duel = duel;
        self.trees.clear();
        Ok(())
    }

    /// values (N,), priors (N,L), qinit (N,L) cùng thứ tự với aids của collect(); qinit NaN = không có q_wdl.
    /// draws (N,): xác suất hòa của từng lá (cho contempt; bỏ trống = 0).
    /// plies (N,): số nửa nước còn lại (cho "dứt điểm"; bắt buộc khi haste > 0).
    /// fogs (N,): sd của value head (cho "sương mù"; bỏ trống = bình thường).
    #[pyo3(signature = (values, priors, qinit, draws=None, fogs=None, plies=None))]
    fn apply(
        &mut self,
        py: Python<'_>,
        values: PyReadonlyArray1<'_, f32>,
        priors: PyReadonlyArray2<'_, f32>,
        qinit: PyReadonlyArray2<'_, f32>,
        draws: Option<PyReadonlyArray1<'_, f32>>,
        fogs: Option<PyReadonlyArray1<'_, f32>>,
        plies: Option<PyReadonlyArray1<'_, f32>>,
    ) -> PyResult<()> {
        let v = values.as_slice()?;
        let dr: &[f32] = match &draws {
            Some(a) => a.as_slice()?,
            None => &[],
        };
        let fg: &[f32] = match &fogs {
            Some(a) => a.as_slice()?,
            None => &[],
        };
        let ml: &[f32] = match &plies {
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
        if (!dr.is_empty() && dr.len() != total) || (!fg.is_empty() && fg.len() != total) || (!ml.is_empty() && ml.len() != total) {
            return Err(PyValueError::new_err(format!("draws / fogs / plies phải có {total} phần tử")));
        }
        if self.prm.haste > 0.0 && total > 0 && ml.is_empty() {
            return Err(PyValueError::new_err("haste > 0 thì apply() cần plies"));
        }
        let mut off = 0;
        let offs: Vec<usize> = counts.iter().map(|c| { let o = off; off += c; o }).collect();
        let prm = &self.prm;
        let trees = &mut self.trees;
        // mọi cây bỏ lượt cũ nhất (cây không có lá ở lượt đó: lượt rỗng)
        py.allow_threads(|| trees.par_iter_mut().zip(offs).for_each(|(t, o)| t.apply(&v[o..], if dr.is_empty() { &[] } else { &dr[o..] }, if fg.is_empty() { &[] } else { &fg[o..] }, if ml.is_empty() { &[] } else { &ml[o..] }, &p[o * l..], &q[o * l..], l, prm)));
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
                    if t.e_raw[i] > t.e_raw[raw] {
                        raw = i;
                    }
                }
                if self.prm.duel > 0.0 {
                    best = t.chosen(self.prm.duel);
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
                d.set_item("mem_hits", s.mem_hits)?;
                d.set_item("mem_shift", s.mem_shift / s.mem_hits.max(1) as f64)?;
                d.set_item("mem_keys", t.memory.len())?;
                Ok(d)
            })
            .collect()
    }

    fn clear_cache(&self) {
        self.prm.cache.clear();
    }
}

#[cfg(test)]
#[path = "arena.rs"]
mod arena;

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

    fn params(lambda: f64) -> Params {
        Params { c_puct: 1.75, fpu: 0.15, q_init: 0.5, vl_batch: 8, tb: None, tb_max: 0, cache: Cache::new(10_000), contempt: 0.1,
                 memory: Memory { lambda, kappa: 30.0, alpha: 0.5, decay: 0.7 },
                 light: Light { eps0: 0.0, eps1: 0.0, sigma: 0.1, tau: 3.0, beta: 1.0 },
                 reflex: Reflex { beta: 0.0, kappa: 20.0, decay: 0.5 }, forget: 0.0, anchor: 1.0, root_c: 1.0, fog: 0.0, sweep: 0.0, live: false, grow: 0.0, duel: 0.0, sharp: 0.0, crowd: 0.0, trap: 0.0, scl: 0.0, haste: 0.0, vloss: 1.0, haste_q: 0.8 }
    }

    /// Model giả: value theo hash thế cờ cộng thiên lệch `bias` cho bên Trắng, prior đều.
    fn run_fake(t: &mut Tree, prm: &Params, bias: f64) {
        while !t.done {
            t.collect(prm);
            let jobs = t.batches.back().unwrap();
            let l = jobs.iter().map(|j| j.aids.len()).max().unwrap_or(1);
            let (mut v, mut p) = (vec![], vec![0f32; jobs.len() * l]);
            for (k, j) in jobs.iter().enumerate() {
                let b = if j.pos.turn().is_white() { bias } else { -bias };
                v.push((0.5 + b + (zhash(&j.pos) % 100) as f64 / 1000.0 - 0.05) as f32);
                p[k * l..k * l + j.aids.len()].fill(1.0 / j.aids.len() as f32);
            }
            let q = vec![f32::NAN; p.len()];
            let d = vec![0.4f32; v.len()];
            t.apply(&v, &d, &[], &[], &p, &q, l, prm);
        }
    }

    fn check_table(t: &Tree) {
        let mut sum: HashMap<u64, (f64, f64)> = HashMap::new();
        for m in t.nodes.iter().map(|n| &n.mem).filter(|m| m.c_den > 0.0) {
            let e = sum.entry(m.key).or_insert((0.0, 0.0));
            e.0 += m.n.sqrt() * (m.w / m.n - m.v_raw);
            e.1 += m.n.sqrt();
        }
        assert_eq!(sum.len(), t.memory.len());
        for (k, (a, b)) in sum {
            let (x, y) = t.memory[&k];
            assert!((a - x).abs() < 1e-6 && (b - y).abs() < 1e-6, "{a} {x} {b} {y}");
        }
    }

    const PAWN_END: &str = "4k3/pp3ppp/2n5/8/8/2N5/PP3PPP/4K3 w - - 0 1";

    #[test]
    fn memory_table_equals_sum_of_nodes_and_survives_moves() {
        let prm = params(0.4);
        let mut t = Tree::new(PAWN_END, &[], Some(1500)).unwrap();
        run_fake(&mut t, &prm, 0.0);
        check_table(&t);
        assert!(t.stats.mem_hits > 100);
        // số lá thô ở gốc = số lượt thăm ở gốc, không còn virtual loss
        assert_eq!(t.nodes[0].mem.n, t.e_n[..t.nodes[0].n_moves as usize].iter().sum::<f64>());
        let b = t.most_visited();
        let mv = move_uci(&t.e_move[b]);
        let mut n = Tree::new(PAWN_END, &[mv.clone()], Some(500)).unwrap();
        assert!(n.graft_from(&t, &[mv.clone()], 1.0) > 0);
        let mut h = Tree::new(PAWN_END, &[mv.clone()], Some(500)).unwrap();
        assert_eq!(h.graft_from(&t, &[mv], 0.25), n.reused); // keep chỉ đổi trọng lượng, không đổi Q
        for e in 0..n.e_n.len() {
            assert!((h.e_n[e] - 0.25 * n.e_n[e]).abs() < 1e-9 && (h.e_w[e] - 0.25 * n.e_w[e]).abs() < 1e-9);
        }
        n.inherit_memory(&t, &prm.memory);
        for (k, &(_, den)) in &n.memory {
            assert!(den <= t.memory[k].1 + 1e-6);
        }
        run_fake(&mut n, &prm, 0.0);
        assert!(n.memory.values().all(|x| x.0.is_finite() && x.1 > 0.0));
    }

    #[test]
    fn memory_off_leaves_no_trace() {
        let mut t = Tree::new(PAWN_END, &[], Some(800)).unwrap();
        run_fake(&mut t, &params(0.0), 0.2);
        assert!(t.memory.is_empty() && t.stats.mem_hits == 0);
        assert!(t.nodes.iter().all(|n| n.mem.n == 0.0));
    }

    #[test]
    fn memory_pulls_a_wrong_value_towards_what_search_found() {
        // nút chấm 0.65 nhưng 400 lá bên dưới chỉ ra 0.50 => lá mới cùng khóa phải bị kéo xuống, đúng công thức
        let prm = params(0.4);
        let mem = &prm.memory;
        let mut t = Tree::new(PAWN_END, &[], None).unwrap();
        let pos = t.root_pos.clone();
        assert_eq!(t.corrected(0, &pos, 0.65, mem), 0.65);
        for _ in 0..400 {
            t.remember(&[(0, 0)], 0.5, &prm);
        }
        let v = t.corrected(0, &pos, 0.65, mem);
        assert!((v - (0.65 - 0.4 * 0.15 * 20.0 / 50.0)).abs() < 1e-9, "{v}");
    }

    #[test]
    fn reflex_table_equals_sum_of_edges_and_survives_moves() {
        let mut prm = params(0.0);
        prm.reflex.beta = 10.0;
        let check = |t: &Tree| {
            let mut sum: HashMap<u32, (f64, f64)> = HashMap::new();
            for (&k2, c) in t.e_key.iter().zip(&t.e_c).filter(|(_, c)| c.1 > 0.0) {
                for k in [k2, k2 & 0x3FF] {
                    let e = sum.entry(k).or_insert((0.0, 0.0));
                    e.0 += c.0;
                    e.1 += c.1;
                }
            }
            assert_eq!(sum.len(), t.reflex.len());
            for (k, (a, b)) in sum {
                let (x, y) = t.reflex[&k];
                assert!((a - x).abs() < 1e-6 && (b - y).abs() < 1e-6);
            }
            for n in t.nodes.iter().filter(|n| n.expanded) {
                let r = n.first as usize..n.first as usize + n.n_moves as usize;
                assert!((t.e_p[r].iter().sum::<f64>() - 1.0).abs() < 1e-4); // vẫn là phân phối
            }
        };
        let mut t = Tree::new(PAWN_END, &[], Some(1500)).unwrap();
        run_fake(&mut t, &prm, 0.0);
        check(&t);
        assert!(t.e_p.iter().zip(&t.e_raw).any(|(a, b)| (a / b - 1.0).abs() > 0.05));
        let mv = move_uci(&t.e_move[t.most_visited()]);
        let mut n = Tree::new(PAWN_END, &[mv.clone()], Some(500)).unwrap();
        assert!(n.graft_from(&t, &[mv], 1.0) > 0);
        n.inherit_reflex(&t, &prm.reflex);
        assert!(!n.reflex.is_empty());
        run_fake(&mut n, &prm, 0.0);
        assert!(n.reflex.values().all(|x| x.0.is_finite() && x.1 > -1e-6));
    }

    #[test]
    fn forget_limits() {
        // gamma ~ 0 phải ra đúng trung bình thường; gamma lớn thì nút gần với nước tốt nhất hơn
        let run = |g: f64| {
            let mut prm = params(0.0);
            prm.forget = g;
            let mut t = Tree::new(PAWN_END, &[], Some(1500)).unwrap();
            run_fake(&mut t, &prm, 0.0);
            assert!(t.e_n.iter().zip(&t.e_m).all(|(a, b)| a == b)); // xong thì không còn virtual loss
            t
        };
        let (a, b, c) = (run(0.0), run(1e-300), run(5.0));
        assert_eq!(a.e_n, b.e_n);
        assert!(a.e_w.iter().zip(&b.e_w).all(|(x, y)| (x - y).abs() < 1e-6));
        // 100 lá ở q = 0.6 và 100 lá ở q = 0.4: trung bình 0.5, quên thì theo đúng công thức
        let mut t = run(0.0);
        t.e_m.iter_mut().for_each(|m| *m = 0.0);
        (t.e_k[0], t.e_k[1]) = (100.0, 100.0);
        (t.e_m[0], t.e_w[0], t.e_m[1], t.e_w[1], t.nodes[0].v0) = (100.0, 60.0, 100.0, 40.0, 0.5);
        assert!((t.pooled(0, 0.0, 200.0) - 0.5).abs() < 1e-12);
        t.nodes[0].v0 = 0.8;
        assert!((t.pooled(0, 0.0, 200.0) - 0.65).abs() < 1e-12); // neo nặng bằng 200 lá => chính giữa
        t.nodes[0].v0 = 0.5;
        assert!((t.pooled(0, 0.0, 1.0) - 0.5).abs() < 1e-12);
        let w = 100.0 * (-10.0f64 * (0.6 - 0.015 - 0.4)).exp();
        assert!((t.pooled(0, 1.0, 1.0) - (0.5 + 60.0 + 0.4 * w) / (101.0 + w)).abs() < 1e-12);
        assert!(c.e_w.iter().zip(&c.e_m).all(|(w, m)| *w >= -1e-9 - 0.2 * m && *w <= 1.2 * m + 1e-9));
    }

    #[test]
    fn fog_weighs_leaves() {
        assert_eq!(fog_weight(0.0, 0.2), 1.0);
        assert!((fog_weight(1.0, FOG_SD) - 1.0).abs() < 1e-12);
        assert!((fog_weight(1.0, 2.0 * FOG_SD) - 0.5).abs() < 1e-12);
        assert_eq!((fog_weight(1.0, 0.0), fog_weight(1.0, 9.0)), (3.0, 1.0 / 3.0));
        // tắt: tổng trọng số đúng bằng số lá
        let mut prm = params(0.0);
        prm.forget = 8.0;
        let mut t = Tree::new(PAWN_END, &[], Some(800)).unwrap();
        run_fake(&mut t, &prm, 0.0);
        assert!(t.e_k == t.e_m);
    }

    #[test]
    fn duel_balances_close_moves_and_picks_by_q() {
        let mut t = Tree::new(PAWN_END, &[], Some(400)).unwrap();
        run_fake(&mut t, &params(0.0), 0.0);
        let n = t.nodes[0].n_moves as usize;
        (0..n).for_each(|i| (t.e_n[i], t.e_m[i], t.e_w[i]) = (0.0, 0.0, 0.0));
        (t.e_n[0], t.e_m[0], t.e_w[0]) = (100.0, 100.0, 50.0);
        (t.e_n[1], t.e_m[1], t.e_w[1]) = (60.0, 60.0, 30.6); // Q 0.51 > 0.50
        assert_eq!((t.chosen(0.0), t.chosen(0.03)), (0, 1));
        assert_eq!(t.rivals(0.03), Some((0, 1)));
        t.e_w[1] = 24.0; // Q 0.40: không còn sát
        assert_eq!((t.rivals(0.03), t.chosen(0.03)), (None, 0));
        (t.e_n[1], t.e_m[1], t.e_w[1]) = (30.0, 30.0, 18.0); // ít hơn 50% lượt: chưa được đi, nhưng được đọc thêm
        assert_eq!((t.rivals(0.03), t.chosen(0.03)), (Some((0, 1)), 0));
    }

    #[test]
    fn crowd_dislikes_trades_only_when_drawish() {
        let mut prm = params(0.0);
        assert_eq!(attitude(0.5, 0.8, 5.0, true, &prm), attitude(0.5, 0.8, 0.0, true, &prm)); // tắt: không đổi gì
        prm.crowd = 0.02;
        let cost = |d: f64, prm: &Params| attitude(0.5, d, 2.0, true, prm) - attitude(0.5, d, 3.0, true, prm);
        assert!((cost(0.8, &prm) - 0.016).abs() < 1e-12); // đổi một cặp ở thế dễ hòa
        assert!(cost(0.05, &prm) < 0.0011); // gần ngã ngũ: gần như không phạt
        assert!((attitude(0.6, 0.4, 3.0, true, &prm) + attitude(0.4, 0.4, 3.0, false, &prm) - 1.0).abs() < 1e-9);
        prm.contempt = -0.1; // ponder: gốc là đối thủ, đổi quân lại có lợi cho gốc
        assert!(cost(0.8, &prm) < 0.0);
        let pos = |f: &str| f.parse::<Fen>().unwrap().into_position::<Chess>(CastlingMode::Standard).unwrap();
        assert_eq!(pairs_gone(&Chess::default()), 0.0);
        assert_eq!(pairs_gone(&pos("4k3/pppp4/8/8/8/8/PPPP4/R3K3 w - - 0 1")), 6.5);
    }

    #[test]
    fn sharp_likes_messy_positions() {
        let mut prm = params(0.0);
        assert!((attitude(0.5, 0.8, 0.0, true, &prm) - 0.42).abs() < 1e-12); // tắt: đúng contempt * D như cũ
        prm.sharp = 0.1;
        let up = |v: f64, d: f64| attitude(v, d, 0.0, true, &prm) - v;
        assert!(up(0.5, 0.94) >= 0.0 && up(0.5, 0.94) < 0.005); // thế chết
        assert!(up(0.5, 0.5) > 3.0 * up(0.5, 0.8)); // thế rối được cộng nhiều hơn
        // đối xứng: đổi góc nhìn thì phần cộng đổi dấu
        assert!((attitude(0.6, 0.4, 0.0, true, &prm) + attitude(0.4, 0.4, 0.0, false, &prm) - 1.0).abs() < 1e-9);
        assert!((attitude(0.5, 1.0, 0.0, true, &prm) - 0.4).abs() < 1e-12); // hòa chắc chắn: vẫn contempt
        prm.contempt = -0.1; // ponder: gốc là đối thủ
        assert!(attitude(0.5, 0.5, 0.0, true, &prm) < 0.5);
    }

    /// Đóng băng địch: chỉ nút của đối thủ bị đóng băng, và lượt thăm sau đó bám đúng tỉ lệ đã đóng băng.
    #[test]
    fn scl_freezes_only_the_opponent() {
        let mut prm = params(0.0);
        (prm.scl, prm.forget) = (20.0, 8.0);
        let mut t = Tree::new("r1bqkbnr/pppp1ppp/2n5/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R w KQkq - 2 3", &[], Some(3000)).unwrap();
        run_fake(&mut t, &prm, 0.0);
        let mut frozen = 0;
        let mut stack = vec![(0usize, 0usize)];
        while let Some((id, depth)) = stack.pop() {
            let nd = &t.nodes[id];
            let r = nd.first as usize..nd.first as usize + nd.n_moves as usize;
            let n: f64 = t.e_n[r.clone()].iter().sum();
            assert!(!nd.frozen || depth % 2 == 1);
            if nd.frozen {
                frozen += 1;
                assert!((t.e_f[r.clone()].iter().sum::<f64>() - 1.0).abs() < 1e-9);
                for i in r.clone() {
                    assert!((t.e_n[i] - t.e_f[i] * n).abs() <= 2.0, "{} {}", t.e_n[i], t.e_f[i] * n);
                }
            } else {
                assert!(depth % 2 == 0 || n <= 20.0);
            }
            stack.extend(r.filter(|&i| t.e_child[i] != 0).map(|i| (t.e_child[i] as usize, depth + 1)));
        }
        assert!(frozen > 0);
    }

    /// Gài bẫy: nước khiến đối thủ dễ sai được chấm cao hơn; tắt thì điểm không đổi; nút của bên mình không đổi.
    #[test]
    fn trap_likes_positions_where_natural_replies_lose() {
        let run = |trap: f64| {
            let mut prm = params(0.0);
            (prm.trap, prm.forget) = (trap, 8.0);
            let mut t = Tree::new("r1bqkbnr/pppp1ppp/2n5/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R w KQkq - 2 3", &[], Some(800)).unwrap();
            run_fake(&mut t, &prm, 0.0);
            t
        };
        let (a, b) = (run(0.0), run(0.5));
        // dựng tay một nút của đối thủ có 2 cách đáp: 0.5 và 0.1. Đáp án dở càng "tự nhiên" (prior cao) thì điểm theo bản năng càng thấp
        let mut t = run(0.0);
        let c = t.e_child[t.most_visited()];
        let f = t.nodes[c as usize].first as usize;
        for i in f..f + t.nodes[c as usize].n_moves as usize {
            (t.e_raw[i], t.e_m[i], t.e_w[i]) = (0.0, 0.0, 0.0);
        }
        for (p_bad, want) in [(0.1, 0.46), (0.8, 0.18)] {
            (t.e_raw[f], t.e_m[f], t.e_w[f]) = (1.0 - p_bad, 10.0, 5.0);
            (t.e_raw[f + 1], t.e_m[f + 1], t.e_w[f + 1]) = (p_bad, 10.0, 1.0);
            assert!((t.natural(c) - want).abs() < 1e-9);
        }
        let prm = params(0.0);
        for (t, trap) in [(&a, 0.0), (&b, 0.5)] {
            for i in (0..t.nodes[0].n_moves as usize).filter(|&i| t.e_m[i] > 1.0) {
                let c = t.e_child[i];
                let v = t.pooled(c, 8.0, prm.anchor);
                let want = v - trap * (v - t.natural(c)).max(0.0);
                assert!((1.0 - t.e_w[i] / t.e_m[i] - want).abs() < 1e-9);
            }
        }
    }

    #[test]
    fn haste_prefers_short_wins_and_long_losses() {
        let mut prm = params(0.0);
        (prm.haste, prm.haste_q) = (1.0, 0.5);
        assert!(haste_bonus(0.95, -10.0, &prm) > 0.0 && haste_bonus(0.95, 10.0, &prm) < 0.0);
        assert!(haste_bonus(0.05, -10.0, &prm) < 0.0 && haste_bonus(0.05, 10.0, &prm) > 0.0);
        assert_eq!(haste_bonus(0.6, -10.0, &prm), 0.0); // chưa qua ngưỡng
        assert!((haste_bonus(1.0, -1000.0, &prm) - 0.5 * 0.0345).abs() < 1e-12); // chặn trên
    }

    /// Tổng M ở mỗi cạnh đúng bằng tính lại từ các lá bên dưới, kể cả sau khi giữ cây sang nước sau; haste tắt thì search không đổi.
    #[test]
    fn haste_plies_add_up() {
        let run = |haste: f64| {
            let mut prm = params(0.0);
            (prm.haste, prm.haste_q, prm.forget) = (haste, 0.0, 8.0);
            let mut t = Tree::new("r1bqkbnr/pppp1ppp/2n5/4p3/2B1P3/5Q2/PPPP1PPP/RNB1K1NR w KQkq - 0 1", &[], Some(600)).unwrap();
            while !t.done {
                t.collect(&prm);
                let jobs = t.batches.back().unwrap();
                let l = jobs.iter().map(|j| j.aids.len()).max().unwrap_or(1);
                let (mut v, mut m, mut p) = (vec![], vec![], vec![0f32; jobs.len() * l]);
                for (k, j) in jobs.iter().enumerate() {
                    let h = zhash(&j.pos);
                    v.push(0.3 + (h % 400) as f32 / 1000.0);
                    m.push((h % 97) as f32);
                    p[k * l..k * l + j.aids.len()].fill(1.0 / j.aids.len() as f32);
                }
                let q = vec![f32::NAN; p.len()];
                t.apply(&v, &vec![0.0; v.len()], &[], &m, &p, &q, l, &prm);
            }
            t
        };
        let check = |t: &Tree| {
            for i in (0..t.e_m.len()).filter(|&i| t.e_m[i] > 0.0) {
                let c = &t.nodes[t.e_child[i] as usize];
                let want = if c.terminal { t.e_m[i] * c.m0 } else {
                    c.m0 + (c.first as usize..c.first as usize + c.n_moves as usize).map(|k| t.e_l[k] + t.e_m[k]).sum::<f64>()
                };
                assert!((t.e_l[i] - want).abs() < 1e-6 * want.max(1.0), "{} {}", t.e_l[i], want);
            }
        };
        let (a, b) = (run(0.0), run(20.0));
        check(&a);
        check(&b);
        assert_ne!(a.e_n, b.e_n);
        // nước nhiều lượt nhất có thể là chiếu hết (Qxf7#): giữ cây theo nước nhiều lượt nhất mà ván còn tiếp
        let e = (0..b.nodes[0].n_moves as usize).filter(|&i| b.nodes[b.e_child[i] as usize].expanded && b.e_child[i] != 0)
            .max_by(|&x, &y| b.e_m[x].total_cmp(&b.e_m[y])).unwrap();
        let u = move_uci(&b.e_move[e]);
        let mut n = Tree::new(&b.fen, &[u.clone()], Some(10)).unwrap();
        assert!(n.graft_from(&b, &[u], 1.0) > 0);
        check(&n);
    }

    /// Chấm từng lá thì vloss không đổi gì. Có lượt đang chờ: vloss = 0 giữ nguyên điểm của nước, vloss = 1 dìm nó xuống.
    #[test]
    fn vloss_only_matters_in_batches() {
        let run = |vloss: f64, vl: u64| {
            let mut prm = params(0.0);
            (prm.vloss, prm.vl_batch, prm.c_puct) = (vloss, vl, 0.5);
            let mut t = Tree::new("r1bqkbnr/pppp1ppp/2n5/4p3/2B1P3/5N2/PPPP1PPP/RNBQK2R b KQkq - 3 3", &[], Some(1500)).unwrap();
            while !t.done {
                t.collect(&prm);
                let jobs = t.batches.back().unwrap();
                let l = jobs.iter().map(|j| j.aids.len()).max().unwrap_or(1);
                let (mut v, mut p) = (vec![], vec![0f32; jobs.len() * l]);
                for (k, j) in jobs.iter().enumerate() {
                    v.push(0.3 + (zhash(&j.pos) % 400) as f32 / 1000.0);
                    p[k * l..k * l + j.aids.len()].fill(1.0 / j.aids.len() as f32);
                }
                let q = vec![f32::NAN; p.len()];
                t.apply(&v, &vec![0.0; v.len()], &[], &[], &p, &q, l, &prm);
            }
            assert!(t.e_n.iter().zip(&t.e_m).all(|(a, b)| a == b)); // xong thì không còn lượt chờ
            t
        };
        let one = run(1.0, 1);
        assert_eq!(one.e_n, run(0.0, 1).e_n);
        assert_ne!(run(0.0, 16).e_n, run(1.0, 16).e_n);
        let mut t = one;
        let mut prm = params(0.0);
        (prm.c_puct, prm.fpu) = (0.0, 1.0); // không còn phần tò mò: chỉ chọn theo điểm
        let best = t.select(0, &prm);
        t.e_n[best as usize] += 1000.0;
        prm.vloss = 0.0;
        assert_eq!(t.select(0, &prm), best);
        prm.vloss = 1.0;
        assert_ne!(t.select(0, &prm), best);
    }

    #[test]
    fn sweep_visits_every_root_move() {
        let run = |sweep: f64| {
            let mut prm = params(0.0);
            prm.sweep = sweep;
            prm.c_puct = 0.05;
            let mut t = Tree::new("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1", &[], Some(400)).unwrap();
            run_fake(&mut t, &prm, 0.0);
            (0..t.nodes[0].n_moves as usize).filter(|&i| t.e_n[i] == 0.0).count()
        };
        assert!(run(0.0) > 0);
        assert_eq!(run(8.0), 0);
    }

    #[test]
    fn reflex_off_keeps_the_model_prior() {
        let mut t = Tree::new(PAWN_END, &[], Some(800)).unwrap();
        run_fake(&mut t, &params(0.0), 0.2);
        assert!(t.reflex.is_empty() && t.e_p == t.e_raw);
    }

    #[test]
    fn memory_key_is_pawns_material_side() {
        let k = |f: &str| mem_key(&f.parse::<Fen>().unwrap().into_position::<Chess>(CastlingMode::Standard).unwrap());
        let a = k(PAWN_END);
        assert_eq!(a, k("3k4/pp3ppp/8/4n3/8/8/PP2NPPP/5K2 w - - 5 9")); // chỉ quân/vua đổi chỗ
        assert_ne!(a, k("4k3/pp3ppp/2n5/8/8/2N5/PP3PPP/4K3 b - - 0 1")); // bên đi
        assert_ne!(a, k("4k3/pp3ppp/2n5/8/P7/2N5/1P3PPP/4K3 w - - 0 1")); // tốt
        assert_ne!(a, k("4k3/pp3ppp/2b5/8/8/2N5/PP3PPP/4K3 w - - 0 1")); // chất quân
    }

    fn pos(f: &str) -> Chess {
        f.parse::<Fen>().unwrap().into_position::<Chess>(CastlingMode::Standard).unwrap()
    }

    #[test]
    fn forcing_moves() {
        let f = |fen: &str, u: &str| {
            let p = pos(fen);
            let m = u.parse::<UciMove>().unwrap().to_move(&p).unwrap();
            is_forcing(&p, &m)
        };
        let q = "3qk3/8/8/8/8/2N5/8/R3K2R w KQ - 0 1";
        assert!(f(q, "a1a8")); // ghim/dọa hậu
        assert!(f(q, "h1h8")); // chiếu
        assert!(!f(q, "a1a2"));
        assert!(f("3qk3/8/8/8/4N3/8/8/4K3 w - - 0 1", "e4f6")); // mã chiếu
        assert!(!f("4k3/8/3r4/8/8/8/2P5/4K3 w - - 0 1", "c2c4"));
        assert!(f("4k3/8/3r4/8/2P5/8/8/4K3 w - - 0 1", "c4c5")); // tốt dọa xe
    }

    /// Đòn bị policy gán ~0. Đèn tắt: không bao giờ được thử; đèn bật: được thử và được chọn.
    #[test]
    fn light_finds_moves_the_policy_ignores() {
        let fen = "6k1/5ppp/8/8/8/8/5PPP/3QR1K1 w - - 0 1"; // 1.Qd8# / 1.Re8#: policy giả gán ~0 cho nước chiếu
        let run = |light: bool| -> (f64, bool) {
            let mut prm = params(0.0);
            if light {
                prm.light.eps0 = 0.03;
                prm.light.eps1 = 0.12;
            }
            let mut t = Tree::new(fen, &[], Some(200)).unwrap();
            while !t.done {
                t.collect(&prm);
                let jobs = t.batches.back().unwrap();
                let l = jobs.iter().map(|j| j.aids.len()).max().unwrap_or(1);
                let mut p = vec![0f32; jobs.len() * l];
                for (k, j) in jobs.iter().enumerate() {
                    for (i, m) in j.moves.iter().enumerate() {
                        p[k * l + i] = if is_forcing(&j.pos, m) { 1e-5 } else { 1.0 / j.moves.len() as f32 };
                    }
                }
                let (v, q) = (vec![0.5f32; jobs.len()], vec![0.4f32; p.len()]);
                t.apply(&v, &vec![0.0; v.len()], &[], &[], &p, &q, l, &prm);
            }
            let n = (0..t.nodes[0].n_moves as usize).filter(|&i| is_forcing(&t.root_pos, &t.e_move[i])).map(|i| t.e_n[i]).sum();
            let mut c = t.root_pos.clone();
            c.play_unchecked(&t.e_move[t.most_visited()]);
            (n, c.is_checkmate())
        };
        assert_eq!(run(false), (0.0, false));
        assert!(run(true).1, "{:?}", run(true)); // nước được chọn là chiếu hết
    }

    #[test]
    fn epsilon_grows_with_surprise() {
        let t = Tree::new(PAWN_END, &[], None).unwrap();
        let l = Light { eps0: 0.03, eps1: 0.12, sigma: 0.1, tau: 3.0, beta: 1.0 };
        let e = |q: f64, n: f64| t.epsilon(&NodeMem { v_raw: 0.5, w: q * n, n, ..NodeMem::default() }, &l);
        assert!((e(0.5, 0.0) - 0.03).abs() < 1e-12);
        assert!((e(0.5, 100.0) - 0.03).abs() < 1e-12);
        assert!((e(0.2, 4.0) - 0.09).abs() < 1e-9); // hết cỡ nhưng mới 4 lá => một nửa
        assert!(e(0.2, 1e6) > 0.1499 && e(0.2, 1e6) <= 0.15);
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
