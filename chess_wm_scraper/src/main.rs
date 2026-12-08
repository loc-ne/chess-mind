use std::env;
use std::fs::File;
use std::io::{self, BufReader, Read};
use std::sync::Arc;
use std::time::Instant;

use arrow::array::{Int16Array, StringArray};
use arrow::datatypes::{DataType, Field, Schema};
use arrow::record_batch::RecordBatch;
use parquet::arrow::ArrowWriter;
use parquet::basic::{Compression, ZstdLevel};
use parquet::file::properties::WriterProperties;
use pgn_reader::{BufferedReader, RawComment, RawHeader, SanPlus, Skip, Visitor};
use shakmaty::fen::Fen;
use shakmaty::{Chess, Color, EnPassantMode, Move, Position};

// === CẤU HÌNH DATASET ===
const K_STEPS: usize = 6;              // 6 nửa nước (3 nước trọn vẹn)
const MIN_ELO: i32 = 2200;             // Lọc kỳ thủ Elo >= 2200
const MIN_PLY: usize = 12;             // Bỏ 6 nước khai cuộc đầu tiên
const MAX_EVAL_DROP: i16 = 50;         // Chỉ giữ nước không sai lầm (<= 50 cp)
const MAX_ABS_EVAL: i16 = 1000;        // Bỏ thế cờ đã thắng áp đảo > 10.0 điểm (trừ chiếu hết)
const MATE_CP: i16 = 10000;            // Quy ước điểm chiếu hết
const BATCH_SIZE: usize = 250_000;     // Ghi mỗi 250k mẫu để tiết kiệm RAM
const TARGET_SAMPLES: usize = 10_000_000; // Mục tiêu 10 triệu trajectories

struct TrajectoryBuffer {
    game_ids: Vec<String>,
    fens: Vec<String>,
    moves: Vec<String>,
    evals: [Vec<i16>; K_STEPS + 1],
}

impl TrajectoryBuffer {
    fn new(cap: usize) -> Self {
        Self {
            game_ids: Vec::with_capacity(cap),
            fens: Vec::with_capacity(cap),
            moves: Vec::with_capacity(cap),
            evals: std::array::from_fn(|_| Vec::with_capacity(cap)),
        }
    }

    fn len(&self) -> usize {
        self.fens.len()
    }

    fn clear(&mut self) {
        self.game_ids.clear();
        self.fens.clear();
        self.moves.clear();
        for v in &mut self.evals {
            v.clear();
        }
    }

    fn push(&mut self, game_id: String, fen: String, moves_str: String, ev: &[i16]) {
        self.game_ids.push(game_id);
        self.fens.push(fen);
        self.moves.push(moves_str);
        for (i, &val) in ev.iter().enumerate() {
            self.evals[i].push(val);
        }
    }

    fn to_record_batch(&self, schema: &Arc<Schema>) -> RecordBatch {
        let mut cols: Vec<Arc<dyn arrow::array::Array>> = Vec::with_capacity(3 + K_STEPS + 1);
        cols.push(Arc::new(StringArray::from(self.game_ids.clone())));
        cols.push(Arc::new(StringArray::from(self.fens.clone())));
        cols.push(Arc::new(StringArray::from(self.moves.clone())));
        for i in 0..=K_STEPS {
            cols.push(Arc::new(Int16Array::from(self.evals[i].clone())));
        }
        RecordBatch::try_new(schema.clone(), cols).expect("Tạo RecordBatch thất bại")
    }
}

/// Chuyển Move sang chuỗi UCI chuẩn (xử lý đúng cả nhập thành chuẩn)
fn move_to_uci(m: &Move) -> String {
    match *m {
        Move::Normal {
            from,
            to,
            promotion,
            ..
        } => {
            let mut s = format!("{}{}", from, to);
            if let Some(role) = promotion {
                s.push(role.char());
            }
            s
        }
        Move::EnPassant { from, to } => format!("{}{}", from, to),
        Move::Castle { king, rook } => {
            let to_file = if rook.file() > king.file() { 'g' } else { 'c' };
            format!("{}{}{}", king, to_file, king.rank())
        }
        Move::Put { .. } => String::new(),
    }
}

/// Parse tag [%eval +0.35] hoặc [%eval #-3] từ comment Lichess (góc nhìn Trắng, đơn vị centipawn)
fn parse_lichess_eval(comment: &str) -> Option<i16> {
    let idx = comment.find("[%eval ")?;
    let rest = &comment[idx + 7..];
    let end = rest.find(']')?;
    let val_str = rest[..end].trim();

    if let Some(mate_str) = val_str.strip_prefix('#') {
        let mate_in: i32 = mate_str.parse().ok()?;
        Some(if mate_in > 0 { MATE_CP } else { -MATE_CP })
    } else {
        let pawns: f32 = val_str.parse().ok()?;
        let cp = (pawns * 100.0).round().clamp(-9999.0, 9999.0) as i16;
        Some(cp)
    }
}

struct GameExtractor {
    white_elo: i32,
    black_elo: i32,
    game_id: String,
    pos: Chess,
    invalid_game: bool,

    // Lưu lịch sử từng nửa nước của 1 ván
    fens: Vec<String>,
    turns: Vec<Color>,
    moves_uci: Vec<String>,
    evals: Vec<Option<i16>>,

    // Bộ đệm gom mẫu ra Parquet
    buffer: TrajectoryBuffer,
    total_extracted: usize,
    games_processed: usize,
}

impl GameExtractor {
    fn new() -> Self {
        Self {
            white_elo: 0,
            black_elo: 0,
            game_id: String::new(),
            pos: Chess::default(),
            invalid_game: false,
            fens: Vec::with_capacity(128),
            turns: Vec::with_capacity(128),
            moves_uci: Vec::with_capacity(128),
            evals: Vec::with_capacity(128),
            buffer: TrajectoryBuffer::new(BATCH_SIZE),
            total_extracted: 0,
            games_processed: 0,
        }
    }

    fn flush_game_trajectories(&mut self) {
        if self.invalid_game || self.moves_uci.len() <= MIN_PLY + K_STEPS {
            return;
        }
        let max_start = self.moves_uci.len().saturating_sub(K_STEPS);

        let mut i = MIN_PLY;
        while i < max_start {
            if self.total_extracted >= TARGET_SAMPLES {
                break;
            }

            let mut window_evals = [0i16; K_STEPS + 1];
            let mut valid = true;

            for step in 0..=K_STEPS {
                match self.evals.get(i - 1 + step).copied().flatten() {
                    Some(cp) => {
                        if cp.abs() > MAX_ABS_EVAL && cp.abs() < MATE_CP {
                            valid = false;
                            break;
                        }
                        window_evals[step] = cp;
                    }
                    None => {
                        valid = false;
                        break;
                    }
                }
            }

            if !valid {
                i += 1;
                continue;
            }

            for step in 0..K_STEPS {
                let e_before = window_evals[step];
                let e_after = window_evals[step + 1];
                let turn = self.turns[i + step];
                let drop = match turn {
                    Color::White => e_before.saturating_sub(e_after),
                    Color::Black => e_after.saturating_sub(e_before),
                };
                if drop > MAX_EVAL_DROP {
                    valid = false;
                    break;
                }
            }

            if valid {
                let moves_str = self.moves_uci[i..i + K_STEPS].join(" ");
                self.buffer.push(
                    self.game_id.clone(),
                    self.fens[i].clone(),
                    moves_str,
                    &window_evals,
                );
                self.total_extracted += 1;
                i += 2;
            } else {
                i += 1;
            }
        }
    }
}

impl Visitor for GameExtractor {
    type Result = ();

    fn begin_game(&mut self) {
        self.white_elo = 0;
        self.black_elo = 0;
        self.game_id.clear();
        self.pos = Chess::default();
        self.invalid_game = false;
        self.fens.clear();
        self.turns.clear();
        self.moves_uci.clear();
        self.evals.clear();
    }

    fn header(&mut self, key: &[u8], value: RawHeader<'_>) {
        if let Ok(val_str) = std::str::from_utf8(value.as_bytes()) {
            match key {
                b"WhiteElo" => self.white_elo = val_str.parse().unwrap_or(0),
                b"BlackElo" => self.black_elo = val_str.parse().unwrap_or(0),
                b"Site" => {
                    self.game_id = val_str.rsplit('/').next().unwrap_or("").to_string();
                }
                _ => {}
            }
        }
    }

    fn end_headers(&mut self) -> Skip {
        if self.white_elo < MIN_ELO || self.black_elo < MIN_ELO {
            return Skip(true);
        }
        Skip(false)
    }

    fn begin_variation(&mut self) -> Skip {
        Skip(true)
    }

    fn san(&mut self, san_plus: SanPlus) {
        if self.invalid_game {
            return;
        }
        match san_plus.san.to_move(&self.pos) {
            Ok(m) => {
                let fen = Fen::from_position(self.pos.clone(), EnPassantMode::Legal).to_string();
                self.fens.push(fen);
                self.turns.push(self.pos.turn());
                self.moves_uci.push(move_to_uci(&m));
                self.evals.push(None);
                self.pos.play_unchecked(&m);
            }
            Err(_) => {
                self.invalid_game = true;
            }
        }
    }

    fn comment(&mut self, comment: RawComment<'_>) {
        if self.invalid_game || self.evals.is_empty() {
            return;
        }
        if let Ok(text) = std::str::from_utf8(comment.as_bytes()) {
            if let Some(cp) = parse_lichess_eval(text) {
                if let Some(last) = self.evals.last_mut() {
                    *last = Some(cp);
                }
            }
        }
    }

    fn end_game(&mut self) -> Self::Result {
        self.games_processed += 1;
        self.flush_game_trajectories();
    }
}

fn build_schema() -> Arc<Schema> {
    let mut fields = vec![
        Field::new("game_id", DataType::Utf8, false),
        Field::new("fen_0", DataType::Utf8, false),
        Field::new("moves_uci", DataType::Utf8, false),
    ];
    for i in 0..=K_STEPS {
        fields.push(Field::new(format!("e{}", i), DataType::Int16, false));
    }
    Arc::new(Schema::new(fields))
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = env::args().collect();
    if args.len() < 3 {
        eprintln!("Cách dùng: {} <output.parquet> <input1.pgn.zst> [input2.pgn.zst ...]", args[0]);
        std::process::exit(1);
    }

    let output_path = &args[1];
    let input_files = &args[2..];

    let schema = build_schema();
    let out_file = File::create(output_path)?;
    let props = WriterProperties::builder()
        .set_compression(Compression::ZSTD(ZstdLevel::try_new(3)?))
        .build();
    let mut writer = ArrowWriter::try_new(out_file, schema.clone(), Some(props))?;

    let mut extractor = GameExtractor::new();
    let start_time = Instant::now();

    for path in input_files {
        if extractor.total_extracted >= TARGET_SAMPLES {
            break;
        }
        println!(">> Đang đọc luồng: {}", path);
        let raw_reader: Box<dyn Read> = if path == "-" {
            Box::new(io::stdin().lock())
        } else {
            Box::new(File::open(path)?)
        };
        let decoder = zstd::stream::read::Decoder::new(BufReader::new(raw_reader))?;
        let mut reader = BufferedReader::new(decoder);

        while reader.read_game(&mut extractor)?.is_some() {
            if extractor.buffer.len() >= BATCH_SIZE {
                let batch = extractor.buffer.to_record_batch(&schema);
                writer.write(&batch)?;
                extractor.buffer.clear();

                let elapsed = start_time.elapsed().as_secs_f64();
                let rate = extractor.total_extracted as f64 / elapsed.max(0.1);
                println!(
                    "   Đã thu: {:>10} / {} mẫu | {} ván | {:.0} mẫu/giây",
                    extractor.total_extracted, TARGET_SAMPLES, extractor.games_processed, rate
                );
            }

            if extractor.total_extracted >= TARGET_SAMPLES {
                break;
            }
        }
    }

    if extractor.buffer.len() > 0 {
        let batch = extractor.buffer.to_record_batch(&schema);
        writer.write(&batch)?;
        extractor.buffer.clear();
    }

    writer.close()?;
    println!(
        "Hoàn tất! Đã xuất {} trajectories vào {} trong {:.1} giây.",
        extractor.total_extracted,
        output_path,
        start_time.elapsed().as_secs_f64()
    );
    Ok(())
}
