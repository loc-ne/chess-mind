use std::io::{BufRead, BufReader, BufWriter, Write};
use std::process::{Child, ChildStdin, ChildStdout, Command, Stdio};

pub const SF19_EXE: &str = "C:\\Users\\Admin\\Documents\\RubysAdventure_Scripts\\RubysAdventure_Scripts\\stockfish-windows-x86-64-universal\\stockfish\\stockfish-windows-x86-64-universal.exe";

pub struct SfWorker {
    child: Child,
    stdin: BufWriter<ChildStdin>,
    stdout: BufReader<ChildStdout>,
}

impl SfWorker {
    pub fn spawn(hash_mb: u32) -> Self {
        let mut child = Command::new(SF19_EXE)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .spawn()
            .expect("Failed to start Stockfish 19");
        let mut stdin = BufWriter::new(child.stdin.take().unwrap());
        let mut stdout = BufReader::new(child.stdout.take().unwrap());
        writeln!(stdin, "uci").unwrap();
        writeln!(stdin, "setoption name Threads value 1").unwrap();
        writeln!(stdin, "setoption name Hash value {}", hash_mb).unwrap();
        writeln!(stdin, "setoption name UCI_ShowWDL value true").unwrap();
        writeln!(stdin, "isready").unwrap();
        stdin.flush().unwrap();
        let mut buf = String::new();
        loop {
            buf.clear();
            if stdout.read_line(&mut buf).unwrap_or(0) == 0 {
                break;
            }
            if buf.trim() == "readyok" {
                break;
            }
        }
        Self { child, stdin, stdout }
    }

    pub fn eval_nodes_wdl(&mut self, fen: &str, nodes: u64) -> Option<(i32, [f32; 3], String)> {
        writeln!(self.stdin, "position fen {}", fen).ok()?;
        writeln!(self.stdin, "go nodes {}", nodes).ok()?;
        self.stdin.flush().ok()?;

        let mut buf = String::new();
        let mut last_cp: Option<i32> = None;
        let mut last_wdl: Option<[f32; 3]> = None;
        let mut best_move = String::new();

        loop {
            buf.clear();
            if self.stdout.read_line(&mut buf).unwrap_or(0) == 0 {
                return None;
            }
            if buf.starts_with("info ") && buf.contains(" score cp ") && buf.contains(" wdl ") {
                let tokens: Vec<&str> = buf.split_whitespace().collect();
                for i in 0..tokens.len() {
                    if tokens[i] == "cp" && i + 1 < tokens.len() {
                        if let Ok(v) = tokens[i + 1].parse::<i32>() {
                            last_cp = Some(v);
                        }
                    } else if tokens[i] == "wdl" && i + 3 < tokens.len() {
                        if let (Ok(w), Ok(d), Ok(l)) = (
                            tokens[i + 1].parse::<f32>(),
                            tokens[i + 2].parse::<f32>(),
                            tokens[i + 3].parse::<f32>(),
                        ) {
                            last_wdl = Some([w / 1000.0, d / 1000.0, l / 1000.0]);
                        }
                    }
                }
            } else if buf.starts_with("bestmove ") {
                best_move = buf.split_whitespace().nth(1).unwrap_or("").to_string();
                break;
            }
        }
        Some((last_cp?, last_wdl?, best_move))
    }

    pub fn eval_depth_multipv(
        &mut self,
        fen: &str,
        moves: &[&str],
        depth: u32,
        multipv: u32,
        searchmove: Option<&str>,
    ) -> Vec<(i32, Vec<String>)> {
        let _ = writeln!(self.stdin, "setoption name MultiPV value {}", multipv);
        if moves.is_empty() {
            let _ = writeln!(self.stdin, "position fen {}", fen);
        } else {
            let _ = writeln!(self.stdin, "position fen {} moves {}", fen, moves.join(" "));
        }
        if let Some(sm) = searchmove {
            let _ = writeln!(self.stdin, "go depth {} searchmoves {}", depth, sm);
        } else {
            let _ = writeln!(self.stdin, "go depth {}", depth);
        }
        let _ = self.stdin.flush();

        let mut out: Vec<(i32, Vec<String>)> = vec![(0, Vec::new()); multipv as usize];
        let mut buf = String::new();
        loop {
            buf.clear();
            if self.stdout.read_line(&mut buf).unwrap_or(0) == 0 {
                break;
            }
            if buf.starts_with("info ") && buf.contains(" pv ") {
                let tokens: Vec<&str> = buf.split_whitespace().collect();
                let mut mpv = 1usize;
                let mut cp = 0i32;
                let mut pv = Vec::new();
                let mut i = 0;
                while i < tokens.len() {
                    if tokens[i] == "multipv" && i + 1 < tokens.len() {
                        mpv = tokens[i + 1].parse().unwrap_or(1);
                        i += 2;
                    } else if tokens[i] == "cp" && i + 1 < tokens.len() {
                        cp = tokens[i + 1].parse().unwrap_or(0);
                        i += 2;
                    } else if tokens[i] == "mate" && i + 1 < tokens.len() {
                        let m: i32 = tokens[i + 1].parse().unwrap_or(1);
                        cp = if m > 0 { 10000 - m } else { -10000 - m };
                        i += 2;
                    } else if tokens[i] == "pv" {
                        pv = tokens[i + 1..].iter().map(|s| s.to_string()).collect();
                        break;
                    } else {
                        i += 1;
                    }
                }
                if mpv >= 1 && mpv <= out.len() {
                    out[mpv - 1] = (cp, pv);
                }
            } else if buf.starts_with("bestmove ") {
                break;
            }
        }
        let _ = writeln!(self.stdin, "setoption name MultiPV value 1");
        out
    }
}

impl Drop for SfWorker {
    fn drop(&mut self) {
        let _ = writeln!(self.stdin, "quit");
        let _ = self.stdin.flush();
        let _ = self.child.wait();
    }
}
