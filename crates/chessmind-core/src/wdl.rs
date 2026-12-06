/// Locked 1D logistic WDL calibration from Stockfish 19 (M0):
/// W = sigmoid(0.069641 * cp - 6.908846)
/// L = sigmoid(-0.069641 * cp - 6.908846)
/// D = max(0, 1 - W - L)
pub const WDL_A0: f64 = 0.069641;
pub const WDL_B0: f64 = 6.908846;
pub const MATE_SMOOTHING: f32 = 0.005;

#[inline]
fn sigmoid(x: f64) -> f64 {
    1.0 / (1.0 + (-x).exp())
}

pub fn cp_to_wdl(cp: i32) -> [f32; 3] {
    let c = cp as f64;
    let mut w = sigmoid(WDL_A0 * c - WDL_B0);
    let mut l = sigmoid(-WDL_A0 * c - WDL_B0);
    let sum = w + l;
    if sum > 1.0 {
        w /= sum;
        l /= sum;
    }
    let d = (1.0 - w - l).max(0.0);
    [w as f32, d as f32, l as f32]
}

/// mate > 0 means side to move delivers mate; mate < 0 means side to move gets mated.
pub fn mate_to_wdl(mate: i32) -> [f32; 3] {
    if mate > 0 {
        [1.0 - 2.0 * MATE_SMOOTHING, MATE_SMOOTHING, MATE_SMOOTHING]
    } else {
        [MATE_SMOOTHING, MATE_SMOOTHING, 1.0 - 2.0 * MATE_SMOOTHING]
    }
}
