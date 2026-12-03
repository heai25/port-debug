//! ZBIC (Switch 2 NSO compression): Zstandard whose FSE normalized-count headers are coded with
//! binary interpolative coding (BIC) instead of zstd's variable-length bit fields.
//!
//! Header layout (independent implementation of the format):
//! - byte 0: bit 7 = "low probability count" mode, bits 0..7 = n, the number of payload bytes
//!   that follow. The header is n + 1 bytes.
//! - the n payload bytes form one big number read from the last byte towards the first
//!   (mixed-radix arithmetic decoding). Successive fields are taken off it by div/mod:
//!   max symbol value (mod 0x34, + 1), table log (mod 8, + 5), the total of the cumulative
//!   counts, then the cumulative count of each midpoint of a binary interval tree over the
//!   symbols, each coded in the range allowed by its interval's end points.
//! - in low-probability mode every symbol's count is stored + 1, so -1 counts code as 0.

/// Decoder state over the payload bytes: `x` holds at least 40 bits while bytes remain.
use alloc::vec::Vec;

struct Num<'a> {
    bytes: &'a [u8],
    left: usize,
    x: u64,
}

impl Num<'_> {
    fn refill(&mut self) {
        while self.left > 0 && (self.x >> 32) < 0x100 {
            self.x = (self.x << 8) | self.bytes[self.left] as u64;
            self.left -= 1;
        }
    }

    /// Takes `x mod m` off the number.
    fn take(&mut self, m: u64) -> u64 {
        let v = self.x % m;
        self.x /= m;
        self.refill();
        v
    }
}

/// (middle, first, last) of the interval tree over [0, n]: each node, then its upper half,
/// then its lower half, and a final (0, 0, 1) entry.
fn tree(n: u32) -> Vec<(u32, u32, u32)> {
    fn walk(lo: u32, hi: u32, out: &mut Vec<(u32, u32, u32)>) {
        if hi - lo < 2 {
            return;
        }
        let mid = (lo + hi) / 2;
        out.push((mid, lo, hi));
        walk(mid, hi, out);
        walk(lo, mid, out);
    }
    let mut out = Vec::with_capacity(n as usize);
    walk(0, n, &mut out);
    out.push((0, 0, 1));
    out
}

/// Reads a BIC normalized-count header. Returns (counts per symbol, table log, bytes used).
pub fn read_ncount(src: &[u8], max_symbol: u32) -> Result<(Vec<i32>, u8, usize), &'static str> {
    let first = *src.first().ok_or("empty FSE header")?;
    let n = (first & 0x7f) as usize;
    let low_prob = (first >> 7) as i32;
    if n + 1 >= src.len() {
        return Err("FSE header runs past the block");
    }
    let mut num = Num { bytes: src, left: n, x: 0 };
    num.refill();
    let char_num = num.take(0x34) as u32 + 1; // max symbol value
    if char_num > max_symbol {
        return Err("FSE header: too many symbols");
    }
    let table_log = num.take(8) as u32 + 5;
    let total = 1u32 << table_log;
    let last = num.take(total as u64) as u32;
    let char_last = if low_prob != 0 { char_num + last + 2 } else { last + 1 };
    let n_pow2 = (char_num + 1).next_power_of_two();
    if n_pow2 > 0xff {
        return Err("FSE header: symbol count out of range");
    }
    let mut cum = [0u32; 257];
    cum[n_pow2 as usize] = char_last;
    for (mid, lo, hi) in tree(n_pow2) {
        let (a, b) = (cum[lo as usize], cum[hi as usize]);
        if a == b {
            for v in &mut cum[lo as usize + 1..hi as usize] {
                *v = a;
            }
        } else {
            let range = b.wrapping_sub(a).wrapping_add(1) as u64;
            cum[mid as usize] = num.take(range) as u32 + a;
        }
    }
    let mut counts = Vec::with_capacity(char_num as usize + 1);
    let mut acc = 0i32;
    let mut remaining = total as i32;
    for &c in &cum[1..=char_num as usize + 1] {
        let dist = (c as i16 as i32) - acc;
        acc += dist;
        let count = dist - low_prob;
        remaining -= count.abs();
        counts.push(count);
    }
    if remaining != 0 {
        return Err("FSE header: counts do not fill the table");
    }
    if num.left != 0 {
        return Err("FSE header: unused payload bytes");
    }
    Ok((counts, table_log as u8, n + 1))
}
