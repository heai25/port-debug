//! Disassemble an SM70+ (Switch 2) shader dump.
//! usage: sm70dis <file> [header_bytes=0x80]
fn main() {
    let a: Vec<String> = std::env::args().collect();
    let data = std::fs::read(&a[1]).expect("read");
    let hdr = a.get(2).map(|s| usize::from_str_radix(s.trim_start_matches("0x"), 16).unwrap()).unwrap_or(0x80);
    print!("{}", kirikae_maxwell::sm70::disasm_all(&data[hdr.min(data.len())..], 0));
}
