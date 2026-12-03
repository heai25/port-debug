//! Writes the decompressed text/ro/data segments of an NSO (LZ4 or Switch 2 ZBIC) to <out>.text/.ro/.data,
//! so their SHA-256 can be checked against the NSO header. usage: nso_segments <nso> <out-prefix>
fn main() {
    let args: Vec<String> = std::env::args().collect();
    let file = std::fs::read(&args[1]).expect("read nso");
    let h = kirikae_loader::nso::Header::parse(&file).expect("nso header");
    let image = kirikae_loader::nso::load(&file, 0).expect("nso load");
    for (s, name) in h.segments.iter().zip(["text", "ro", "data"]) {
        let seg = &image.memory[s.mem_offset as usize..s.mem_offset as usize + s.size as usize];
        std::fs::write(format!("{}.{name}", args[2]), seg).expect("write segment");
    }
}
