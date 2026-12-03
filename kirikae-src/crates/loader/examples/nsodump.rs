//! Decompress an NSO and write its image: nsodump <nso> <out.bin>
fn main() {
    let a: Vec<String> = std::env::args().collect();
    let file = std::fs::read(&a[1]).expect("read");
    match kirikae_loader::nso::load(&file, 0) {
        Ok(img) => {
            std::fs::write(&a[2], &img.memory).expect("write");
            println!("ok: {:#x} bytes", img.memory.len());
        }
        Err(e) => println!("error: {e:?}"),
    }
}
