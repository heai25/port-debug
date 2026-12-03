//! Build a RomFS image from an extracted folder: mkromfs <folder> <out.bin>
fn main() {
    let a: Vec<String> = std::env::args().collect();
    let n = kirikae_loader::romfs::build(std::path::Path::new(&a[1]), std::path::Path::new(&a[2])).expect("build");
    println!("wrote {} bytes", n);
}
