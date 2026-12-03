//! Builds the vendored libopus (float, plain C, no SIMD dispatch) with cc.
use std::path::Path;

fn sources(mk: &Path, vars: &[&str]) -> Vec<String> {
    let text = std::fs::read_to_string(mk).expect("read .mk");
    let mut out = Vec::new();
    let mut current: Option<String> = None;
    for line in text.lines() {
        let line = line.trim();
        if let Some((name, rest)) = line.split_once('=') {
            current = Some(name.trim().to_string());
            for f in rest.split_whitespace().filter(|f| *f != "\\") {
                if vars.contains(&current.as_deref().unwrap()) {
                    out.push(f.to_string());
                }
            }
            continue;
        }
        if let Some(name) = &current {
            if vars.contains(&name.as_str()) {
                out.extend(line.split_whitespace().filter(|f| *f != "\\").map(String::from));
            }
        }
        if line.is_empty() {
            current = None;
        }
    }
    out
}

fn main() {
    let root = Path::new("opus");
    let mut files = Vec::new();
    files.extend(sources(&root.join("celt_sources.mk"), &["CELT_SOURCES"]));
    files.extend(sources(&root.join("silk_sources.mk"), &["SILK_SOURCES", "SILK_SOURCES_FLOAT"]));
    files.extend(sources(&root.join("opus_sources.mk"), &["OPUS_SOURCES", "OPUS_SOURCES_FLOAT"]));
    let mut b = cc::Build::new();
    b.include(root.join("include"))
        .include(root.join("celt"))
        .include(root.join("silk"))
        .include(root.join("silk/float"))
        .include(root.join("src"))
        .include(root)
        .define("OPUS_BUILD", None)
        .define("USE_ALLOCA", None)
        .define("HAVE_LRINTF", None)
        .define("PACKAGE_VERSION", Some("\"1.5-kirikae\""))
        .opt_level(3)
        .warnings(false);
    for f in &files {
        b.file(root.join(f));
    }
    b.compile("opus");
    println!("cargo:rerun-if-changed=build.rs");
}
