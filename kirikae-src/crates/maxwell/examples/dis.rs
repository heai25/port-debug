//! Disassemble a Maxwell (SM5x) shader dump (`KIRIKAE_SHADER_DUMP` / diag_trace files) into one line per
//! instruction: offset, guard, mnemonic, the raw word and the common operand fields.
//!
//!     cargo run --release -p kirikae-maxwell --example dis -- <file.bin> [header_bytes=0x50]
use kirikae_maxwell::decode::{Insn, RZ, instructions};
use kirikae_maxwell::opcodes::Form;

fn reg(r: u8) -> String {
    if r == RZ { "RZ".into() } else { format!("R{r}") }
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let data = std::fs::read(&a[1]).expect("read");
    let hdr = a.get(2).map(|s| usize::from_str_radix(s.trim_start_matches("0x"), 16).unwrap()).unwrap_or(0x50);
    let code = &data[hdr.min(data.len())..];
    let mut exits = 0;
    for (pc, w) in instructions(code) {
        let Some(i) = Insn::decode(w) else {
            println!("{pc:05x}: ??? {w:016x}");
            continue;
        };
        let (p, n) = i.guard();
        let guard = if (p, n) == (7, false) { String::new() } else { format!("@{}P{} ", if n { "!" } else { "" }, if p == 7 { "T".to_string() } else { p.to_string() }) };
        let b = match i.form() {
            Form::Reg => reg(i.rb()),
            Form::Cbuf => {
                let (s, o) = i.cbuf();
                format!("c[{s}][{o:#x}]")
            }
            Form::Imm => format!("#{:#x}", i.bits(20, 19) | (i.bit(56) as u64) << 19),
        };
        println!("{pc:05x}: {guard}{:<10} {w:016x}  d={} a={} b={} c={} imm32={:#x}", i.name(), reg(i.rd()), reg(i.ra()), b, reg(i.rc()), i.imm32());
        if i.name() == "bra" && guard.is_empty() && i.branch_target(pc) == pc {
            exits += 1;
            if exits > 0 { break; }
        }
    }
}
