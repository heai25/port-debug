//! The Cranelift backend for kirikae_rt::jit: compiles code that games load while they run (NROs)
//! one function at a time, with the same code generator the static builds use.

use std::collections::{BTreeSet, HashMap};
use std::sync::Mutex;

use cranelift_jit::{JITBuilder, JITModule};
use kirikae_loader::Image;
use kirikae_rt::abi::{self, GuestFn};
use kirikae_rt::jit::{Backend, CodeRegion};

use crate::clif::{host_isa, Compiler};
use crate::discover::{build_function, CodeSpace};

struct Module {
    image: Option<Image>,
    compiler: Compiler<JITModule>,
}

#[derive(Default)]
struct Jit {
    /// One JIT module per loaded guest module (base, generation), so a module mapped again at the
    /// same address never clashes with the code of the one before.
    modules: Mutex<HashMap<(u64, u64), Module>>,
}

fn new_compiler() -> Option<Compiler<JITModule>> {
    let mut b = JITBuilder::with_isa(host_isa().ok()?, cranelift_module::default_libcall_names());
    for (name, ptr) in abi::helpers() {
        b.symbol(name, ptr);
    }
    Compiler::new(JITModule::new(b)).ok()
}

impl Backend for Jit {
    fn compile(&self, r: &CodeRegion, entry: u64) -> Option<GuestFn> {
        let mut modules = self.modules.lock().unwrap();
        let key = (r.base, r.generation);
        if !modules.contains_key(&key) {
            let end = r.base + r.bytes.len() as u64;
            let image = Image { base: r.base, memory: r.bytes.clone(), text: r.text.clone(), ro: r.ro.clone(), data: end..end, bss: end..end, entry: r.base };
            modules.insert(key, Module { image: Some(image), compiler: new_compiler()? });
        }
        let m = modules.get_mut(&key)?;
        let image = m.image.as_ref()?;
        let space = CodeSpace::new(vec![image]);
        // Only this entry counts as a function start: calls go through the dispatcher, which compiles
        // each callee the first time it runs.
        let entries = BTreeSet::from([entry]);
        let f = build_function(&space, entry, &entries);
        if f.blocks.is_empty() {
            declined(entry, "no code found there");
            return None;
        }
        let id = match m.compiler.compile(&f, &entries) {
            Ok(id) => id,
            Err(e) => {
                declined(entry, &e);
                return None;
            }
        };
        if let Err(e) = m.compiler.module.finalize_definitions() {
            declined(entry, &e.to_string());
            return None;
        }
        let code = m.compiler.module.get_finalized_function(id);
        // SAFETY: the function was compiled with the guest signature, extern "C" fn(&mut Cpu).
        Some(unsafe { std::mem::transmute::<*const u8, GuestFn>(code) })
    }

    fn forget(&self, r: &CodeRegion) {
        // Keep the compiled code mapped (a thread could still be returning through it), drop the copy
        // of the module's bytes.
        if let Some(m) = self.modules.lock().unwrap().get_mut(&(r.base, r.generation)) {
            m.image = None;
        }
    }
}

/// Diagnostics: the first few functions the run-time compiler could not compile, and why (they stay interpreted).
/// Every one goes to the missing-code report (`<exe>-coverage/missing-code.txt`).
fn declined(entry: u64, why: &str) {
    kirikae_rt::report::note("jit-declined", &format!("{entry:#x}"), || format!("stays interpreted: {why}"));
}

/// Make the runtime compile code loaded at run time instead of interpreting it.
pub fn install() {
    kirikae_rt::jit::install(Box::new(Jit::default()));
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn compiles_functions_of_a_module_loaded_at_run_time() {
        let image = kirikae_loader::load(&kirikae_testkit::hello_nro(), 0x6_0000_0000).unwrap();
        let prog = crate::discover::discover(&image);
        let off = |a: u64| a - image.base;
        let region = CodeRegion {
            base: image.base,
            text: image.text.clone(),
            ro: image.ro.clone(),
            bytes: image.memory[..off(image.ro.end) as usize].to_vec(),
            generation: 7,
        };
        let jit = Jit::default();
        for f in &prog.functions {
            assert!(jit.compile(&region, f.entry).is_some(), "{:#x}", f.entry);
        }
        // compiling the same entry again (after an unload and reload at the same address) is fine
        jit.forget(&region);
        let again = CodeRegion { generation: 8, bytes: region.bytes.clone(), text: region.text.clone(), ro: region.ro.clone(), base: region.base };
        assert!(jit.compile(&again, prog.functions[0].entry).is_some());
        // after forget, the old module no longer compiles new code
        assert!(jit.compile(&region, prog.functions[0].entry).is_none());
    }
}
