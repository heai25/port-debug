use std::sync::Arc;

use crate::cpu::Cpu;
use crate::services::stub::unimplemented;
use crate::services::{Reply, Request, Service};

pub struct Pctl {
    pub name: &'static str,
}

impl Service for Pctl {
    fn name(&self) -> String {
        self.name.into()
    }

    fn call(&self, c: &mut Cpu, req: &Request) -> Reply {
        match req.cmd {
            0 | 1 => Reply::ok().object(Arc::new(ParentalControlService)),
            _ => unimplemented(self.name, c, req),
        }
    }
}

/// The parental control session the game uses to ask whether it is restricted.
struct ParentalControlService;

impl Service for ParentalControlService {
    fn name(&self) -> String {
        "pctl/IParentalControlService".into()
    }

    fn call(&self, c: &mut Cpu, req: &Request) -> Reply {
        match req.cmd {
            // GetPctlInfo: PctlInfo { block, report_parental, out_ofdate }. Every flag clear means no
            // restriction and nothing to report, which is what a console with no parental control set
            // answers, and what the game keeps running for.
            1 => Reply::ok().bytes(&[0u8; 12]),
            _ => unimplemented("pctl/IParentalControlService", c, req),
        }
    }
}
