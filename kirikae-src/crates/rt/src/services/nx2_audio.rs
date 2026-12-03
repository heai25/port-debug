//! Switch 2 audio services that sit next to audren: auddmg:u (the virtual device manager the SDK's
//! nn::audio::devmgr talks to) and audsmx:u (the system mixer). One virtual output device feeds the
//! host mixer; there are no input devices. Command ids and the 0x228-byte property block follow
//! what the Switch 2 SDK sends (INx2AudioVirtualDeviceManager); some ids are inferred from use.

use std::sync::Arc;

use crate::cpu::Cpu;
use crate::services::stub::unimplemented;
use crate::services::{Reply, Request, Service};

const OUTPUT_NAME: &[u8] = b"AudioVirtualOutput0";
const NAME_SIZE: usize = 0x100;
const PROPERTIES_SIZE: usize = 0x228;
/// The host mixer's output (audio::output plays 2 channels at 48 kHz).
const CHANNELS: u32 = 2;
const SAMPLE_RATE: u32 = 48_000;
/// Audio module (153) results.
const RESULT_NOT_SUPPORTED: u32 = 0x40299;
const RESULT_INVALID_ARGUMENT: u32 = 0x70899;

fn name_block() -> [u8; NAME_SIZE] {
    let mut n = [0u8; NAME_SIZE];
    n[..OUTPUT_NAME.len()].copy_from_slice(OUTPUT_NAME);
    n
}

fn write_out(c: &Cpu, req: &Request, bytes: &[u8]) -> bool {
    let Some(b) = req.out_buf(0) else { return false };
    let n = (b.size as usize).min(bytes.len());
    let mut v = vec![0u8; b.size as usize];
    v[..n].copy_from_slice(&bytes[..n]);
    c.process().memory.write(b.addr, &v)
}

/// auddmg:u: command 0 opens the virtual device manager.
pub struct AudDmg;

impl Service for AudDmg {
    fn name(&self) -> String {
        "auddmg:u".into()
    }

    fn call(&self, c: &mut Cpu, req: &Request) -> Reply {
        match req.cmd {
            0 => Reply::ok().object(Arc::new(VirtualDeviceManager)),
            _ => unimplemented("auddmg:u", c, req),
        }
    }
}

struct VirtualDeviceManager;

impl Service for VirtualDeviceManager {
    fn name(&self) -> String {
        "auddmg:u/IVirtualDeviceManager".into()
    }

    fn call(&self, c: &mut Cpu, req: &Request) -> Reply {
        match req.cmd {
            // ListVirtualOutputDevices -> count, names (0x100 each)
            0 => {
                let fits = req.out_buf(0).is_some_and(|b| b.size as usize >= NAME_SIZE);
                if fits {
                    write_out(c, req, &name_block());
                }
                Reply::ok().u32(fits as u32)
            }
            // GetDefaultVirtualOutputDevice -> name
            100 => {
                write_out(c, req, &name_block());
                Reply::ok()
            }
            // IsVirtualOutputDeviceStreamFormatSupported(sample type, channels, rate, functionality)
            300 => {
                let (channels, rate, functionality) = (req.u32(4), req.u32(8), req.u32(12));
                let ok = functionality == 1 && matches!(channels, 1 | 2 | 6) && rate == SAMPLE_RATE;
                if ok { Reply::ok() } else { Reply::err(RESULT_NOT_SUPPORTED) }
            }
            // GetVirtualOutputDeviceProperties(name) -> block: name, then type 3, 2, channels, rate,
            // the device name at 0x110, latency (ns) at 0x218 and a nonzero device id at 0x220
            // (output streams pass the id on; zero breaks stream creation).
            401 => {
                let mut block = [0u8; PROPERTIES_SIZE];
                block[..NAME_SIZE].copy_from_slice(&name_block());
                for (i, v) in [3u32, 2, CHANNELS, SAMPLE_RATE].iter().enumerate() {
                    block[0x100 + 4 * i..0x104 + 4 * i].copy_from_slice(&v.to_le_bytes());
                }
                block[0x110..0x110 + 13].copy_from_slice(b"AudioTvOutput");
                block[0x218..0x220].copy_from_slice(&10_000_000u64.to_le_bytes());
                block[0x220..0x224].copy_from_slice(&1u32.to_le_bytes());
                write_out(c, req, &block);
                Reply::ok()
            }
            // device state change event: never signalled
            500 => Reply::ok().copy_handle(c.process().create_event(false)),
            // AttachStream / DetachStream
            700 | 800 => Reply::ok(),
            // the input side (ListVirtualInputDevices and friends): no input devices
            _ => {
                c.process().warn_once(format!("auddmg:u manager: command {} answered with a zero count (no input devices)", req.cmd));
                Reply::ok().u32(0)
            }
        }
    }
}

/// audsmx:u: command 0 opens a user session of the system mixer.
pub struct AudSmx;

impl Service for AudSmx {
    fn name(&self) -> String {
        "audsmx:u".into()
    }

    fn call(&self, c: &mut Cpu, req: &Request) -> Reply {
        match req.cmd {
            0 => Reply::ok().object(Arc::new(SysmixSession)),
            _ => unimplemented("audsmx:u", c, req),
        }
    }
}

struct SysmixSession;

impl Service for SysmixSession {
    fn name(&self) -> String {
        "audsmx:u/ISession".into()
    }

    fn call(&self, c: &mut Cpu, req: &Request) -> Reply {
        match req.cmd {
            // CreateStream(device, flags): no sysmix streams here (output goes through audren);
            // refused as the system refuses a device it does not have.
            1 => {
                c.process().warn_once(format!("audsmx:u: CreateStream device {} flags {:#x} refused (no sysmix streams)", req.u32(0), req.u32(4)));
                Reply::err(RESULT_INVALID_ARGUMENT)
            }
            // Engage / DisengageStreams
            2 | 3 => Reply::ok(),
            _ => unimplemented("audsmx:u/ISession", c, req),
        }
    }
}
