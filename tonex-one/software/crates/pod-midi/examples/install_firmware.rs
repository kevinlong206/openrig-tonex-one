//! Installs a locally built firmware to the connected pedal's flash, as the app's Step 3 does, but
//! with the given images instead of the release the app bundles. Refuses unless `backup` is a
//! verified stock backup of the same pedal (the only way back to IK's firmware).
//!
//! cargo run -p pod-midi --example install_firmware -- <board: one|pedal> <fw.bin> <fw.cold.bin>
//!     <boot_stub.bin> <a2lite.namb> <stock_backup.bin>
use anyhow::{bail, Context, Result};
use pod_midi::tonex::{Board, TonexMidi};
use pod_midi::tonex_flash::{run_install, validate_stock_backup_file_for, BundledImages};
use std::sync::atomic::AtomicBool;
use std::sync::Arc;

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let [board, fw, cold, stub, namb, backup] = args.as_slice() else {
        bail!("usage: install_firmware <one|pedal> <fw.bin> <fw.cold.bin> <boot_stub.bin> <a2lite.namb> <stock_backup.bin>");
    };
    let board = match board.as_str() {
        "one" => Board::ToneXOne,
        "pedal" => Board::ToneXPedal,
        other => bail!("unknown board {other:?}"),
    };
    let read = |p: &String| std::fs::read(p).with_context(|| format!("reading {p}"));
    let (fw, cold, stub, namb) = (read(fw)?, read(cold)?, read(stub)?, read(namb)?);

    validate_stock_backup_file_for(std::path::Path::new(backup), board)
        .map_err(|e| anyhow::anyhow!("stock backup refused: {e}"))?;
    println!("Stock backup verified: {backup}");

    let mut dev = TonexMidi::connect(Arc::new(|| {}), "OpenRig install")?;
    let imgs = BundledImages {
        board,
        boot_stub: &stub,
        fw_bin: &fw,
        cold_bin: &cold,
        namb_bin: &namb,
        fw_version: "local build",
        fw_ver: (0, 0, 0),
    };
    let mut last = String::new();
    let out = run_install(&mut dev, &imgs, &AtomicBool::new(false), &mut |p| {
        if p.stage != last {
            println!("[{:3.0}%] {}", p.fraction * 100.0, p.stage);
            last = p.stage.to_string();
        }
    })
    .map_err(|e| anyhow::anyhow!("install failed: {e}"))?;
    println!("{}\nSHA-256 {}", out.summary, out.sha256_hex);
    Ok(())
}
