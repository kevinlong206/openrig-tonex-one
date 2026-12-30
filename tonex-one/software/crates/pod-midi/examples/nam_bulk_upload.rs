//! Loads NAM A2-Lite captures into a running pedal's preset slots, the way OpenRig's NAM import
//! does (`TonexMidi::upload_capture_unit_ex`), from a list of `.nam` / `.namb` paths. Used to
//! bring a plugin's favorite models over in one go.
//!
//! ```text
//! cargo run -p pod-midi --example nam_bulk_upload -- <list.txt> [--slot-start 100] [--check]
//! ```
//!
//! `list.txt`: one path per line. Each file must hold a NAM A2-Lite model (an A2 capture or a
//! slimmable A2 file with an A2-Lite size); others are reported and skipped. `--check` only
//! reports. Each capture goes into NAM 1 of its own slot, from `--slot-start` up, with flat
//! knobs and no loudness calibration, in the background (the playing preset doesn't change).
//! Close OpenRig first: it holds the editor session and keeps its own copy of the presets.

use anyhow::{bail, Context, Result};
use pod_midi::tonex::{extract_a2lite_with_meta, TonexMidi};
use std::path::Path;
use std::sync::Arc;
use std::time::Duration;

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let mut list = None;
    let mut slot_start: usize = 100;
    let mut check = false;
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--check" => check = true,
            "--slot-start" => {
                i += 1;
                slot_start = args.get(i).context("--slot-start needs a value")?.parse()?;
            }
            a => list = Some(a.to_string()),
        }
        i += 1;
    }
    let list = list.context("usage: nam_bulk_upload <list.txt> [--slot-start N] [--check]")?;
    let text = std::fs::read_to_string(&list).with_context(|| format!("reading {list}"))?;

    let mut ok = Vec::new();
    for line in text.lines().map(str::trim).filter(|l| !l.is_empty()) {
        match extract_a2lite_with_meta(Path::new(line)) {
            Ok(e) => {
                let sr = e.sample_rate.map_or("?".to_string(), |s| format!("{s}"));
                println!("OK    {} (sr {sr}, loudness {:?})", e.name, e.loudness_db);
                ok.push(e);
            }
            Err(e) => println!("SKIP  {line}: {}", e.root_cause()),
        }
    }
    println!("{} of {} can run on the pedal", ok.len(), text.lines().filter(|l| !l.trim().is_empty()).count());
    if check || ok.is_empty() {
        return Ok(());
    }
    if slot_start + ok.len() > 150 {
        bail!("slots {slot_start}..{} run past the pedal's 150", slot_start + ok.len() - 1);
    }

    let mut dev = TonexMidi::connect(Arc::new(|| {}), "megaDSP import")?;
    std::thread::sleep(Duration::from_millis(500));
    for (k, e) in ok.iter().enumerate() {
        let slot = (slot_start + k) as u8;
        dev.upload_capture_unit_ex(slot, 0, &e.name, &e.weights, 64, 64, 64, 64, 64, 0, None, true)
            .with_context(|| format!("uploading {} to slot {slot}", e.name))?;
        println!("slot {:>3}: {}", slot as usize + 1, e.name);
        // The pedal loads each capture in the background; back-to-back commits can be dropped.
        std::thread::sleep(Duration::from_millis(400));
    }
    std::thread::sleep(Duration::from_secs(2));
    Ok(())
}
