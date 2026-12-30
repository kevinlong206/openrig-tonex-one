use anyhow::{Context, Result};
use pod_midi::tonex::TonexMidi;
use std::{path::PathBuf, sync::Arc};

fn main() -> Result<()> {
    let dir = PathBuf::from(
        std::env::args_os()
            .nth(1)
            .context("Expected a directory of WAVs")?,
    );
    let mut pedal = TonexMidi::connect(Arc::new(|| {}), "IR favorites")?;
    let status = pedal.load_reverb_favorites(&dir, |_| {})?;
    println!(
        "{} favorites loaded, IR {} active",
        status.count, status.selected
    );
    Ok(())
}
