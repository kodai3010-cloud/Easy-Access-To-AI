use anyhow::Result;

#[tokio::main]
async fn main() -> Result<()> {
    tracing_subscriber::fmt::init();
    tracing::info!("External AI Brain — Device Firmware starting");
    Ok(())
}
