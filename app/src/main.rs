use inferrax_app::app::App;
use inferrax_app::engine::EngineConfig;
use inferrax_app::gui;
use inferrax_app::hub::HubConfig;
use inferrax_app::library::SettingsStore;
use inferrax_app::locate::EngineLocator;
use std::process::ExitCode;

fn main() -> ExitCode {
    if std::env::args().nth(1).as_deref() == Some("--version") {
        println!("Inferrax app {}", env!("CARGO_PKG_VERSION"));
        return ExitCode::SUCCESS;
    }
    let Some(path) = SettingsStore::default_path() else {
        eprintln!("inferrax-app: the home folder is not known");
        return ExitCode::FAILURE;
    };
    gui::run(App::new(
        SettingsStore::new(path),
        EngineLocator::from_environment(),
        EngineConfig::default(),
        HubConfig::new(|name| std::env::var(name).ok()),
    ));
    ExitCode::SUCCESS
}
