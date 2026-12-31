use std::path::PathBuf;
use std::process::ExitCode;

const USAGE: &str = "Usage: bundle <APP_EXECUTABLE> <OUTPUT_FOLDER> [--engine <INFERRAX_BINARY>]";

fn main() -> ExitCode {
    let mut paths = Vec::new();
    let mut engine = None;
    let mut args = std::env::args_os().skip(1);
    while let Some(arg) = args.next() {
        if arg == "--engine" {
            let Some(path) = args.next() else {
                eprintln!("{USAGE}");
                return ExitCode::from(2);
            };
            engine = Some(PathBuf::from(path));
        } else {
            paths.push(PathBuf::from(arg));
        }
    }
    let [app, out] = paths.as_slice() else {
        eprintln!("{USAGE}");
        return ExitCode::from(2);
    };
    match inferrax_app::bundle::create(app, engine.as_deref(), out) {
        Ok(path) => {
            println!("{}", path.display());
            ExitCode::SUCCESS
        }
        Err(e) => {
            eprintln!("bundle: {e}");
            ExitCode::FAILURE
        }
    }
}
