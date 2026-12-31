//! Finds the `inferrax` engine binary.

use std::os::unix::fs::PermissionsExt;
use std::path::{Path, PathBuf};

#[derive(Clone, Debug)]
pub struct EngineLocator {
    /// The running app executable.
    pub executable: PathBuf,
    pub current_dir: PathBuf,
}

impl EngineLocator {
    pub fn from_environment() -> Self {
        let executable = std::env::current_exe().unwrap_or_default();
        Self {
            executable: executable.canonicalize().unwrap_or(executable),
            current_dir: std::env::current_dir().unwrap_or_else(|_| PathBuf::from("/")),
        }
    }

    /// The user's choice, then the bundled engine, then the first `target/release/inferrax`
    /// above the executable, then the first one above the current directory.
    pub fn locate(&self, chosen: Option<&Path>) -> Option<PathBuf> {
        let above_executable = self.executable.parent();
        let bundled = above_executable
            .filter(|dir| dir.ends_with("Contents/MacOS"))
            .and_then(Path::parent)
            .map(|contents| contents.join("Helpers/inferrax"));
        let builds = above_executable
            .into_iter()
            .flat_map(Path::ancestors)
            .chain(self.current_dir.ancestors())
            .map(|dir| dir.join("target/release/inferrax"));
        chosen
            .map(Path::to_path_buf)
            .into_iter()
            .chain(bundled)
            .chain(builds)
            .find(|path| is_executable(path))
    }
}

pub fn is_executable(path: &Path) -> bool {
    path.metadata()
        .is_ok_and(|m| m.is_file() && m.permissions().mode() & 0o111 != 0)
}
