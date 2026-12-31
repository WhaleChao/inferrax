//! Facts about this Mac.

use std::ffi::CString;
use std::mem::MaybeUninit;
use std::os::unix::ffi::OsStrExt;
use std::path::Path;

/// Free space on the volume that holds `path`, which does not have to exist yet.
pub fn free_bytes(path: &Path) -> Option<u64> {
    let existing = path.ancestors().find(|p| p.exists())?;
    let name = CString::new(existing.as_os_str().as_bytes()).ok()?;
    let mut info = MaybeUninit::<libc::statfs>::uninit();
    // SAFETY: the name is NUL-terminated and `info` has room for the answer.
    if unsafe { libc::statfs(name.as_ptr(), info.as_mut_ptr()) } != 0 {
        return None;
    }
    // SAFETY: a successful call has filled it in.
    let info = unsafe { info.assume_init() };
    Some(info.f_bavail.saturating_mul(u64::from(info.f_bsize)))
}

/// Installed memory, or 0 if macOS does not say.
pub fn memory_bytes() -> u64 {
    let mut bytes = 0u64;
    let mut size = size_of::<u64>();
    // SAFETY: `size` is the size of `bytes`, and nothing is written back to the system.
    let status = unsafe {
        libc::sysctlbyname(
            c"hw.memsize".as_ptr(),
            (&raw mut bytes).cast(),
            &raw mut size,
            std::ptr::null_mut(),
            0,
        )
    };
    if status == 0 { bytes } else { 0 }
}
