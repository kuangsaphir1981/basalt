//! Cross-platform helpers for spawning child processes without flashing a
//! console window on Windows. A Tauri GUI app has no console of its own, so
//! every `Command::new(...).spawn()` of a console-subsystem binary (aria2c,
//! basalt.exe, python, tar) pops a black cmd window over the UI unless we
//! pass CREATE_NO_WINDOW.

#[allow(dead_code)]
pub fn no_window(cmd: &mut std::process::Command) {
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        const CREATE_NO_WINDOW: u32 = 0x0800_0000;
        cmd.creation_flags(CREATE_NO_WINDOW);
    }
    #[cfg(not(windows))]
    let _ = cmd;
}
