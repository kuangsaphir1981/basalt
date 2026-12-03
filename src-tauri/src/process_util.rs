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

/// Kill every orphaned/stale aria2 process that is downloading the given
/// output file. This is the core guard against the corruption seen when the
/// app was closed abruptly (leaving aria2 running) and a second launch started
/// another aria2 on the SAME file: multiple writers + `-c` share one `.aria2`
/// control file, which silently destroys data (full 0x00 holes).
///
/// Returns the number of processes terminated.
#[allow(dead_code)]
pub fn kill_stale_aria2_for(target_file_name: &str) -> usize {
    #[cfg(windows)]
    {
        // Match the `-o <filename>` argument aria2 was spawned with. Escape
        // single quotes so a pathological file name cannot break the script.
        let escaped = target_file_name.replace('\'', "''");
        let script = format!(
            "$n=0; Get-CimInstance Win32_Process -Filter \"Name='aria2c.exe'\" | \
             Where-Object {{ $_.CommandLine -like '*-o {file}*' }} | \
             ForEach-Object {{ Stop-Process -Id $_.ProcessId -Force -ErrorAction SilentlyContinue; $n++ }}; \
             Write-Output $n",
            file = escaped,
        );
        let mut cmd = std::process::Command::new("powershell");
        no_window(&mut cmd);
        let out = cmd
            .args(["-NoProfile", "-NonInteractive", "-Command", &script])
            .output();
        match out {
            Ok(o) => String::from_utf8_lossy(&o.stdout).trim().parse().unwrap_or(0),
            Err(_) => 0,
        }
    }
    #[cfg(not(windows))]
    {
        let _ = target_file_name;
        0
    }
}
