// ghisbuild — GHiSDTMP build front-end (Rust).
//
// Locates the Rust toolchain, prepares the MSVC linker environment on Windows
// (vcvars64.bat) when link.exe is not already on PATH, then runs
// `cargo build --release` in the workspace root.
//
// Usage:
//   ghisbuild              build the release binaries (default)
//   ghisbuild --debug      build the debug binaries
//   ghisbuild check        cargo check
//   ghisbuild clean        cargo clean
//   ghisbuild -- <args>    pass extra arguments to cargo
//   ghisbuild --help

use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, ExitCode};

const BINS: [&str; 4] = ["ghisc", "ghisllm", "ghisgemm", "ghisbuild"];

const HELP: &str = "\
ghisbuild — GHiSDTMP build front-end

USAGE:
    ghisbuild [OPTIONS]         build all binaries (release by default)
    ghisbuild --debug           build the debug profile
    ghisbuild check             cargo check
    ghisbuild clean             cargo clean
    ghisbuild -- <ARGS>...      pass extra arguments to cargo
    ghisbuild --help            show this help

The workspace is the nearest ancestor of the running executable (or of the
current directory) whose Cargo.toml declares the `ghisdtmp` package.

On Windows the MSVC linker is taken from the environment when link.exe is on
PATH; otherwise vcvars64.bat is located automatically (vswhere, the standard
Visual Studio directories, or the GHIS_VCVARS environment variable) and its
environment is applied to the cargo child process.
";

fn find_in_path(exe: &str) -> Option<PathBuf> {
    let path = env::var_os("PATH")?;
    for dir in env::split_paths(&path) {
        let p = dir.join(exe);
        if p.is_file() {
            return Some(p);
        }
    }
    None
}

fn looks_like_root(dir: &Path) -> bool {
    match fs::read_to_string(dir.join("Cargo.toml")) {
        Ok(t) => t.contains("name = \"ghisdtmp\"") || t.contains("name = \"ghisprog\""),
        Err(_) => false,
    }
}

fn find_root() -> Option<PathBuf> {
    let mut starts: Vec<PathBuf> = Vec::new();
    if let Ok(exe) = env::current_exe() {
        if let Some(d) = exe.parent() {
            starts.push(d.to_path_buf());
        }
    }
    if let Ok(cwd) = env::current_dir() {
        starts.push(cwd);
    }
    for s in starts {
        for a in s.ancestors() {
            if looks_like_root(a) {
                return Some(a.to_path_buf());
            }
            // installed layout: <install>\src\Cargo.toml beside <install>\bin\ghisbuild.exe
            let sub = a.join("src");
            if looks_like_root(&sub) {
                return Some(sub);
            }
        }
    }
    None
}

fn find_cargo() -> Option<PathBuf> {
    let exe = if cfg!(windows) { "cargo.exe" } else { "cargo" };
    if let Some(c) = env::var_os("CARGO") {
        let p = PathBuf::from(c);
        if p.is_file() {
            return Some(p);
        }
    }
    if let Some(home) = env::var_os("CARGO_HOME") {
        let p = PathBuf::from(home).join("bin").join(exe);
        if p.is_file() {
            return Some(p);
        }
    }
    if let Some(p) = find_in_path(exe) {
        return Some(p);
    }
    if let Some(home) = env::var_os("USERPROFILE").or_else(|| env::var_os("HOME")) {
        let p = PathBuf::from(home).join(".cargo").join("bin").join(exe);
        if p.is_file() {
            return Some(p);
        }
    }
    None
}

/// Locate vcvars64.bat on Windows.
#[cfg(windows)]
fn find_vcvars() -> Option<PathBuf> {
    // 1. explicit override
    if let Some(p) = env::var_os("GHIS_VCVARS") {
        let p = PathBuf::from(p);
        if p.is_file() {
            return Some(p);
        }
    }
    // 2. an already-initialised Visual Studio developer environment
    for key in ["VCINSTALLDIR", "VSINSTALLDIR"] {
        if let Some(v) = env::var_os(key) {
            let base = PathBuf::from(v);
            for rel in [
                "Auxiliary\\Build\\vcvars64.bat",
                "VC\\Auxiliary\\Build\\vcvars64.bat",
            ] {
                let p = base.join(rel);
                if p.is_file() {
                    return Some(p);
                }
            }
        }
    }
    // 3. vswhere (Visual Studio Installer)
    for pf in ["ProgramFiles(x86)", "ProgramFiles"] {
        if let Some(v) = env::var_os(pf) {
            let vswhere = PathBuf::from(&v)
                .join("Microsoft Visual Studio")
                .join("Installer")
                .join("vswhere.exe");
            if vswhere.is_file() {
                if let Ok(out) = Command::new(&vswhere)
                    .args([
                        "-all",
                        "-prerelease",
                        "-products",
                        "*",
                        "-find",
                        "VC\\Auxiliary\\Build\\vcvars64.bat",
                    ])
                    .output()
                {
                    let text = String::from_utf8_lossy(&out.stdout);
                    for line in text.lines() {
                        let p = PathBuf::from(line.trim());
                        if p.is_file() {
                            return Some(p);
                        }
                    }
                }
            }
        }
    }
    // 4. standard layouts on every drive:
    //    <drive>\Program Files\Microsoft Visual Studio\<year>\<edition>\VC\Auxiliary\Build\vcvars64.bat
    for letter in b'A'..=b'Z' {
        let drive = format!("{}:\\", letter as char);
        if fs::read_dir(&drive).is_err() {
            continue;
        }
        for pf in ["Program Files", "Program Files (x86)"] {
            let vs = Path::new(&drive).join(pf).join("Microsoft Visual Studio");
            let Ok(years) = fs::read_dir(&vs) else { continue };
            for year in years.flatten() {
                let Ok(editions) = fs::read_dir(year.path()) else { continue };
                for ed in editions.flatten() {
                    let p = ed
                        .path()
                        .join("VC")
                        .join("Auxiliary")
                        .join("Build")
                        .join("vcvars64.bat");
                    if p.is_file() {
                        return Some(p);
                    }
                }
            }
        }
    }
    None
}

/// Run `call <bat> && set` and parse the resulting environment.
#[cfg(windows)]
fn vcvars_env(bat: &Path) -> Option<Vec<(String, String)>> {
    use std::os::windows::process::CommandExt;
    let mut cmd = Command::new("cmd.exe");
    cmd.raw_arg(format!(
        "/d /s /c \"\"{}\" >nul 2>nul && set\"",
        bat.display()
    ));
    let out = cmd.output().ok()?;
    if !out.status.success() {
        return None;
    }
    let text = String::from_utf8_lossy(&out.stdout);
    let mut vars = Vec::new();
    for line in text.lines() {
        let line = line.trim_end_matches('\r');
        if line.is_empty() || line.starts_with('=') {
            continue;
        }
        if let Some((k, v)) = line.split_once('=') {
            if !k.is_empty() {
                vars.push((k.to_string(), v.to_string()));
            }
        }
    }
    if vars.is_empty() {
        None
    } else {
        Some(vars)
    }
}

fn main() -> ExitCode {
    let args: Vec<String> = env::args().skip(1).collect();
    if args.iter().any(|a| a == "--help" || a == "-h" || a == "/?") {
        print!("{HELP}");
        return ExitCode::SUCCESS;
    }

    let root = match find_root() {
        Some(r) => r,
        None => {
            eprintln!(
                "[ghisbuild] error: could not find the GHiSDTMP workspace (a Cargo.toml with package `ghisdtmp`)"
            );
            return ExitCode::from(2);
        }
    };
    println!("[ghisbuild] workspace: {}", root.display());

    let first = args.first().map(String::as_str).unwrap_or("");
    let check = first == "check";
    let clean = first == "clean";
    let mut debug = false;
    let mut extra: Vec<String> = Vec::new();
    let mut passthrough = false;
    for a in args.iter().skip(if check || clean { 1 } else { 0 }) {
        if passthrough {
            extra.push(a.clone());
            continue;
        }
        match a.as_str() {
            "--" => passthrough = true,
            "--debug" => debug = true,
            "--release" => debug = false,
            _ => extra.push(a.clone()),
        }
    }

    let cargo = match find_cargo() {
        Some(c) => c,
        None => {
            eprintln!("[ghisbuild] error: cargo was not found on PATH.");
            eprintln!(
                "            Install the Rust toolchain from https://rustup.rs and reopen the terminal."
            );
            return ExitCode::from(2);
        }
    };
    println!("[ghisbuild] cargo: {}", cargo.display());

    let out_dir = root.join("target").join(if debug { "debug" } else { "release" });
    // Running the copy inside target\<profile> itself: the linker cannot overwrite the
    // running executable, so skip the ghisbuild binary for this invocation.
    let self_in_target = env::current_exe()
        .ok()
        .and_then(|p| fs::canonicalize(p).ok())
        .zip(fs::canonicalize(&out_dir).ok())
        .map(|(exe, dir)| exe == dir.join(if cfg!(windows) { "ghisbuild.exe" } else { "ghisbuild" }))
        .unwrap_or(false);

    let mut cmd = Command::new(&cargo);
    cmd.current_dir(&root);
    let mut shown = String::from("cargo");
    if clean {
        cmd.arg("clean");
        shown.push_str(" clean");
    } else if check {
        cmd.arg("check");
        shown.push_str(" check");
        if !debug {
            cmd.arg("--release");
            shown.push_str(" --release");
        }
    } else {
        cmd.arg("build");
        shown.push_str(" build");
        if !debug {
            cmd.arg("--release");
            shown.push_str(" --release");
        }
        if self_in_target {
            for b in ["ghisc", "ghisllm", "ghisgemm"] {
                cmd.arg("--bin").arg(b);
                shown.push_str(" --bin ");
                shown.push_str(b);
            }
        }
    }
    cmd.args(&extra);
    for a in &extra {
        shown.push(' ');
        shown.push_str(a);
    }
    if self_in_target && !clean && !check {
        println!(
            "[ghisbuild] note: running from {} — rebuilding the other binaries only; run the workspace-root copy to rebuild ghisbuild too.",
            out_dir.display()
        );
    }

    #[cfg(windows)]
    if find_in_path("link.exe").is_none() {
        match find_vcvars() {
            Some(bat) => {
                println!("[ghisbuild] msvc: {}", bat.display());
                match vcvars_env(&bat) {
                    Some(vars) => {
                        cmd.envs(vars);
                    }
                    None => {
                        eprintln!(
                            "[ghisbuild] warning: failed to read the MSVC environment from {}",
                            bat.display()
                        );
                    }
                }
            }
            None => {
                eprintln!(
                    "[ghisbuild] warning: link.exe is not on PATH and vcvars64.bat was not found."
                );
                eprintln!(
                    "            Install the Visual Studio C++ build tools, or set GHIS_VCVARS to the path of vcvars64.bat."
                );
            }
        }
    }

    println!("[ghisbuild] {shown}");
    let status = match cmd.status() {
        Ok(s) => s,
        Err(e) => {
            eprintln!("[ghisbuild] error: failed to start cargo: {e}");
            return ExitCode::from(1);
        }
    };
    if !status.success() {
        eprintln!("[ghisbuild] cargo failed: {status}");
        return ExitCode::from(1);
    }

    if !clean && !check {
        let dir = out_dir;
        println!("[ghisbuild] done:");
        for b in BINS {
            if self_in_target && b == "ghisbuild" {
                continue;
            }
            let name = if cfg!(windows) {
                format!("{b}.exe")
            } else {
                b.to_string()
            };
            let p = dir.join(name);
            match fs::metadata(&p) {
                Ok(m) => println!("  {} ({} bytes)", p.display(), m.len()),
                Err(_) => println!("  {} (missing)", p.display()),
            }
        }
    }
    ExitCode::SUCCESS
}
