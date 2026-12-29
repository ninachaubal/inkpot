//! The few facts about the machine the rulers need: memory pressure, CPU topology, footprint.

#[cfg(target_os = "macos")]
use std::ffi::CString;

/// `sysctlbyname` for a fixed-size integer value.
#[cfg(target_os = "macos")]
fn sysctl_raw<T: Copy + Default>(name: &str) -> Option<T> {
    let c = CString::new(name).ok()?;
    let mut v = T::default();
    let mut len = std::mem::size_of::<T>();
    // SAFETY: `v` is a valid out-buffer of `len` bytes; the kernel writes at most `len`.
    let rc = unsafe { libc::sysctlbyname(c.as_ptr(), (&mut v as *mut T).cast(), &mut len, std::ptr::null_mut(), 0) };
    (rc == 0 && len == std::mem::size_of::<T>()).then_some(v)
}

#[cfg(not(target_os = "macos"))]
fn sysctl_raw<T: Copy + Default>(_name: &str) -> Option<T> {
    None
}

pub fn sysctl_i32(name: &str) -> Option<i32> {
    sysctl_raw::<i32>(name)
}

pub fn sysctl_u64(name: &str) -> Option<u64> {
    sysctl_raw::<u64>(name)
}

#[cfg(target_os = "macos")]
pub fn sysctl_string(name: &str) -> Option<String> {
    let c = CString::new(name).ok()?;
    let mut len = 0usize;
    // SAFETY: a null buffer asks for the length only.
    if unsafe { libc::sysctlbyname(c.as_ptr(), std::ptr::null_mut(), &mut len, std::ptr::null_mut(), 0) } != 0 {
        return None;
    }
    let mut buf = vec![0u8; len];
    // SAFETY: `buf` has `len` bytes.
    if unsafe { libc::sysctlbyname(c.as_ptr(), buf.as_mut_ptr().cast(), &mut len, std::ptr::null_mut(), 0) } != 0 {
        return None;
    }
    buf.truncate(len);
    while buf.last() == Some(&0) {
        buf.pop();
    }
    String::from_utf8(buf).ok()
}

#[cfg(not(target_os = "macos"))]
pub fn sysctl_string(_name: &str) -> Option<String> {
    None
}

/// "System-wide memory free percentage" as `memory_pressure` prints it (kern.memorystatus_level).
pub fn memory_free_percent() -> Option<i32> {
    sysctl_i32("kern.memorystatus_level")
}

/// CPU clusters, fastest first: (name, physical cores).
pub fn perf_levels() -> Vec<(String, u32)> {
    let n = sysctl_i32("hw.nperflevels").unwrap_or(0);
    (0..n)
        .filter_map(|i| {
            let cores = sysctl_i32(&format!("hw.perflevel{i}.physicalcpu"))? as u32;
            let name = sysctl_string(&format!("hw.perflevel{i}.name")).unwrap_or_else(|| format!("level{i}"));
            Some((name, cores))
        })
        .collect()
}

/// This process's current and peak physical footprint (`phys_footprint`, and its lifetime maximum), from the
/// kernel's own ledger through `proc_pid_rusage`: the numbers `footprint -p <pid>` prints, without a
/// subprocess (that took 0.29 s a call; docs/SERVE.md, G3).
#[cfg(target_os = "macos")]
pub fn footprint_self() -> Option<(u64, u64)> {
    // SAFETY: an all-zero rusage_info_v4 is a valid value of plain integers.
    let mut ri: libc::rusage_info_v4 = unsafe { std::mem::zeroed() };
    // SAFETY: `ri` is a writable rusage_info_v4, the struct that flavor RUSAGE_INFO_V4 fills in.
    let rc = unsafe { libc::proc_pid_rusage(std::process::id() as libc::c_int, libc::RUSAGE_INFO_V4, (&mut ri as *mut libc::rusage_info_v4).cast()) };
    (rc == 0).then_some((ri.ri_phys_footprint, ri.ri_lifetime_max_phys_footprint))
}

#[cfg(not(target_os = "macos"))]
pub fn footprint_self() -> Option<(u64, u64)> {
    None
}

/// The same two numbers from the `footprint` tool (a subprocess, M0's way): kept to check `footprint_self`
/// against it. A temp file of its own for each call, so calls may overlap.
pub fn footprint_self_tool() -> Option<(u64, u64)> {
    static CALLS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let pid = std::process::id().to_string();
    let n = CALLS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let path = std::env::temp_dir().join(format!("inkpot-footprint-{pid}-{n}.json"));
    let ok = std::process::Command::new("/usr/bin/footprint")
        .args(["-p", &pid, "--noCategories", "-f", "bytes", "-j"])
        .arg(&path)
        .stdout(std::process::Stdio::null())
        .stderr(std::process::Stdio::null())
        .status()
        .ok()?
        .success();
    let text = std::fs::read_to_string(&path).ok();
    let _ = std::fs::remove_file(&path);
    if !ok {
        return None;
    }
    let v: serde_json::Value = serde_json::from_str(&text?).ok()?;
    let aux = &v["processes"][0]["auxiliary"];
    Some((aux["phys_footprint"].as_u64()?, aux["phys_footprint_peak"].as_u64()?))
}
