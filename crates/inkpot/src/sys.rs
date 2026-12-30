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

/// Parse `MemTotal:` from Linux `/proc/meminfo` into bytes.
#[allow(dead_code)]
pub(crate) fn parse_meminfo_total_bytes(meminfo: &str) -> Option<u64> {
    for line in meminfo.lines() {
        let Some(rest) = line.strip_prefix("MemTotal:") else {
            continue;
        };
        let mut parts = rest.split_whitespace();
        let val: u64 = parts.next()?.parse().ok()?;
        let unit = parts.next().unwrap_or("kB");
        let mult: u64 = match unit {
            "kB" | "KB" => 1024,
            "mB" | "MB" => 1024 * 1024,
            "gB" | "GB" => 1024 * 1024 * 1024,
            "B" => 1,
            _ => 1024,
        };
        return val.checked_mul(mult);
    }
    None
}

/// Total physical RAM in bytes (`sysctl hw.memsize` on macOS, `/proc/meminfo` on Linux).
pub fn physical_memory_bytes() -> Option<u64> {
    #[cfg(target_os = "macos")]
    {
        sysctl_u64("hw.memsize")
    }
    #[cfg(target_os = "linux")]
    {
        let text = std::fs::read_to_string("/proc/meminfo").ok()?;
        parse_meminfo_total_bytes(&text)
    }
    #[cfg(not(any(target_os = "macos", target_os = "linux")))]
    {
        None
    }
}

/// RAM-aware default `--max-ctx` tiers for Apple Silicon Metal (`--kv half`):
/// - `>= 48 GiB` RAM: `131072` (128k)
/// - `>= 28 GiB` RAM (32 / 36 GB Macs): `65536` (64k, ~2.33 GiB/slot)
/// - `>= 20 GiB` RAM (24 GB Macs): `32768` (32k)
/// - `< 20 GiB` RAM (16 GB Macs): `16384` (16k)
/// - Unreadable / unknown RAM: fallback `8192`.
pub fn default_max_ctx_for_ram_bytes(ram_bytes: Option<u64>) -> usize {
    let Some(bytes) = ram_bytes else {
        return 8192;
    };
    const GIB: u64 = 1 << 30;
    if bytes >= 48 * GIB {
        131_072
    } else if bytes >= 28 * GIB {
        65_536
    } else if bytes >= 20 * GIB {
        32_768
    } else {
        16_384
    }
}

/// Auto-detected default `--max-ctx` for Metal (`serve` and `studio` on macOS).
pub fn default_metal_max_ctx() -> usize {
    default_max_ctx_for_ram_bytes(physical_memory_bytes())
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_max_ctx_ram_tiers_and_fallback() {
        const GIB: u64 = 1 << 30;
        assert_eq!(default_max_ctx_for_ram_bytes(None), 8192);
        assert_eq!(default_max_ctx_for_ram_bytes(Some(16 * GIB)), 16_384);
        assert_eq!(default_max_ctx_for_ram_bytes(Some(19 * GIB)), 16_384);
        assert_eq!(default_max_ctx_for_ram_bytes(Some(20 * GIB)), 32_768);
        assert_eq!(default_max_ctx_for_ram_bytes(Some(24 * GIB)), 32_768);
        assert_eq!(default_max_ctx_for_ram_bytes(Some(28 * GIB)), 65_536);
        assert_eq!(default_max_ctx_for_ram_bytes(Some(32 * GIB)), 65_536);
        assert_eq!(default_max_ctx_for_ram_bytes(Some(36 * GIB)), 65_536);
        assert_eq!(default_max_ctx_for_ram_bytes(Some(48 * GIB)), 131_072);
        assert_eq!(default_max_ctx_for_ram_bytes(Some(64 * GIB)), 131_072);
    }

    #[test]
    fn parse_meminfo_and_detect_host_ram() {
        let sample = "MemTotal:       33554432 kB\nMemFree:        12345678 kB\n";
        assert_eq!(parse_meminfo_total_bytes(sample), Some(32 * (1 << 30)));
        assert_eq!(parse_meminfo_total_bytes("MemFree: 100 kB\n"), None);
        let host = physical_memory_bytes();
        assert!(host.is_some_and(|b| b > 0), "expected positive host RAM bytes, got {host:?}");
    }
}
