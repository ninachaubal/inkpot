//! DESIGN.md's memory meter, from M1 on: phys_footprint, the resident bytes of the weight mapping,
//! and the lowest system free percentage during the run. A thread samples the free percentage
//! (`kern.memorystatus_level`, what `memory_pressure` prints) every half second and the mapping's
//! residency (`mincore`) every two; under `abort_under` % free it ends the process (the memory rule's
//! 15 %), as `scripts/mac/guarded.py` would.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use serde_json::{Value, json};

/// Bytes of [ptr, ptr + len) resident in memory, by `mincore`. A mapping of the model's size is 1.2 M
/// pages and one `mincore` call over it takes ~0.26 s on Apple Silicon, so a large range is split across a few
/// threads (each takes a run of whole pages; the count is the same).
pub fn resident_bytes(ptr: *const u8, len: usize) -> Option<u64> {
    // SAFETY: sysconf has no preconditions.
    let page = unsafe { libc::sysconf(libc::_SC_PAGESIZE) };
    if page <= 0 || len == 0 {
        return None;
    }
    let page = page as usize;
    let pages = len.div_ceil(page);
    let parts = if pages >= 1 << 16 { 4 } else { 1 };
    let per = pages.div_ceil(parts);
    let addr = ptr as usize;
    let count = |first: usize, n: usize| -> Option<u64> {
        let mut vec = vec![0u8; n];
        let at = addr + first * page;
        let bytes = (n * page).min(len - first * page);
        // SAFETY: `at` is page-aligned inside the live mapping of `len` bytes starting at `ptr` (page
        // aligned), `bytes` stays inside it; `vec` has one byte per page.
        let rc = unsafe { libc::mincore(at as *mut _, bytes, vec.as_mut_ptr() as *mut _) };
        (rc == 0).then(|| vec.iter().filter(|&&b| b & 1 != 0).count() as u64)
    };
    let total: Option<u64> = std::thread::scope(|sc| {
        let hs: Vec<_> = (0..parts)
            .filter(|k| k * per < pages)
            .map(|k| {
                let count = &count;
                sc.spawn(move || count(k * per, per.min(pages - k * per)))
            })
            .collect();
        hs.into_iter().map(|h| h.join().ok().flatten()).sum()
    });
    total.map(|n| n * page as u64)
}

#[derive(Default)]
struct State {
    lowest_free: Option<i32>,
    resident_max: u64,
    samples: u64,
    /// Per extra region: the most resident sampled.
    region_max: Vec<u64>,
}

/// A part of a mapping whose residency is reported on its own (M3: the model's BF16 region, the
/// wrapped ranges, the pack): a name, a page-aligned start and a length.
#[derive(Clone, Debug)]
pub struct Region {
    pub name: String,
    pub ptr: usize,
    pub len: usize,
}

pub struct Meter {
    stop: Arc<AtomicBool>,
    state: Arc<Mutex<State>>,
    thread: Option<std::thread::JoinHandle<()>>,
    map: (usize, usize),
    regions: Vec<(Region, Option<u64>)>,
    t0: Instant,
}

impl Meter {
    pub fn start(map_ptr: *const u8, map_len: usize, abort_under: Option<i32>) -> Meter {
        Meter::with_regions_pidfile(map_ptr, map_len, Vec::new(), abort_under, None)
    }

    pub fn start_with_pidfile(map_ptr: *const u8, map_len: usize, abort_under: Option<i32>, pidfile: Option<std::path::PathBuf>) -> Meter {
        Meter::with_regions_pidfile(map_ptr, map_len, Vec::new(), abort_under, pidfile)
    }

    /// As `start`, also sampling the residency of `regions` (and recording it at the start).
    pub fn with_regions(map_ptr: *const u8, map_len: usize, regions: Vec<Region>, abort_under: Option<i32>) -> Meter {
        Meter::with_regions_pidfile(map_ptr, map_len, regions, abort_under, None)
    }

    fn with_regions_pidfile(
        map_ptr: *const u8,
        map_len: usize,
        regions: Vec<Region>,
        abort_under: Option<i32>,
        pidfile: Option<std::path::PathBuf>,
    ) -> Meter {
        let stop = Arc::new(AtomicBool::new(false));
        let state = Arc::new(Mutex::new(State { region_max: vec![0; regions.len()], ..Default::default() }));
        let (s2, st2) = (stop.clone(), state.clone());
        let addr = map_ptr as usize;
        let regions: Vec<(Region, Option<u64>)> = regions.into_iter().map(|r| {
            let at = resident_bytes(r.ptr as *const u8, r.len);
            (r, at)
        }).collect();
        let rs: Vec<(usize, usize)> = regions.iter().map(|(r, _)| (r.ptr, r.len)).collect();
        let thread = std::thread::spawn(move || {
            let mut i = 0u64;
            while !s2.load(Ordering::Relaxed) {
                let free = crate::sys::memory_free_percent();
                let res = if i % 4 == 0 { resident_bytes(addr as *const u8, map_len) } else { None };
                let rres: Vec<Option<u64>> = if i % 4 == 0 { rs.iter().map(|&(p, l)| resident_bytes(p as *const u8, l)).collect() } else { vec![] };
                {
                    let mut st = st2.lock().unwrap();
                    if let Some(f) = free {
                        st.lowest_free = Some(st.lowest_free.map_or(f, |l| l.min(f)));
                    }
                    if let Some(r) = res {
                        st.resident_max = st.resident_max.max(r);
                    }
                    for (j, r) in rres.iter().enumerate() {
                        if let Some(r) = r {
                            st.region_max[j] = st.region_max[j].max(*r);
                        }
                    }
                    st.samples += 1;
                }
                if let (Some(f), Some(lim)) = (free, abort_under) {
                    if f < lim {
                        eprintln!("inkpot: memory free {f} % < {lim} %: aborting (the memory rule)");
                        if let Some(p) = &pidfile {
                            let _ = std::fs::remove_file(p);
                        }
                        std::process::exit(3);
                    }
                }
                i += 1;
                std::thread::sleep(Duration::from_millis(500));
            }
        });
        Meter { stop, state, thread: Some(thread), map: (addr, map_len), regions, t0: Instant::now() }
    }

    /// Stop sampling and report the three numbers (plus context).
    pub fn finish(mut self) -> Value {
        self.stop.store(true, Ordering::Relaxed);
        if let Some(t) = self.thread.take() {
            let _ = t.join();
        }
        let res_end = resident_bytes(self.map.0 as *const u8, self.map.1);
        let st = self.state.lock().unwrap();
        let fp = crate::sys::footprint_self();
        let gib = |b: u64| (b as f64 / (1u64 << 30) as f64 * 1000.0).round() / 1000.0;
        let regions: Vec<Value> = self
            .regions
            .iter()
            .enumerate()
            .map(|(j, (r, at))| {
                let end = resident_bytes(r.ptr as *const u8, r.len);
                json!({"name": r.name, "bytes": r.len, "resident_bytes_start": at, "resident_bytes_end": end,
                       "resident_bytes_max_sampled": st.region_max[j].max(end.unwrap_or(0)), "resident_gib_end": end.map(gib)})
            })
            .collect();
        json!({
            "regions": regions,
            "phys_footprint_bytes": fp.map(|f| f.0),
            "phys_footprint_peak_bytes": fp.map(|f| f.1),
            "phys_footprint_peak_gib": fp.map(|f| gib(f.1)),
            "weights_mapped_bytes": self.map.1,
            "weights_resident_bytes_end": res_end,
            "weights_resident_gib_end": res_end.map(gib),
            "weights_resident_bytes_max_sampled": st.resident_max.max(res_end.unwrap_or(0)),
            "memory_free_pct_lowest": st.lowest_free,
            "memory_free_pct_end": crate::sys::memory_free_percent(),
            "samples": st.samples,
            "wall_s": self.t0.elapsed().as_secs_f64(),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn resident_bytes_of_a_touched_mapping() {
        let mut m = memmap2::MmapMut::map_anon(1 << 20).unwrap();
        for b in m.iter_mut().step_by(4096) {
            *b = 1;
        }
        let r = resident_bytes(m.as_ptr(), m.len()).unwrap();
        assert_eq!(r, 1 << 20);
    }

    #[test]
    fn resident_bytes_split_across_threads_counts_the_same() {
        // 512 MB of anonymous pages (the split starts at 65,536 pages), a known set of them touched.
        let page = unsafe { libc::sysconf(libc::_SC_PAGESIZE) } as usize;
        let mut m = memmap2::MmapMut::map_anon(512 << 20).unwrap();
        let touched: Vec<usize> = (0..m.len() / page).filter(|i| i % 7 == 0 || i % 1000 == 3).collect();
        for &i in &touched {
            m[i * page] = 1;
        }
        let r = resident_bytes(m.as_ptr(), m.len()).unwrap();
        assert_eq!(r, touched.len() as u64 * page as u64);
    }
}
