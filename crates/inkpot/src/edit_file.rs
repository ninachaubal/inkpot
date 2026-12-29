//! A1: `inkpot edit-file <model.safetensors> --edit <spec.json> --out <derived.safetensors>`: a derived model
//! file with an edit's expert gate-row deletions (`gate_delete`, reference/edit.rs) written in, so that `run` and
//! `serve` can read the edit by wrapping that file exactly as they wrap the original (the reference's private copy
//! of `w13` is 9.5 GB, which must never be made on the Mac). Platform-independent: on macOS the original is cloned
//! (`clonefile(2)`, APFS copy-on-write: only the pages written take space), on Linux copied.
//!
//! Gate deletions only. A replacement is refused: a derived file that changed a BF16 tensor would pass
//! `Pack::check_model` (size and header sha only) and be silently shadowed by the pack's copy, so replacements go
//! through `--edit`. A pass count is refused (no weight change).
//!
//! The steps: clone or copy to `<out>.partial`; per layer, `delete_gate_vec` over the ORIGINAL's read-only view,
//! and `pwrite` into the clone only the 16 KiB file pages whose bytes differ; `fsync`; reopen both read-only and
//! verify (the header bytes equal, every byte outside the edited `w13` data equal to the original, every edited
//! `w13` byte equal to `delete_gate_vec`'s output); rename to `<out>`; write `<out>.edit.json`. The original is
//! never opened for writing, and an `<out>` that exists (the model itself, by path or inode, or anything else) is
//! refused. Serve the result with `--ckpt` and `--pack` of the original (the default pack is looked for beside
//! the derived file).

use std::fs::{File, OpenOptions};
use std::os::unix::fs::{FileExt, MetadataExt, PermissionsExt};
use std::path::{Path, PathBuf};
use std::time::Instant;

use serde_json::{Value, json};

use crate::reference::config::TextConfig;
use crate::reference::edit::{Edit, delete_gate_vec};
use crate::reference::weights::Weights;
use crate::safetensors::SafeTensors;
use crate::wrap::PAGE;

pub struct Args {
    pub model: PathBuf,
    pub edit: PathBuf,
    pub out: PathBuf,
    /// The model's config.json (default: beside the model).
    pub config: Option<PathBuf>,
}

/// Bytes a verification read takes at a time.
const CHUNK: usize = 64 << 20;

fn io(p: &Path) -> impl Fn(std::io::Error) -> String + '_ {
    move |e| format!("{}: {e}", p.display())
}

/// The spec as edit-file takes it: gate deletions and nothing else.
pub fn load_gate_edit(spec: &Path) -> Result<Edit, String> {
    let e = Edit::load(spec)?;
    if !e.replace.is_empty() {
        return Err(format!(
            "edit-file {}: replacements are refused (the pack would shadow a changed BF16 tensor); give them to run/serve as --edit",
            spec.display()
        ));
    }
    if e.passes.is_some() || e.kind != "weight" {
        return Err(format!("edit-file {}: a pass count (passes, kind schedule) is not a weight edit", spec.display()));
    }
    if e.gate_delete.is_empty() {
        return Err(format!("edit-file {}: the spec has no gate_delete", spec.display()));
    }
    Ok(e)
}

/// `<path><suffix>`.
fn with_suffix(p: &Path, suffix: &str) -> PathBuf {
    let mut s = p.as_os_str().to_owned();
    s.push(suffix);
    PathBuf::from(s)
}

/// The edited layers' `w13` data: (absolute file offset, bytes, layer), in file order.
fn w13_ranges(st: &SafeTensors, e: &Edit, n_layers: usize) -> Result<Vec<(usize, usize, usize)>, String> {
    let mut v = Vec::new();
    for &l in e.gate_delete.keys() {
        if l >= n_layers {
            return Err(format!("edit-file: gate_delete layer {l} is not a layer"));
        }
        let name = format!("model.llm.layers.{l}.mlp.experts.w13_weight");
        let t = st.header.get(&name).ok_or(format!("edit-file: {name} is not in the model"))?;
        v.push((st.header.data_start as usize + t.begin as usize, t.nbytes() as usize, l));
    }
    v.sort();
    Ok(v)
}

#[cfg(target_os = "macos")]
fn clone_file(src: &Path, dst: &Path) -> Result<&'static str, String> {
    use std::os::unix::ffi::OsStrExt;
    let c = |p: &Path| std::ffi::CString::new(p.as_os_str().as_bytes()).map_err(|e| e.to_string());
    let (s, d) = (c(src)?, c(dst)?);
    // SAFETY: two NUL-terminated paths; clonefile creates `dst` (it fails if `dst` exists) and writes nothing else.
    if unsafe { libc::clonefile(s.as_ptr(), d.as_ptr(), 0) } != 0 {
        return Err(format!("clonefile {} → {}: {}", src.display(), dst.display(), std::io::Error::last_os_error()));
    }
    Ok("clonefile")
}

#[cfg(not(target_os = "macos"))]
fn clone_file(src: &Path, dst: &Path) -> Result<&'static str, String> {
    // create_new: never write over a file that appeared since the checks.
    let mut out = OpenOptions::new().write(true).create_new(true).open(dst).map_err(io(dst))?;
    let mut inp = File::open(src).map_err(io(src))?;
    std::io::copy(&mut inp, &mut out).map_err(io(dst))?;
    Ok("copy")
}

/// Reads through `f` do not fill the page cache (macOS `F_NOCACHE`; on Linux nothing: the original's cached pages
/// may be another process's working set, and `drop_cached` below only drops the derived file's).
fn no_cache(f: &File) {
    #[cfg(target_os = "macos")]
    {
        use std::os::unix::io::AsRawFd;
        // SAFETY: an open descriptor; F_NOCACHE changes caching only.
        unsafe { libc::fcntl(f.as_raw_fd(), libc::F_NOCACHE, 1) };
    }
    #[cfg(not(target_os = "macos"))]
    let _ = f;
}

fn drop_cached(f: &File, off: usize, len: usize) {
    #[cfg(target_os = "linux")]
    {
        use std::os::unix::io::AsRawFd;
        // SAFETY: an open descriptor; the advice changes caching only.
        unsafe { libc::posix_fadvise(f.as_raw_fd(), off as libc::off_t, len as libc::off_t, libc::POSIX_FADV_DONTNEED) };
    }
    #[cfg(not(target_os = "linux"))]
    let _ = (f, off, len);
}

/// Compare [from, to) of the two files; the first differing offset, if any.
fn compare_span(a: &File, b: &File, from: usize, to: usize, ba: &mut [u8], bb: &mut [u8], pa: &Path, pb: &Path) -> Result<Option<usize>, String> {
    let mut o = from;
    while o < to {
        let n = CHUNK.min(to - o);
        a.read_exact_at(&mut ba[..n], o as u64).map_err(io(pa))?;
        b.read_exact_at(&mut bb[..n], o as u64).map_err(io(pb))?;
        drop_cached(b, o, n);
        if ba[..n] != bb[..n] {
            return Ok(Some(o + ba[..n].iter().zip(&bb[..n]).position(|(x, y)| x != y).unwrap()));
        }
        o += n;
    }
    Ok(None)
}

/// Verify a derived file against its original and the edit: the same size; the header bytes [0, data_start)
/// equal; every byte outside the edited layers' `w13` data equal to the original; every byte inside equal to
/// `delete_gate_vec` of the original's. Reads both files once (a deletion is computed again per layer).
pub fn verify(model: &Path, derived: &Path, cfg: TextConfig, e: &Edit) -> Result<Value, String> {
    let st = SafeTensors::open(model).map_err(|x| format!("{}: {x}", model.display()))?;
    let w = Weights::new(&st, cfg)?;
    let ranges = w13_ranges(&st, e, w.layers.len())?;
    let (a, b) = (File::open(model).map_err(io(model))?, File::open(derived).map_err(io(derived))?);
    no_cache(&a);
    no_cache(&b);
    let (la, lb) = (a.metadata().map_err(io(model))?.len(), b.metadata().map_err(io(derived))?.len());
    if la != lb {
        return Err(format!("verify: {} is {lb} bytes, the original {la}", derived.display()));
    }
    let (mut ba, mut bb) = (vec![0u8; CHUNK], vec![0u8; CHUNK]);
    let ds = st.header.data_start as usize;
    if let Some(o) = compare_span(&a, &b, 0, ds, &mut ba, &mut bb, model, derived)? {
        return Err(format!("verify: the header differs at byte {o}"));
    }
    let mut at = ds;
    let (mut outside, mut inside, mut changed) = (ds, 0usize, 0usize);
    for &(off, len, l) in &ranges {
        if let Some(o) = compare_span(&a, &b, at, off, &mut ba, &mut bb, model, derived)? {
            return Err(format!("verify: byte {o}, outside the edited w13 data, differs from the original"));
        }
        outside += off - at;
        let w13 = &w.layers[l].w13;
        let (want, _) = delete_gate_vec(w13, w.cfg.n_experts, &e.gate_delete[&l])?;
        let mut o = 0;
        while o < len {
            let n = CHUNK.min(len - o);
            b.read_exact_at(&mut bb[..n], (off + o) as u64).map_err(io(derived))?;
            drop_cached(&b, off + o, n);
            if bb[..n] != want[o..o + n] {
                let i = o + bb[..n].iter().zip(&want[o..o + n]).position(|(x, y)| x != y).unwrap();
                return Err(format!("verify: layer {l}'s w13 byte {i} (file byte {}) is not the deletion's", off + i));
            }
            o += n;
        }
        changed += want.iter().zip(w13.data).filter(|(x, y)| x != y).count();
        inside += len;
        at = off + len;
    }
    if let Some(o) = compare_span(&a, &b, at, la as usize, &mut ba, &mut bb, model, derived)? {
        return Err(format!("verify: byte {o}, outside the edited w13 data, differs from the original"));
    }
    outside += la as usize - at;
    Ok(json!({"header_bytes_equal": ds, "outside_bytes_equal": outside, "w13_bytes_checked": inside, "w13_bytes_changed": changed}))
}

pub fn run(a: &Args) -> Result<bool, String> {
    let t0 = Instant::now();
    let e = load_gate_edit(&a.edit)?;
    let mm = std::fs::metadata(&a.model).map_err(io(&a.model))?;
    let tmp = with_suffix(&a.out, ".partial");
    let rec_path = with_suffix(&a.out, ".edit.json");
    for p in [&a.out, &tmp, &rec_path] {
        if let Ok(m) = std::fs::metadata(p) {
            if (m.dev(), m.ino()) == (mm.dev(), mm.ino()) {
                return Err(format!("edit-file: {} is the model itself", p.display()));
            }
            return Err(format!("edit-file: {} exists; edit-file writes no existing file", p.display()));
        }
    }
    let cfg_path = a.config.clone().unwrap_or_else(|| a.model.parent().unwrap_or(Path::new(".")).join("config.json"));
    let cfg = TextConfig::load(&cfg_path)?;
    let st = SafeTensors::open(&a.model).map_err(|x| format!("{}: {x}", a.model.display()))?;
    let w = Weights::new(&st, cfg.clone())?;
    let ranges = w13_ranges(&st, &e, w.layers.len())?;
    let spec_sha256 = crate::pack::sha256::digest(&std::fs::read(&a.edit).map_err(io(&a.edit))?);

    let how = clone_file(&a.model, &tmp)?;
    let t_clone = t0.elapsed().as_secs_f64();
    let result = (|| -> Result<Value, String> {
        // The clone is ours: owner-writable whatever the original's mode, and never the original's inode.
        std::fs::set_permissions(&tmp, std::fs::Permissions::from_mode(0o644)).map_err(io(&tmp))?;
        let f = OpenOptions::new().write(true).open(&tmp).map_err(io(&tmp))?;
        let fm = f.metadata().map_err(io(&tmp))?;
        if (fm.dev(), fm.ino()) == (mm.dev(), mm.ino()) || fm.len() != mm.len() {
            return Err(format!("edit-file: {} is not a separate copy of the model", tmp.display()));
        }
        let mut layers = Vec::new();
        let (mut pages, mut written) = (0usize, 0usize);
        for &(off, len, l) in &ranges {
            let w13 = &w.layers[l].w13;
            if w13.data.len() != len {
                return Err(format!("edit-file: layer {l}'s w13 view is {} bytes, the header says {len}", w13.data.len()));
            }
            let (new, mut log) = delete_gate_vec(w13, cfg.n_experts, &e.gate_delete[&l])?;
            let mut lp = 0usize;
            let mut p = off / PAGE * PAGE;
            while p < off + len {
                let (s, t) = (p.max(off) - off, (p + PAGE).min(off + len) - off);
                if new[s..t] != w13.data[s..t] {
                    f.write_all_at(&new[s..t], (off + s) as u64).map_err(io(&tmp))?;
                    lp += 1;
                    written += t - s;
                }
                p += PAGE;
            }
            pages += lp;
            let mask = &e.gate_delete[&l];
            log["layer"] = json!(l);
            log["pages_written"] = json!(lp);
            log["w13_offset"] = json!(off);
            log["w13_bytes"] = json!(len);
            log["mask_sha256"] = json!(crate::pack::sha256::digest(&std::fs::read(mask).map_err(io(mask))?));
            println!(
                "edit-file: layer {l} ({}): {} bits set, {} codes already zero, {} bytes changed, {lp} pages written",
                log["format"].as_str().unwrap_or(""),
                log["bits_set"],
                log["already_zero"],
                log["bytes_changed"]
            );
            layers.push(log);
        }
        f.sync_all().map_err(io(&tmp))?;
        drop(f);
        let t_write = t0.elapsed().as_secs_f64();
        let v = verify(&a.model, &tmp, cfg.clone(), &e)?;
        let t_verify = t0.elapsed().as_secs_f64();
        let sum = |k: &str| layers.iter().map(|x| x[k].as_u64().unwrap_or(0)).sum::<u64>();
        if v["w13_bytes_changed"].as_u64() != Some(sum("bytes_changed")) {
            return Err(format!("edit-file: verification counts {} changed bytes, the deletion {}", v["w13_bytes_changed"], sum("bytes_changed")));
        }
        Ok(json!({
            "model": a.model.display().to_string(), "out": a.out.display().to_string(), "spec": a.edit.display().to_string(),
            "spec_sha256": spec_sha256, "label": e.label, "clone": how,
            "model_bytes": mm.len(), "out_bytes": std::fs::metadata(&tmp).map_err(io(&tmp))?.len(),
            "bits_set": sum("bits_set"), "already_zero": sum("already_zero"), "bytes_changed": sum("bytes_changed"),
            "pages_written": pages, "page_bytes": PAGE, "bytes_written": written, "layers": layers, "verify": v,
            "seconds": {"clone": t_clone, "write": t_write - t_clone, "verify": t_verify - t_write},
        }))
    })();
    let rec = match result {
        Ok(r) => r,
        Err(x) => {
            // Our own partial clone only (created above by clone_file).
            let _ = std::fs::remove_file(&tmp);
            return Err(x);
        }
    };
    std::fs::set_permissions(&tmp, std::fs::Permissions::from_mode(0o444)).map_err(io(&tmp))?;
    std::fs::rename(&tmp, &a.out).map_err(io(&a.out))?;
    std::fs::write(&rec_path, serde_json::to_string_pretty(&rec).unwrap()).map_err(io(&rec_path))?;
    println!(
        "edit-file: {} → {} ({}): {} bits set, {} bytes changed in {} pages ({} B written); verified ({} B outside w13 equal, {} B of w13 checked); {:.1} s; {}",
        a.model.display(),
        a.out.display(),
        rec["clone"].as_str().unwrap_or(""),
        rec["bits_set"],
        rec["bytes_changed"],
        rec["pages_written"],
        rec["bytes_written"],
        rec["verify"]["outside_bytes_equal"],
        rec["verify"]["w13_bytes_checked"],
        t0.elapsed().as_secs_f64(),
        rec_path.display()
    );
    Ok(true)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::reference::forward::tests::{TINY, tiny_model};

    struct Fixture {
        dir: PathBuf,
        model: PathBuf,
        image: Vec<u8>,
    }

    impl Drop for Fixture {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.dir);
        }
    }

    fn fixture(tag: &str) -> Fixture {
        let dir = std::env::temp_dir().join(format!("inkpot-editfile-{tag}-{}-{:?}", std::process::id(), std::thread::current().id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(dir.join("gate")).unwrap();
        let image = tiny_model();
        let model = dir.join("tiny.safetensors");
        std::fs::write(&model, &image).unwrap();
        std::fs::write(dir.join("config.json"), TINY).unwrap();
        Fixture { dir, model, image }
    }

    /// Masks for layers 0 (NVFP4) and 6 (MXFP8): bit i set when `pick(layer, i)`; the spec beside them.
    fn masks(fx: &Fixture, pick: impl Fn(usize, usize) -> bool, extra: &str) -> PathBuf {
        let cfg = TextConfig::from_json(TINY).unwrap();
        let n = cfg.n_experts * cfg.intermediate * cfg.hidden;
        for l in [0usize, 6] {
            let mut m = vec![0u8; n.div_ceil(8)];
            for i in (0..n).filter(|&i| pick(l, i)) {
                m[i / 8] |= 1 << (i % 8);
            }
            std::fs::write(fx.dir.join(format!("gate/L{l}.bits")), m).unwrap();
        }
        let spec = fx.dir.join("spec.json");
        std::fs::write(&spec, format!(r#"{{"label": "test", "gate_delete": {{"dir": "gate", "layers": [0, 6]}}{extra}}}"#)).unwrap();
        spec
    }

    fn args(fx: &Fixture, spec: &Path, out: &str) -> Args {
        Args { model: fx.model.clone(), edit: spec.to_path_buf(), out: fx.dir.join(out), config: None }
    }

    /// The deletion written by hand from the masks (the module table of reference/edit.rs): bit i of layer l is
    /// expert e = i / (inter·cols), gate row j, column c → w13 row e·2·inter + 2j; NVFP4 clears that nibble,
    /// MXFP8 that byte.
    fn by_hand(fx: &Fixture) -> Vec<u8> {
        let cfg = TextConfig::from_json(TINY).unwrap();
        let st = SafeTensors::open(&fx.model).unwrap();
        let mut img = fx.image.clone();
        let (inter, cols) = (cfg.intermediate, cfg.hidden);
        for l in [0usize, 6] {
            let t = st.header.get(&format!("model.llm.layers.{l}.mlp.experts.w13_weight")).unwrap();
            let base = st.header.data_start as usize + t.begin as usize;
            let m = std::fs::read(fx.dir.join(format!("gate/L{l}.bits"))).unwrap();
            for i in 0..cfg.n_experts * inter * cols {
                if m[i / 8] >> (i % 8) & 1 == 0 {
                    continue;
                }
                let (row, c) = (i / cols, i % cols);
                let r = (row / inter) * 2 * inter + 2 * (row % inter);
                if l < 6 {
                    let b = &mut img[base + r * cols / 2 + c / 2];
                    *b &= if c % 2 == 0 { 0xF0 } else { 0x0F };
                } else {
                    img[base + r * cols + c] = 0;
                }
            }
        }
        img
    }

    /// A1: edit-file on the tiny model: only the masked codes change (the derived file equals the deletion written
    /// by hand, byte for byte, and every other byte is the original's); the record counts them; the original is
    /// untouched; the verification catches a flipped byte outside `w13`, inside it, and in the header.
    #[test]
    fn edit_file_changes_only_the_masked_codes_and_verifies() {
        let fx = fixture("mask");
        let spec = masks(&fx, |l, i| (i * 7 + l) % 97 == 0 || i == 1, "");
        let a = args(&fx, &spec, "derived.safetensors");
        assert!(run(&a).unwrap());
        let got = std::fs::read(&a.out).unwrap();
        let want = by_hand(&fx);
        assert_eq!(std::fs::read(&fx.model).unwrap(), fx.image, "the original is untouched");
        assert_ne!(want, fx.image);
        assert!(got == want, "the derived file is the deletion by hand");
        let rec: Value = serde_json::from_str(&std::fs::read_to_string(with_suffix(&a.out, ".edit.json")).unwrap()).unwrap();
        let diff = got.iter().zip(&fx.image).filter(|(x, y)| x != y).count() as u64;
        assert_eq!(rec["bytes_changed"].as_u64(), Some(diff));
        assert!(rec["pages_written"].as_u64().unwrap() >= 1);
        assert_eq!(rec["verify"]["w13_bytes_changed"].as_u64(), Some(diff));
        assert_eq!(rec["model_bytes"], rec["out_bytes"]);
        assert!(!with_suffix(&a.out, ".partial").exists());
        // Flipped bytes: in an embedding row (outside w13), in an edited w13, in the header.
        let st = SafeTensors::open(&fx.model).unwrap();
        let ds = st.header.data_start as usize;
        let at = |n: &str| ds + st.header.get(n).unwrap().begin as usize + 5;
        let cfg = TextConfig::from_json(TINY).unwrap();
        let e = load_gate_edit(&spec).unwrap();
        for (o, what) in [(at("model.llm.embed.weight"), "outside"), (at("model.llm.layers.6.mlp.experts.w13_weight"), "not the deletion's"), (20, "header")] {
            let mut bad = got.clone();
            bad[o] ^= 0x10;
            let p = fx.dir.join("bad.safetensors");
            std::fs::write(&p, &bad).unwrap();
            let err = verify(&fx.model, &p, cfg.clone(), &e).err().unwrap_or_default();
            assert!(err.contains(what), "a flipped byte at {o}: {err:?}");
        }
        verify(&fx.model, &a.out, cfg, &e).unwrap();
    }

    /// All-zero masks: the derived file is byte-identical to the original, with 0 pages written.
    #[test]
    fn edit_file_with_empty_masks_is_the_original() {
        let fx = fixture("noop");
        let spec = masks(&fx, |_, _| false, "");
        let a = args(&fx, &spec, "derived.safetensors");
        assert!(run(&a).unwrap());
        assert!(std::fs::read(&a.out).unwrap() == fx.image);
        let rec: Value = serde_json::from_str(&std::fs::read_to_string(with_suffix(&a.out, ".edit.json")).unwrap()).unwrap();
        assert_eq!((rec["pages_written"].as_u64(), rec["bytes_changed"].as_u64(), rec["bits_set"].as_u64()), (Some(0), Some(0), Some(0)));
    }

    /// Refused: a replacement or a pass count in the spec, the model itself as --out, an --out that exists.
    #[test]
    fn edit_file_refuses_replacements_and_existing_outputs() {
        let fx = fixture("refuse");
        let spec = masks(&fx, |_, i| i == 3, r#", "passes": 2"#);
        assert!(run(&args(&fx, &spec, "d1.safetensors")).err().unwrap().contains("pass count"));
        // A replacement file (any safetensors) named by the spec.
        std::fs::copy(&fx.model, fx.dir.join("r.safetensors")).unwrap();
        let spec = masks(&fx, |_, i| i == 3, r#", "replace": ["r.safetensors"]"#);
        assert!(run(&args(&fx, &spec, "d2.safetensors")).err().unwrap().contains("replacements are refused"));
        let spec = masks(&fx, |_, i| i == 3, "");
        assert!(run(&args(&fx, &spec, "tiny.safetensors")).err().unwrap().contains("the model itself"));
        std::fs::hard_link(&fx.model, fx.dir.join("link.safetensors")).unwrap();
        assert!(run(&args(&fx, &spec, "link.safetensors")).err().unwrap().contains("the model itself"));
        std::fs::write(fx.dir.join("there.safetensors"), b"x").unwrap();
        assert!(run(&args(&fx, &spec, "there.safetensors")).err().unwrap().contains("exists"));
        assert_eq!(std::fs::read(&fx.model).unwrap(), fx.image);
    }
}
