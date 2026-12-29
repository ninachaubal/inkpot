//! `inkpot inspect <file.safetensors>`: the tensor table and the byte budget of one token.

use std::fmt::Write as _;
use std::path::{Path, PathBuf};

use serde_json::{Value, json};

use crate::inkling::{Budget, Config, ShowUnits, commas};
use crate::safetensors::SafeTensors;

pub struct Args {
    pub file: PathBuf,
    pub config: Option<PathBuf>,
    pub tensors: bool,
    pub json: Option<PathBuf>,
    pub expect_disk: Option<u64>,
    pub expect_read: Option<u64>,
    /// M3: the budget with this pack (`inkpot pack`).
    pub pack: Option<PathBuf>,
}

/// M3: the bytes with a pack. Each coded tensor is read in the same share as its BF16 form (the
/// whole matrix per visit; one row of the embedding), so its read scales by payload / BF16 bytes;
/// the pack's raw copies read as stored. On disk: the model file and the pack. Wired while the GPU
/// runs: the model's wrapped ranges (no BF16 page) and the pack's data region.
fn pack_section(o: &mut String, st: &SafeTensors, b: &Budget, pack: &Path) -> Result<Value, String> {
    let pk = crate::pack::Pack::open(pack)?;
    pk.check_model(st)?;
    let den = b.den() as f64;
    let mut read = 0f64;
    let mut by_role: std::collections::BTreeMap<&'static str, (f64, f64)> = Default::default();
    for (t, c) in &b.tensors {
        let units = (c.units_per_visit * c.visits as u128) as f64 / den;
        let with = match pk.get(&t.name).filter(|e| e.coded) {
            Some(e) => units * e.payload as f64 / t.nbytes() as f64,
            None => units,
        };
        read += with;
        let r = by_role.entry(c.role.name()).or_default();
        r.0 += units;
        r.1 += with;
    }
    let before = b.read_total.0 as f64 / den;
    let wrapped: usize = crate::wrap::unpacked_ranges(st).iter().map(|r| r.1).sum();
    let pack_data = pk.data_len;
    let disk = std::fs::metadata(pack).map_err(|e| e.to_string())?.len();
    writeln!(o, "\nwith the pack {} ({} B on disk; {} tensors, {} coded at {:.3} bits per weight)", pack.display(), commas(disk as u128), pk.entries.len(),
        pk.entries.iter().filter(|e| e.coded).count(), 8.0 * pk.coded_payload() as f64 / pk.entries.iter().filter(|e| e.coded).map(|e| e.layout.unwrap().rows * e.layout.unwrap().cols).sum::<usize>() as f64).unwrap();
    writeln!(o, "| role | read per token | with the pack |\n|---|---:|---:|").unwrap();
    let mut roles: Vec<_> = by_role.iter().filter(|r| r.1.0 > 0.0).collect();
    roles.sort_by(|x, y| y.1.0.total_cmp(&x.1.0));
    for (r, (a, w)) in &roles {
        writeln!(o, "| {r} | {} | {} |", commas(a.round() as u128), commas(w.round() as u128)).unwrap();
    }
    writeln!(o, "| **total** | **{}** | **{}** |", commas(before.round() as u128), commas(read.round() as u128)).unwrap();
    writeln!(o, "bytes one token reads with the pack: {} B ({:.1} % fewer); roofline at 160.5 GB/s: {:.2} tok/s (as released: {:.2})",
        commas(read.round() as u128), 100.0 * (1.0 - read / before), 160.5e9 / read, 160.5e9 / before).unwrap();
    writeln!(o, "wrapped for the GPU (resident and wired while it runs): the model file's {} B (no BF16 page) + the pack's {} B = {:.3} GiB (without the pack: the text tensors' {:.3} GiB)",
        commas(wrapped as u128), commas(pack_data as u128), (wrapped + pack_data) as f64 / (1u64 << 30) as f64,
        crate::wrap::text_ranges(st)?.iter().map(|r| r.1).sum::<usize>() as f64 / (1u64 << 30) as f64).unwrap();
    Ok(json!({"pack": pack.display().to_string(), "pack_bytes": disk, "read_per_token": read, "read_per_token_without": before,
        "roofline_tok_s": 160.5e9 / read, "wrapped_model_bytes": wrapped, "wrapped_pack_bytes": pack_data,
        "by_role": by_role.iter().map(|(r, (a, w))| (r.to_string(), json!({"without": a, "with": w}))).collect::<serde_json::Map<_, _>>()}))
}

fn pct(part: u128, whole: u128) -> String {
    format!("{:5.1} %", 100.0 * part as f64 / whole.max(1) as f64)
}

pub fn run(a: &Args) -> Result<bool, String> {
    let st = SafeTensors::open(&a.file).map_err(|e| e.to_string())?;
    let h = &st.header;
    let cfg_path = a.config.clone().or_else(|| {
        let p = a.file.parent().unwrap_or(Path::new(".")).join("config.json");
        p.exists().then_some(p)
    });
    let (cfg, cfg_from) = match &cfg_path {
        Some(p) => (Config::load(p)?, p.display().to_string()),
        None => (Config::inkling2_mini(), "built-in Inkling 2 Mini defaults (no config.json found)".into()),
    };
    let b = Budget::compute(&cfg, h);
    let den = b.den();

    let mut o = String::new();
    writeln!(o, "file    {}", a.file.display()).unwrap();
    writeln!(
        o,
        "        {} B = 8 (length field) + {} (header JSON) + {} (data)",
        commas(st.file_len() as u128),
        commas(h.json_len as u128),
        commas(h.data_len as u128)
    )
    .unwrap();
    let meta: Vec<String> = h.metadata.iter().map(|(k, v)| format!("{k}={v}")).collect();
    writeln!(o, "        {} tensors, contiguous, no holes; metadata: {}", commas(h.tensors.len() as u128), meta.join(" ")).unwrap();
    writeln!(o, "config  {cfg_from}").unwrap();
    writeln!(
        o,
        "        {} layers, core {}..{} × {} passes = {} layer visits; top-{} of {} experts; vocab {}",
        cfg.n_layers,
        cfg.core_start,
        cfg.core_end,
        cfg.num_passes,
        cfg.visits_total(),
        cfg.top_k,
        cfg.n_experts,
        commas(cfg.vocab as u128)
    )
    .unwrap();

    if a.tensors {
        writeln!(o, "\n# tensor table: name, dtype, shape, file byte range [begin, end), role, visits/token").unwrap();
        for (t, c) in &b.tensors {
            let shape: Vec<String> = t.shape.iter().map(u64::to_string).collect();
            writeln!(
                o,
                "{}\t{}\t[{}]\t{}\t{}\t{}\t{}",
                t.name,
                t.dtype,
                shape.join(","),
                h.data_start + t.begin,
                h.data_start + t.end,
                c.role.name(),
                c.visits
            )
            .unwrap();
        }
    }

    writeln!(o, "\n(a) bytes on disk by role × dtype, and (b) bytes read per token").unwrap();
    writeln!(o, "| role | part | dtype | tensors | bytes on disk | read per token |").unwrap();
    writeln!(o, "|---|---|---|---:|---:|---:|").unwrap();
    let mut rows: Vec<_> = b.rows.iter().collect();
    rows.sort_by(|x, y| y.1.disk.cmp(&x.1.disk));
    for ((role, part, dtype), row) in &rows {
        writeln!(
            o,
            "| {} | {} | {} | {} | {} | {} |",
            role.name(),
            part.name(),
            dtype,
            row.tensors,
            commas(row.disk as u128),
            ShowUnits(row.read, den)
        )
        .unwrap();
    }
    writeln!(
        o,
        "| **total** | | | {} | **{}** | **{}** |",
        commas(h.tensors.len() as u128),
        commas(b.disk_total as u128),
        ShowUnits(b.read_total, den)
    )
    .unwrap();

    writeln!(o, "\nbytes one token reads, by storage class").unwrap();
    for (class, u) in &b.by_class {
        writeln!(o, "  {:26} {:>16}  {}", class.name(), ShowUnits(*u, den).to_string(), pct(u.0, b.read_total.0)).unwrap();
    }
    writeln!(o, "by role").unwrap();
    let mut roles: Vec<_> = b.by_role.iter().filter(|(_, u)| u.0 > 0).collect();
    roles.sort_by(|x, y| y.1.0.cmp(&x.1.0));
    for (role, u) in roles {
        writeln!(o, "  {:32} {:>16}  {}", role.name(), ShowUnits(*u, den).to_string(), pct(u.0, b.read_total.0)).unwrap();
    }
    let read = b.read_total.0 as f64 / den as f64;
    let packed = b.packed_what_if();
    writeln!(
        o,
        "what-if (arithmetic, DESIGN.md): BF16 at 12 bits + MXFP8 values at 7.2 bits → {} B a token ({:.1} % fewer, ceiling ×{:.3})",
        commas(packed.round() as u128),
        100.0 * (1.0 - packed / read),
        read / packed
    )
    .unwrap();

    let mut ok = true;
    if st.file_len() != 8 + h.json_len + b.disk_total {
        ok = false;
        writeln!(o, "CHECK FAILED: file length != 8 + header + sum of tensor bytes").unwrap();
    }
    for w in &b.warnings {
        writeln!(o, "WARNING: {w}").unwrap();
    }
    let (read_whole, read_rem) = b.read_total.bytes(den);
    for (what, want, got, exact) in [
        ("bytes on disk", a.expect_disk, b.disk_total as u128, true),
        ("bytes per token", a.expect_read, read_whole, read_rem == 0),
    ] {
        if let Some(want) = want {
            let pass = got == want as u128 && exact;
            ok &= pass;
            writeln!(
                o,
                "check   {what}: got {}{}, expected {} → {}",
                commas(got),
                if exact { "" } else { " (not a whole number)" },
                commas(want as u128),
                if pass { "OK" } else { "MISMATCH" }
            )
            .unwrap();
        }
    }
    let pack_json = match &a.pack {
        Some(p) => Some(pack_section(&mut o, &st, &b, p)?),
        None => None,
    };
    print!("{o}");

    if let Some(p) = &a.json {
        let rows: Vec<_> = b
            .rows
            .iter()
            .map(|((r, p, d), row)| {
                json!({"role": r.name(), "part": p.name(), "dtype": d.name(), "tensors": row.tensors,
                       "disk": row.disk, "read_per_token": row.read.0 as f64 / den as f64})
            })
            .collect();
        let classes: serde_json::Map<_, _> =
            b.by_class.iter().map(|(c, u)| (c.name().to_string(), json!(u.0 as f64 / den as f64))).collect();
        let doc = json!({
            "file": a.file.display().to_string(), "file_len": st.file_len(), "header_json_len": h.json_len,
            "tensors": h.tensors.len(), "config": cfg_from, "visits_per_token": cfg.visits_total(),
            "disk_total": b.disk_total, "read_per_token": read, "read_per_token_packed_what_if": packed,
            "rows": rows, "read_by_class": classes, "warnings": b.warnings, "with_pack": pack_json,
        });
        std::fs::write(p, serde_json::to_string_pretty(&doc).unwrap() + "\n").map_err(|e| format!("{}: {e}", p.display()))?;
    }
    Ok(ok)
}
