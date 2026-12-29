//! `inkpot run`: the forward pass on the GPU. Token ids in, logits and greedy ids out, with the
//! brief's checks: kernel by kernel against the CPU reference (`--check-kernels`), the stream after
//! each visit against the reference's (`--stream-at`, `--compare-stream`), teacher-forced argmax
//! over an oracle record, greedy decoding, expert routes dumped and forced (`crate::routes`), and a
//! profile of a decode token by kernel group (`--profile N`).

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::time::Instant;

use serde_json::{Value, json};

use super::check::{check_token, diff};
use super::engine::{Engine, Group, Session, StepStats};
use super::prefill::{PfStats, Prefill};
use crate::meter::Meter;
use crate::npy;
use crate::reference::cmd::{ids_of, load_json, probe_json, top2};
use crate::reference::config::TextConfig;
use crate::reference::forward::{Probe, Reference};
use crate::reference::ops::sigmoid;
use crate::reference::weights::Weights;
use crate::routes::Routes;
use crate::safetensors::SafeTensors;

/// INKPOT_KV_ROUND's modes, by Engine::kv_round.
const KV_ROUND: [&str; 3] = ["f32", "half", "bf16"];

/// Reference 32 GiB Apple Silicon Mac measured memory bandwidth ceiling (GB/s).
const WALL_GBPS: f64 = 160.5;

pub struct Args {
    pub model: PathBuf,
    pub config: Option<PathBuf>,
    /// Reference prompt records (`<id>.json`), run one after another in this process.
    pub prompts: Vec<PathBuf>,
    pub ids: Option<Vec<u32>>,
    pub threads: usize,
    pub generate: Option<usize>,
    pub teacher_forced: bool,
    pub stream_at: Option<usize>,
    /// The oracle's activations (as `inkpot ref --activations`).
    pub activations: Option<PathBuf>,
    /// A directory with `inkpot ref --stream-at P --out-dir` dumps (`<id>.stream.p<P>.npy`, …).
    pub compare_stream: Option<PathBuf>,
    pub logits_at: Vec<usize>,
    pub dump_routes: Option<String>,
    /// T1: a directory for `<id>.dist` (gpu/dist.rs): the top-64 distribution at every scored position.
    pub dump_dist: Option<PathBuf>,
    pub load_routes: Option<String>,
    pub routes_at: Vec<usize>,
    pub check_kernels: bool,
    pub check_at: Option<usize>,
    pub profile: Option<usize>,
    /// Output path; `{id}` is replaced by the prompt's id.
    pub json: Option<String>,
    pub out_dir: Option<PathBuf>,
    pub abort_under: Option<i32>,
    /// Prefill in chunks through each visit (the default) or as decode steps (M1b).
    pub prefill: PrefillMode,
    pub chunk: usize,
    /// Rows of a chunk the head can run on.
    pub head_rows: usize,
    /// Profile the prefill chunks by kernel group.
    pub pf_profile: bool,
    /// The exactness check: the prompt by decode steps, then batched in each of these chunk sizes;
    /// logits, KV, convolution state and routes compared.
    pub compare_prefill: Vec<usize>,
    /// What the KV cache stores (`--kv f32|half`).
    pub kv: crate::gpu::engine::KvFormat,
    /// M3: the BF16 tensors from this pack (`--pack`).
    pub pack: Option<PathBuf>,
    /// M3: drop the page cache's copies of the model's BF16 region before the run (`--evict-bf16`),
    /// so the meter shows whether the run reads it.
    pub evict_bf16: bool,
    /// A1: replacement tensors from this spec (`--edit`, gpu/edit.rs).
    pub edit: Option<PathBuf>,
    /// P1: low-rank character cartridge (`--cartridge`) and live knob overrides (`--knob k=v`).
    pub cartridge: Option<PathBuf>,
    pub knobs: Vec<String>,
    /// S1a: `--generate` through the verify (`--spec`, spec/run.rs); off by default.
    pub spec: Option<crate::spec::run::SpecArgs>,
    /// S1a: record every generated position's top-2 in `generate.top2` (`--gen-top2`, the plain arm of the proofs).
    pub gen_top2: bool,
    /// S1a: the session's state at the end of the run, digested, to this path (`--state-digest`, `{id}`).
    pub state_digest: Option<String>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PrefillMode {
    Batched,
    Decode,
}

fn median(xs: &[f64]) -> f64 {
    let mut v = xs.to_vec();
    v.sort_by(f64::total_cmp);
    if v.is_empty() {
        return f64::NAN;
    }
    let n = v.len();
    if n % 2 == 1 { v[n / 2] } else { 0.5 * (v[n / 2 - 1] + v[n / 2]) }
}

fn fill(t: &str, id: &str) -> PathBuf {
    PathBuf::from(t.replace("{id}", id))
}

fn write_json(p: &Path, v: &Value) -> Result<(), String> {
    if let Some(dir) = p.parent() {
        std::fs::create_dir_all(dir).map_err(|e| format!("{}: {e}", dir.display()))?;
    }
    std::fs::write(p, serde_json::to_string_pretty(v).unwrap()).map_err(|e| format!("{}: {e}", p.display()))
}

/// The probe of `Reference::forward`, made from the GPU's arena after the token at `pos`, so the
/// reference's `probe_json` compares it against the oracle the same way.
fn gpu_probe(eng: &Engine, rw: &Weights) -> Probe {
    let c = &eng.cfg;
    let d = c.hidden;
    let pl = &eng.plan;
    let rd = |o: u32| eng.read(o, d).to_vec();
    let mut p = Probe {
        index: 0,
        embed: rd(pl.emb),
        stream: vec![],
        visits: vec![],
        routes: vec![],
        attn_out: vec![],
        moe_in: vec![],
        moe_out: vec![],
        final_hidden: rd(pl.head.y),
    };
    for vs in &pl.visits {
        p.stream.push(rd(vs.out));
        p.attn_out.push(rd(vs.o));
        p.moe_in.push(rd(vs.x));
        p.moe_out.push(rd(vs.moe));
        p.visits.push((vs.layer, vs.pass, vs.blocks_after.len(), vs.msgs.is_some()));
        let bias = &rw.layers[vs.layer].router_bias;
        let lg = eng.read(vs.logits, c.n_experts);
        let mut r: Vec<(usize, f32, f32)> = lg.iter().enumerate().map(|(e, &x)| (e, sigmoid(x) + bias[e], sigmoid(x))).collect();
        r.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
        r.truncate(10);
        p.routes.push(r);
    }
    p
}

struct Job {
    id: String,
    prompt: Vec<u32>,
    oracle_gen: Option<Vec<u32>>,
    oracle: Option<Value>,
    odir: PathBuf,
}

fn group_json(m: &BTreeMap<Group, f64>) -> Value {
    Value::Object(m.iter().map(|(g, v)| (g.name().to_string(), json!(v))).collect())
}

/// The meter's regions: the model's wrapped ranges, its BF16-only pages, and the pack.
pub fn meter_regions(st: &SafeTensors, eng: &Engine) -> Vec<crate::meter::Region> {
    let base = st.map.as_ptr() as usize;
    let mut v: Vec<crate::meter::Region> =
        eng.w.ranges.iter().enumerate().map(|(i, r)| crate::meter::Region { name: format!("model wrapped range {i}"), ptr: base + r.0, len: r.1.min(st.map.len() - r.0) }).collect();
    if let Some((b, e)) = crate::pack::bf16_region(st) {
        v.push(crate::meter::Region { name: "model BF16 text region".into(), ptr: base + b, len: e - b });
    }
    if let Some(p) = eng.pack {
        v.push(crate::meter::Region { name: "pack".into(), ptr: p.map.as_ptr() as usize, len: p.map.len() });
    }
    v
}

pub fn run(a: &Args) -> Result<bool, String> {
    crate::cartridge::validate_run_cartridge_flags(
        a.cartridge.is_some() || !a.knobs.is_empty(),
        a.spec.is_some(),
        a.spec.as_ref().is_some_and(|sp| sp.cost.is_some()),
        !a.compare_prefill.is_empty(),
        a.check_kernels,
    )?;
    rayon::ThreadPoolBuilder::new().num_threads(a.threads).build_global().map_err(|e| e.to_string())?;
    let t_load = Instant::now();
    let st = SafeTensors::open(&a.model).map_err(|e| e.to_string())?;
    let cfg_path = a.config.clone().unwrap_or_else(|| a.model.parent().unwrap_or(Path::new(".")).join("config.json"));
    let cfg = TextConfig::load(&cfg_path)?;
    if a.evict_bf16 {
        let (b, e) = crate::pack::bf16_region(&st).ok_or("the model has no BF16 region to evict")?;
        let before = crate::meter::resident_bytes(st.map.as_ptr().wrapping_add(b), e - b);
        crate::pack::evict(st.map.as_ptr().wrapping_add(b), e - b)?;
        let after = crate::meter::resident_bytes(st.map.as_ptr().wrapping_add(b), e - b);
        println!("run: --evict-bf16: the model's BF16 region ({} B) resident {before:?} → {after:?} B", e - b);
    }
    let pack = a.pack.as_deref().map(crate::pack::Pack::open).transpose()?;
    let src = pack.as_ref().map(|p| p as &dyn crate::reference::weights::Bf16Source);
    let (edit, edit_rec) = a.edit.as_deref().map(|p| super::edit::load(p, &st)).transpose()?.unzip();
    if let Some(r) = &edit_rec {
        println!("run: --edit {}", super::edit::describe(r));
    }
    let rw = Weights::with_source_edit(&st, cfg.clone(), src, edit.as_ref())?;
    let eng = Engine::with_pack(&st, &rw, a.kv, pack.as_ref())?;
    let load_s = t_load.elapsed().as_secs_f64();
    let mut rf = Reference::new(Weights::with_source_edit(&st, cfg.clone(), src, edit.as_ref())?, false);
    let cartridge = match &a.cartridge {
        Some(p) => Some(crate::cartridge::Cartridge::load(p, &cfg)?),
        None => {
            if !a.knobs.is_empty() {
                return Err("--knob requires --cartridge <path>".into());
            }
            None
        }
    };
    let knob_overrides = crate::cartridge::parse_knob_flags(&a.knobs)?;
    let gpu_cart = cartridge.as_ref().map(|c| super::cartridge::GpuCartridge::upload(&eng.gpu, c)).transpose()?;
    let gpu_adapter = gpu_cart.as_ref().map(|gc| gc.activate(&knob_overrides)).transpose()?;
    if let (Some(c), Some(ad)) = (&cartridge, &gpu_adapter) {
        rf.adapter = Some(c.activate(&knob_overrides)?);
        println!(
            "run: --cartridge {}: id {:?}, active_terms={}, variant_key={:#018x}, knobs={:?}, gpu_bytes={}",
            a.cartridge.as_ref().unwrap().display(),
            ad.character_id,
            ad.total_terms,
            ad.variant_key,
            ad.effective_knobs,
            gpu_cart.as_ref().unwrap().bytes
        );
    }
    if let Some(p) = &pack {
        println!("run: --pack {}: {} tensors ({} coded), data region {:.3} GiB wrapped", p.path.display(), p.entries.len(), p.entries.iter().filter(|e| e.coded).count(), eng.w.pack_bytes() as f64 / (1u64 << 30) as f64);
    }
    let nv = cfg.visits().len();
    println!(
        "run: {} weight buffers ({:.2} GiB wrapped of a {:.2} GiB file), arena {:.1} MB, MSL compile {:.3} s, load {load_s:.2} s",
        eng.w.bufs.len(),
        eng.w.wrapped_bytes() as f64 / (1u64 << 30) as f64,
        st.map.len() as f64 / (1u64 << 30) as f64,
        eng.plan.arena_floats as f64 * 4.0 / 1e6,
        eng.msl_compile_s
    );

    let mut jobs = Vec::new();
    if let Some(ids) = &a.ids {
        jobs.push(Job { id: "ids".into(), prompt: ids.clone(), oracle_gen: None, oracle: None, odir: PathBuf::from(".") });
    }
    for p in &a.prompts {
        let o = load_json(p)?;
        jobs.push(Job {
            id: o["id"].as_str().unwrap_or("prompt").to_string(),
            prompt: ids_of(&o, "prompt_ids")?,
            oracle_gen: Some(ids_of(&o, "gen_ids")?),
            oracle: Some(o),
            odir: p.parent().unwrap_or(Path::new(".")).to_path_buf(),
        });
    }
    if jobs.is_empty() {
        return Err("give --prompt <oracle record>[,…] or --ids".into());
    }
    let pf = match a.prefill {
        PrefillMode::Batched => Some(eng.prefiller(a.chunk, a.head_rows)?),
        PrefillMode::Decode => None,
    };
    if let Some(p) = &pf {
        println!("run: batched prefill in chunks of {} positions, arena {:.1} MB ({:.1} MB kept across visits)", p.plan.chunk, p.bytes() as f64 / 1e6, p.plan.persistent_floats as f64 * 4.0 / 1e6);
        if !eng.pk.mode.is_empty() {
            println!("run: INKPOT_PF_TENSOR={}; staging buffer {:.1} MB (in the arena)", eng.pk.mode, p.stage_bytes as f64 / 1e6);
        }
    }
    if !a.compare_prefill.is_empty() {
        let mut ok = true;
        for job in &jobs {
            ok &= compare_prefill(a, &st, &eng, job, nv)?;
        }
        return Ok(ok);
    }
    let mut ok = true;
    for job in &jobs {
        ok &= run_one(a, &st, &eng, pf.as_ref(), &rf, &rw, job, nv, load_s, edit_rec.as_ref(), gpu_adapter.as_ref())?;
    }
    Ok(ok)
}

#[allow(clippy::too_many_arguments)]
fn run_one(a: &Args, st: &SafeTensors, eng: &Engine, pf: Option<&Prefill>, rf: &Reference, rw: &Weights, job: &Job, nv: usize, load_s: f64, edit: Option<&Value>, adapter: Option<&super::cartridge::GpuActiveAdapter>) -> Result<bool, String> {
    let cfg = &eng.cfg;
    let (id, d, uv) = (job.id.as_str(), cfg.hidden, cfg.unpadded_vocab);
    let meter = Meter::with_regions(st.map.as_ptr(), st.map.len(), meter_regions(st, eng), a.abort_under);
    let plen = job.prompt.len();
    if plen == 0 {
        return Err("empty prompt".into());
    }
    let tf_oracle = a.teacher_forced && job.oracle_gen.is_some();
    let mut seq = job.prompt.clone();
    if tf_oracle {
        let g = job.oracle_gen.as_ref().unwrap();
        seq.extend_from_slice(&g[..g.len() - 1]);
    }
    let tf_from = if tf_oracle { plen - 1 } else { 0 };
    let target = |p: usize| -> Option<usize> {
        if tf_oracle { Some(job.oracle_gen.as_ref().unwrap()[p + 1 - plen] as usize) } else { seq.get(p + 1).map(|&t| t as usize) }
    };
    let check_at = a.check_kernels.then(|| a.check_at.unwrap_or(plen - 1));
    let need = |p: usize| {
        (a.teacher_forced && p >= tf_from) || a.logits_at.contains(&p) || (a.generate.is_some() && p + 1 == seq.len()) || a.stream_at == Some(p) || check_at == Some(p)
    };
    let saved: Vec<Value> = job.oracle.as_ref().and_then(|o| o["logits"].as_array().cloned()).unwrap_or_default();
    let max_ctx = seq.len() + a.generate.unwrap_or(0) + a.profile.unwrap_or(0) + 1;
    // S1a: a verify session (rings of window + N - 1) with room for the rows past the last token, or for the cost rounds.
    let mut s: Session = match &a.spec {
        None => eng.session(max_ctx)?,
        Some(sp) => {
            let nmax = sp.cost.as_ref().map_or(sp.rows, |ns| ns.iter().copied().max().unwrap_or(1));
            let extra = sp.cost.as_ref().map_or(sp.rows, |ns| (sp.cost_reps + 1) * (1 + 4 * ns.len()) + nmax);
            eng.session_verify(max_ctx + extra, nmax)?
        }
    };
    if let Some(t) = &a.load_routes {
        let r = Routes::load(&fill(t, id), nv, cfg.top_k)?;
        let only = (!a.routes_at.is_empty()).then_some(a.routes_at.as_slice());
        s.forced = r.to_map(only);
    }
    let mut dumped = Routes::default();
    let mut out = json!({"engine": "inkpot run (Metal, f32 activations, f32 KV)", "model": a.model.display().to_string(), "prompt": id,
        "prompt_len": plen, "seq_len": seq.len(), "load_s": load_s, "msl_compile_s": eng.msl_compile_s, "math_mode": if eng.math_fast { "fast" } else { "safe" }, "kv_round": KV_ROUND[eng.kv_round as usize], "kv": eng.kv.name(), "pf_tensor": (!eng.pk.mode.is_empty()).then(|| eng.pk.mode.clone()),
        "weight_buffers": eng.w.ranges.iter().map(|r| json!({"file_offset": r.0, "bytes": r.1})).collect::<Vec<_>>(),
        "pack": eng.pack.map(|p| json!({"file": p.path.display().to_string(), "data_bytes": eng.w.pack_bytes(), "tensors": p.entries.len(), "coded": p.entries.iter().filter(|e| e.coded).count()})),
        "arena_bytes": eng.plan.arena_floats * 4,
        "loaded_routes": a.load_routes.as_ref().map(|t| fill(t, id).display().to_string()), "routes_at": a.routes_at,
        "forced_positions": s.forced.keys().map(|k| k.1).collect::<std::collections::BTreeSet<_>>().len()});
    if let Some(e) = edit {
        out["edit"] = e.clone();
    }
    if let Some(ad) = adapter {
        out["cartridge"] = json!({
            "path": a.cartridge.as_ref().map(|p| p.display().to_string()),
            "id": ad.character_id,
            "active_terms": ad.total_terms,
            "variant_key": format!("{:#018x}", ad.variant_key),
            "knobs": ad.effective_knobs,
        });
    }
    let mut tf = Vec::new();
    let mut saved_cmp = Vec::new();
    let mut logits_out = Vec::new();
    let mut steps: Vec<StepStats> = Vec::new();
    let mut chunks: Vec<PfStats> = Vec::new();
    let mut last_argmax = None;
    let mut argmax_kernel_disagreements = 0usize;
    // What the logits of position p are used for (teacher-forced, the oracle's saved logits,
    // --logits-at); `gpu_argmax` is the GPU kernel's, when it ran on this row.
    let mut dist = a.dump_dist.as_ref().map(|_| super::dist::DistDump::new(plen));
    let mut handle = |p: usize, l: &[f32], gpu_argmax: Option<u32>| -> Result<(), String> {
        let ((i1, v1), (i2, v2)) = top2(l);
        if let Some(g) = gpu_argmax {
            if g as usize != i1 {
                argmax_kernel_disagreements += 1;
            }
            last_argmax = Some(g);
        }
        if a.teacher_forced && p >= tf_from {
            let want = target(p);
            let mut r = json!({"position": p, "argmax": i1, "top2": [[i1, v1], [i2, v2]], "margin": v1 - v2,
                "target": want, "match": want.map(|w| w == i1), "logit_of_target": want.map(|w| l[w])});
            if tf_oracle {
                let w = want.unwrap();
                r["gen_index"] = json!(p + 1 - plen);
                r["oracle_token"] = json!(w);
                r["logit_of_oracle_token"] = json!(l[w]);
            }
            if let (Some(dd), Some(w)) = (dist.as_mut(), want) {
                dd.push(p, l, w)?;
            }
            tf.push(r);
        }
        if let Some(sv) = saved.iter().find(|x| x["seq_position"].as_u64() == Some(p as u64)) {
            let (_, o) = npy::read_f32(&job.odir.join(sv["file"].as_str().unwrap_or("")))?;
            let ((o1, w1), (o2, w2)) = top2(&o);
            saved_cmp.push(json!({"gen_index": sv["gen_index"], "position": p, "max_abs_diff": diff(l, &o).max_abs,
                "oracle_top2": [[o1, w1], [o2, w2]], "oracle_margin": w1 - w2, "top2": [[i1, v1], [i2, v2]], "argmax_matches_oracle": i1 == o1}));
        }
        if a.logits_at.contains(&p) {
            if let Some(dir) = &a.out_dir {
                npy::write_f32(&dir.join(format!("{id}.logits.p{p}.npy")), &[uv], l)?;
            }
            logits_out.push(json!({"position": p, "top2": [[i1, v1], [i2, v2]]}));
        }
        Ok(())
    };
    // Batched prefill runs every position before the first one a decode-arena check needs.
    let first_step = match pf {
        Some(_) => [check_at, a.stream_at].iter().flatten().min().copied().unwrap_or(seq.len()).min(seq.len()),
        None => 0,
    };
    let t0 = Instant::now();
    let mut prompt_s = 0.0;
    let mut p = 0;
    while p < seq.len() {
        if p < first_step {
            let pf = pf.unwrap();
            let mut end = (p + pf.plan.chunk).min(first_step);
            if let Some(lo) = (p..end).find(|&q| need(q)) {
                end = end.min(lo + pf.plan.head.rows);
            }
            let needed: Vec<usize> = (p..end).filter(|&q| need(q)).collect();
            let head = needed.first().map(|&lo| (lo - p)..(needed.last().unwrap() + 1 - p));
            let pst = eng.prefill_with_adapter(pf, &mut s, &seq[p..end], head.clone(), a.pf_profile, adapter)?;
            prompt_s += pst.wall_s * (plen.min(end).saturating_sub(p)) as f64 / (end - p) as f64;
            if a.dump_routes.is_some() {
                for q in p..end {
                    for vi in 0..nv {
                        dumped.record(vi, q, &eng.pf_chosen(pf, vi, q - p));
                    }
                }
            }
            if let Some(h) = &head {
                for &q in &needed {
                    let gpu = (q + 1 - p == h.end).then(|| pst.argmax.unwrap().0);
                    handle(q, eng.pf_logits(pf, q - p - h.start), gpu)?;
                }
            }
            chunks.push(pst);
            p = end;
            continue;
        }
        let tok = seq[p];
        let head = need(p);
        let stt = eng.step_with_adapter(&mut s, tok, head, false, adapter)?;
        if p < plen {
            prompt_s += stt.wall_s;
        }
        if a.dump_routes.is_some() {
            for vi in 0..nv {
                dumped.record(vi, p, &eng.chosen(vi));
            }
        }
        if a.stream_at == Some(p) {
            let pr = gpu_probe(eng, rw);
            if let Some(dir) = &a.out_dir {
                npy::write_f32(&dir.join(format!("{id}.stream.p{p}.npy")), &[nv, d], &pr.stream.concat())?;
                npy::write_f32(&dir.join(format!("{id}.embed.p{p}.npy")), &[d], &pr.embed)?;
                npy::write_f32(&dir.join(format!("{id}.final_hidden.p{p}.npy")), &[d], &pr.final_hidden)?;
            }
            let act = a.activations.as_ref().map(|x| load_json(x)).transpose()?;
            let act_dir = a.activations.as_ref().and_then(|x| x.parent()).unwrap_or(Path::new(".")).to_path_buf();
            let mut sj = probe_json(cfg, &pr, p, act.as_ref().map(|v| (v, act_dir.as_path())))?;
            if let Some(dir) = &a.compare_stream {
                let (_, cs) = npy::read_f32(&dir.join(format!("{id}.stream.p{p}.npy")))?;
                let (_, ce) = npy::read_f32(&dir.join(format!("{id}.embed.p{p}.npy")))?;
                let (_, cf) = npy::read_f32(&dir.join(format!("{id}.final_hidden.p{p}.npy")))?;
                let mut rows = Vec::new();
                println!("{id}: the stream at position {p} against the CPU reference's ({})", dir.display());
                for (vi, vs) in eng.plan.visits.iter().enumerate() {
                    let dd = diff(&pr.stream[vi], &cs[vi * d..(vi + 1) * d]);
                    let forced = s.forced.contains_key(&(vi, p));
                    println!("  visit {:2} layer {:2} pass {}: max |Δ| {:.3e} (max |ref| {:.1})  rel {:.3e}{}", vi + 1, vs.layer, vs.pass + 1, dd.max_abs, dd.max_ref, dd.rel_l2, if forced { "  (routes forced)" } else { "" });
                    rows.push(json!({"visit": vi + 1, "layer": vs.layer, "pass": vs.pass + 1, "max_abs": dd.max_abs, "max_ref": dd.max_ref, "rel_l2": dd.rel_l2,
                        "routes_forced": forced, "experts": eng.chosen(vi)}));
                }
                let de = diff(&pr.embed, &ce);
                let df = diff(&pr.final_hidden, &cf);
                println!("  embedding: max |Δ| {:.3e} rel {:.3e}; head input: max |Δ| {:.3e} rel {:.3e}", de.max_abs, de.rel_l2, df.max_abs, df.rel_l2);
                sj["vs_reference"] = json!({"dir": dir.display().to_string(), "visits": rows,
                    "embed": {"max_abs": de.max_abs, "rel_l2": de.rel_l2}, "final_hidden": {"max_abs": df.max_abs, "rel_l2": df.rel_l2}});
            }
            out["stream"] = sj;
        }
        if check_at == Some(p) {
            let tc = Instant::now();
            let ck = check_token(eng, rf, &s, tok, head)?;
            println!("{id}: kernel checks at position {p} against the CPU reference on the GPU's inputs ({:.1} s):", tc.elapsed().as_secs_f64());
            println!("  {:<48} {:<28} {:>10} {:>10} {:>10}", "kernel", "kind", "max |Δ|", "rel max", "rel L2");
            for (k, kind, ma, rm, rl) in ck.summary() {
                println!("  {k:<48} {kind:<28} {ma:>10.3e} {rm:>10.3e} {rl:>10.3e}");
            }
            println!("  exact checks failing: {}", ck.exact_failures());
            out["kernel_checks"] = ck.to_json();
            out["kernel_checks"]["position"] = json!(p);
        }
        if head {
            handle(p, eng.logits(), stt.argmax.map(|x| x.0))?;
        }
        steps.push(stt);
        p += 1;
    }
    let seq_s = t0.elapsed().as_secs_f64();
    let wall: Vec<f64> = steps.iter().map(|x| x.wall_s).collect();
    out["prefill"] = json!({"tokens": seq.len(), "prompt_tokens": plen, "s": seq_s, "tok_s": seq.len() as f64 / seq_s,
        "prompt_s": prompt_s, "prompt_tok_s": plen as f64 / prompt_s,
        "mode": if pf.is_some() { "batched" } else { "decode steps" }, "chunk": pf.map(|x| x.plan.chunk),
        "prefill_arena_bytes": pf.map(|x| x.bytes()), "prefill_stage_bytes": pf.map(|x| x.stage_bytes), "batched_positions": first_step, "decode_step_positions": steps.len(),
        "note": "batched: chunks of positions through each visit (gpu/prefill.rs), positions from the first decode-arena check on as decode steps; decode steps: one command buffer per token. The head runs only where logits are needed",
        "logit_rows": (0..seq.len()).filter(|&p| need(p)).count(), "step_wall_s_median": median(&wall),
        "step_gpu_s_median": median(&steps.iter().map(|x| x.gpu_s).collect::<Vec<_>>()),
        "chunks": chunks.iter().map(|c| json!({"rows": c.rows, "wall_s": c.wall_s, "gpu_s": c.gpu_s, "encode_s": c.encode_s,
            "command_buffers": c.command_buffers, "dispatches": c.dispatches, "group_gpu_s": group_json(&c.group_gpu_s)})).collect::<Vec<_>>()});
    if pf.is_some() {
        let gpu: f64 = chunks.iter().map(|c| c.gpu_s).sum();
        let wall: f64 = chunks.iter().map(|c| c.wall_s).sum();
        let rows: usize = chunks.iter().map(|c| c.rows).sum();
        println!("{id}: batched prefill of {rows} positions in {} chunk(s): {wall:.3} s wall ({:.1} tok/s), {gpu:.3} s GPU; prompt {plen} at {:.1} tok/s",
            chunks.len(), rows as f64 / wall, plen as f64 / prompt_s);
        if a.pf_profile {
            let mut tot: BTreeMap<Group, f64> = BTreeMap::new();
            for c in &chunks {
                for (g, t) in &c.group_gpu_s {
                    *tot.entry(*g).or_default() += t;
                }
            }
            for (g, t) in &tot {
                println!("  {:<24} {:>9.3} s {:>6.1}%  {:>8.3} ms/token", g.name(), t, 100.0 * t / gpu, t / rows as f64 * 1e3);
            }
            out["prefill"]["profile_gpu_s"] = group_json(&tot);
            let mut per: BTreeMap<String, (f64, usize)> = BTreeMap::new();
            for c in &chunks {
                for (k, v) in &c.kernel_gpu_s {
                    let e = per.entry(k.clone()).or_default();
                    e.0 += v.0;
                    e.1 += v.1;
                }
            }
            if !per.is_empty() {
                let mut rows: Vec<(&String, &(f64, usize))> = per.iter().collect();
                rows.sort_by(|a, b| b.1.0.total_cmp(&a.1.0));
                let all: f64 = rows.iter().map(|r| r.1.0).sum();
                println!("  by kernel (each dispatch its own command buffer; total {all:.3} s):");
                for (k, (t, n)) in &rows {
                    println!("    {k:<22} {t:>8.3} s {:>6.1}%  {:>8.4} ms/token  {n:>6} dispatches  {:>8.1} us each", 100.0 * t / all, t / rows_n(&chunks) * 1e3, t / *n as f64 * 1e6);
                }
                out["prefill"]["profile_kernels"] = json!(rows.iter().map(|(k, (t, n))| json!({"kernel": k, "gpu_s": t, "dispatches": n})).collect::<Vec<_>>());
            }
        }
    }

    if let (Some(n), Some(sp)) = (a.generate, &a.spec) {
        let g0 = last_argmax.ok_or("no argmax at the last prompt position")?;
        let text = sp.from.as_ref().map(|t| crate::spec::run::record_text(&fill(t, id).display().to_string(), &job.prompt)).transpose()?;
        if let Some(ns) = &sp.cost {
            let text = text.or_else(|| job.oracle_gen.as_ref().map(|g| [job.prompt.as_slice(), g].concat())).ok_or("--spec-cost needs a text: --spec-from or a record with gen_ids")?;
            let forms: Vec<&str> = sp.attn.split(',').collect();
            out["spec_cost"] = crate::spec::run::cost(eng, &mut s, ns, &forms, sp.cost_reps, &text)?;
        } else {
            // Several arms: each from a copy of the state the prefill left; each writes its own files ({arm}).
            let multi = sp.arms.len() > 1;
            if multi && [&a.json, &a.dump_routes, &a.state_digest].iter().any(|t| t.as_ref().is_some_and(|t| !t.contains("{arm}"))) {
                return Err("several --spec arms: --json, --dump-routes and --state-digest need {arm} in their paths".into());
            }
            let copy = multi.then(|| s.copy_state());
            let routes0 = dumped.clone();
            for (k, (pname, rows)) in sp.arms.iter().enumerate() {
                if k > 0 {
                    s.restore_state(copy.as_ref().unwrap())?;
                }
                let arm_sp = crate::spec::run::SpecArgs { proposer: pname.clone(), rows: *rows, ..sp.clone() };
                let arm = crate::spec::run::arm_name(&sp.attn, pname, *rows);
                let mut prop = crate::spec::run::proposer(&arm_sp, text.clone(), cfg.unpadded_vocab as u32)?;
                dumped = routes0.clone();
                let routes = a.dump_routes.is_some().then_some(&mut dumped);
                let g = crate::spec::run::generate(eng, &mut s, &arm_sp, prop.as_mut(), &job.prompt, g0, n, routes)?;
                let first_diff = job.oracle_gen.as_ref().and_then(|o| o.iter().zip(g["ids"].as_array().unwrap()).position(|(x, y)| Some(*x as u64) != y.as_u64()));
                out["generate"] = g;
                out["generate"]["first_difference_from_oracle"] = json!(first_diff);
                out["generate"]["ttft_s"] = json!(prompt_s);
                argmax_kernel_disagreements += out["generate"]["spec"]["argmax_top2_disagreements"].as_u64().unwrap_or(0) as usize;
                if multi {
                    let path = |t: &String| PathBuf::from(fill(t, id).display().to_string().replace("{arm}", &arm));
                    out["arm"] = json!(arm);
                    out["context_at_end"] = json!(s.pos);
                    if let Some(t) = &a.dump_routes {
                        dumped.save(&path(t), &format!("inkpot run (Metal) {id} {arm}"), nv, cfg.top_k)?;
                    }
                    if let Some(t) = &a.state_digest {
                        write_json(&path(t), &eng.state_digest(&s))?;
                    }
                    if let Some(t) = &a.json {
                        write_json(&path(t), &out)?;
                    }
                    println!("{id}: arm {arm} done ({} of {})", k + 1, sp.arms.len());
                }
            }
            if multi {
                return Ok(argmax_kernel_disagreements == 0);
            }
        }
    } else if let Some(n) = a.generate {
        let mut generated = vec![last_argmax.ok_or("no argmax at the last prompt position")?];
        let mut top2s: Vec<Value> = Vec::new();
        let mut gsteps: Vec<StepStats> = Vec::new();
        while generated.len() < n {
            let stt = eng.step_with_adapter(&mut s, *generated.last().unwrap(), true, false, adapter)?;
            if a.dump_routes.is_some() {
                for vi in 0..nv {
                    dumped.record(vi, s.pos - 1, &eng.chosen(vi));
                }
            }
            let (g, _) = stt.argmax.unwrap();
            let ((i1, v1), (i2, v2)) = top2(eng.logits());
            if g as usize != i1 {
                argmax_kernel_disagreements += 1;
            }
            if a.gen_top2 {
                top2s.push(json!({"position": s.pos - 1, "top2": [[i1, v1], [i2, v2]]}));
            }
            generated.push(g);
            gsteps.push(stt);
        }
        let times: Vec<f64> = gsteps.iter().map(|x| x.wall_s).collect();
        let gpu: Vec<f64> = gsteps.iter().map(|x| x.gpu_s).collect();
        let enc: Vec<f64> = gsteps.iter().map(|x| x.encode_s).collect();
        let first_diff = job.oracle_gen.as_ref().and_then(|g| g.iter().zip(&generated).position(|(x, y)| x != y));
        println!("{id}: generated {:?}", generated);
        let ds = gsteps.first().cloned().unwrap_or_default();
        out["generate"] = json!({"ids": generated, "oracle_ids_identical": job.oracle_gen.as_ref().map(|g| g.len() >= generated.len() && first_diff.is_none()),
            "first_difference": first_diff, "decode_steps": gsteps.len(), "decode_tok_s_median": 1.0 / median(&times),
            "decode_tok_s_mean": gsteps.len() as f64 / times.iter().sum::<f64>(), "decode_gpu_tok_s_median": 1.0 / median(&gpu),
            "step_wall_s": times, "step_gpu_s": gpu, "step_encode_s_median": median(&enc),
            "command_buffers_per_token": ds.command_buffers, "dispatches_per_token": ds.dispatches, "cpu_gpu_syncs_per_token": ds.syncs,
            "dispatches_by_group": ds.group_dispatches.iter().map(|(g, n)| (g.name().to_string(), json!(n))).collect::<serde_json::Map<_, _>>(),
            "bytes_by_group": ds.group_bytes.iter().map(|(g, n)| (g.name().to_string(), json!(n))).collect::<serde_json::Map<_, _>>(),
            "ttft_s": prompt_s, "prefill_tok_s": plen as f64 / prompt_s, "context_at_end": s.pos});
        println!("{id}: decode {:.2} tok/s (median step {:.2} ms wall, {:.2} ms GPU, {:.2} ms encode); {} dispatches, {} command buffer(s), {} sync(s) a token",
            1.0 / median(&times), median(&times) * 1e3, median(&gpu) * 1e3, median(&enc) * 1e3, ds.dispatches, ds.command_buffers, ds.syncs);
        if a.gen_top2 {
            out["generate"]["top2"] = json!(top2s);
            out["generate"]["decode_wall_s"] = json!(times.iter().sum::<f64>());
        }
    }
    if let Some(n) = a.profile {
        // Decode steps with one command buffer per run of a kernel group, each timed on the GPU.
        let mut tok = last_argmax.ok_or("--profile needs the head at the last position (use --generate)")?;
        if let Some(g) = out["generate"]["ids"].as_array() {
            tok = g.last().and_then(Value::as_u64).unwrap() as u32;
        }
        let mut per: BTreeMap<Group, Vec<f64>> = BTreeMap::new();
        let mut per_kernel: BTreeMap<String, Vec<(f64, usize)>> = BTreeMap::new();
        let mut totals = Vec::new();
        let mut cbs = 0;
        let mut bytes = BTreeMap::new();
        let mut dispatches = BTreeMap::new();
        let ctx0 = s.pos;
        for _ in 0..n {
            let stt = eng.step_with_adapter(&mut s, tok, true, true, adapter)?;
            tok = stt.argmax.unwrap().0;
            for g in Group::ALL {
                per.entry(g).or_default().push(stt.group_gpu_s.get(&g).copied().unwrap_or(0.0));
            }
            totals.push(stt.gpu_s);
            for (k, v) in &stt.kernel_gpu_s {
                per_kernel.entry(k.clone()).or_default().push(*v);
            }
            cbs = stt.command_buffers;
            bytes = stt.group_bytes.clone();
            dispatches = stt.group_dispatches.clone();
        }
        let med: BTreeMap<Group, f64> = per.iter().map(|(g, v)| (*g, median(v))).collect();
        let tot = median(&totals);
        println!("{id}: profile of a decode token at context {ctx0}..{} ({n} steps, {cbs} command buffers each; GPU time summed per group, median):", s.pos);
        println!("  {:<24} {:>9} {:>7} {:>12} {:>12} {:>9} {:>10}", "group", "ms", "share", "MB read", "ms at wall", "of wall", "dispatches");
        let mut rows = Vec::new();
        for g in Group::ALL {
            let t = med.get(&g).copied().unwrap_or(0.0);
            let b = bytes.get(&g).copied().unwrap_or(0) as f64;
            let at_wall = b / (WALL_GBPS * 1e9);
            let nd = dispatches.get(&g).copied().unwrap_or(0);
            println!("  {:<24} {:>9.3} {:>6.1}% {:>12.1} {:>12.3} {:>8.1}% {:>10}", g.name(), t * 1e3, 100.0 * t / tot, b / 1e6, at_wall * 1e3, 100.0 * at_wall / t.max(1e-12), nd);
            rows.push(json!({"group": g.name(), "gpu_s": t, "share": t / tot, "bytes": b, "s_at_160_5_gbps": at_wall, "achieved_gbps": b / t.max(1e-12) / 1e9, "dispatches": nd}));
        }
        let tb: f64 = bytes.values().map(|&x| x as f64).sum();
        println!("  {:<24} {:>9.3} {:>7} {:>12.1} {:>12.3}", "total", tot * 1e3, "", tb / 1e6, tb / (WALL_GBPS * 1e9) * 1e3);
        if !per_kernel.is_empty() {
            println!("  by kernel (one command buffer per dispatch; median over steps):");
            let mut rows: Vec<(String, f64, usize)> = per_kernel.iter().map(|(k, v)| (k.clone(), median(&v.iter().map(|x| x.0).collect::<Vec<_>>()), v[0].1)).collect();
            rows.sort_by(|a, b| b.1.total_cmp(&a.1));
            for (k, t, nd) in &rows {
                println!("    {k:<24} {:>8.3} ms  {nd:>5} dispatches  {:>7.2} µs each", t * 1e3, t / *nd as f64 * 1e6);
            }
            out["profile_kernels"] = Value::Array(rows.iter().map(|(k, t, nd)| json!({"kernel": k, "gpu_s": t, "dispatches": nd})).collect());
        }
        out["profile"] = json!({"steps": n, "context_from": ctx0, "command_buffers_per_token": cbs, "gpu_s_total_median": tot, "groups": rows,
            "per_step": group_json(&med), "bytes_total": tb, "method": "one command buffer per run of dispatches of one group; GPUEndTime − GPUStartTime of each, summed per group"});
    }
    if a.teacher_forced {
        let matches = tf.iter().filter(|r| r["match"].as_bool() == Some(true)).count();
        let scored = tf.iter().filter(|r| r["match"].is_boolean()).count();
        let mism: Vec<Value> = tf.iter().filter(|r| r["match"].as_bool() == Some(false)).cloned().collect();
        println!("{id}: teacher-forced argmax matches {} at {matches} of {scored} positions", if tf_oracle { "the oracle" } else { "the next given id" });
        out["teacher_forced"] = json!({"positions": tf.len(), "scored": scored, "matches": matches, "mismatches": mism, "per_position": tf});
    }
    if !saved_cmp.is_empty() {
        for x in &saved_cmp {
            println!("{id}: logits at gen {} (position {}): max |Δ| vs the oracle {:.4}", x["gen_index"], x["position"], x["max_abs_diff"].as_f64().unwrap());
        }
        out["saved_logits"] = Value::Array(saved_cmp);
    }
    if !logits_out.is_empty() {
        out["logits_at"] = Value::Array(logits_out);
    }
    out["argmax_kernel_disagreements"] = json!(argmax_kernel_disagreements);
    if let (Some(dir), Some(dd)) = (&a.dump_dist, &dist) {
        dd.write(&dir.join(format!("{id}.dist")))?;
        println!("{id}: --dump-dist: {} positions to {}/{id}.dist", dd.len(), dir.display());
    }
    if let Some(t) = &a.dump_routes {
        dumped.save(&fill(t, id), &format!("inkpot run (Metal) {id}"), nv, cfg.top_k)?;
    }
    if let Some(t) = &a.state_digest {
        write_json(&fill(t, id), &eng.state_digest(&s))?;
    }
    let (kv_held, kv_alloc) = s.kv_bytes();
    out["kv_cache_bytes_held"] = json!(kv_held);
    out["kv_cache_bytes_allocated"] = json!(kv_alloc);
    out["memory"] = meter.finish();
    let m = &out["memory"];
    println!("{id}: {} positions in {seq_s:.2} s; KV held {:.1} MB; memory: footprint peak {} GiB, weights resident {} GiB, lowest free {} %",
        s.pos, kv_held as f64 / 1e6, m["phys_footprint_peak_gib"], m["weights_resident_gib_end"], m["memory_free_pct_lowest"]);
    if let Some(t) = &a.json {
        write_json(&fill(t, id), &out)?;
    }
    Ok(argmax_kernel_disagreements == 0)
}

/// Per-visit |batched − decode| over a list of (batched, decode) row pairs.
fn diff_rows(pairs: impl Iterator<Item = (Vec<f32>, Vec<f32>)>) -> super::check::Diff {
    let (mut b, mut dd) = (Vec::new(), Vec::new());
    for (x, y) in pairs {
        b.extend_from_slice(&x);
        dd.extend_from_slice(&y);
    }
    diff(&b, &dd)
}

/// The routes of two runs: (positions × visits compared, set flips, the same set in another order).
fn route_diffs(a: &Routes, b: &Routes) -> (usize, usize, usize, Vec<(usize, usize)>) {
    let (mut n, mut flips, mut order) = (0, 0, 0);
    let mut at = Vec::new();
    for (p, va) in &a.by_pos {
        let Some(vb) = b.by_pos.get(p) else { continue };
        for (vi, (ea, eb)) in va.iter().zip(vb).enumerate() {
            n += 1;
            if ea != eb {
                let (mut sa, mut sb) = (ea.clone(), eb.clone());
                sa.sort_unstable();
                sb.sort_unstable();
                if sa == sb {
                    order += 1;
                } else {
                    flips += 1;
                    at.push((*p, vi));
                }
            }
        }
    }
    (n, flips, order, at)
}

/// Greedy decode steps from a session whose last position's argmax is `first`: (ids, top-1 logits).
fn greedy(eng: &Engine, s: &mut Session, first: u32, n: usize) -> Result<(Vec<u32>, Vec<f32>), String> {
    let (mut ids, mut top) = (vec![first], Vec::new());
    while ids.len() < n {
        let st = eng.step(s, *ids.last().unwrap(), true, false)?;
        let (g, v) = st.argmax.unwrap();
        ids.push(g);
        top.push(v);
    }
    Ok((ids, top))
}

/// The exactness check of the batched prefill: the prompt by decode steps (M1b's path) in one
/// session, then batched in chunks of each size of `--compare-prefill` in fresh sessions; the logits
/// at the last position, the keys and values every visit still holds, the four convolution states
/// the next position reads, and the experts at every (position, visit) are compared with the decode
/// path's; then `--generate N` greedy steps from each session.
fn compare_prefill(a: &Args, st: &SafeTensors, eng: &Engine, job: &Job, nv: usize) -> Result<bool, String> {
    let cfg = &eng.cfg;
    let id = job.id.as_str();
    let meter = Meter::start(st.map.as_ptr(), st.map.len(), a.abort_under);
    let prompt = &job.prompt;
    let plen = prompt.len();
    let ngen = a.generate.unwrap_or(1);
    let max_ctx = plen + ngen + 1;
    let mut sd = eng.session(max_ctx)?;
    let mut rd = Routes::default();
    let t0 = Instant::now();
    let mut am_d = None;
    for (p, &tok) in prompt.iter().enumerate() {
        let stt = eng.step(&mut sd, tok, p + 1 == plen, false)?;
        for vi in 0..nv {
            rd.record(vi, p, &eng.chosen(vi));
        }
        am_d = stt.argmax;
    }
    let decode_s = t0.elapsed().as_secs_f64();
    let logits_d = eng.logits().to_vec();
    let (am_d, _) = am_d.unwrap();
    println!("{id}: {plen} positions by decode steps in {decode_s:.2} s ({:.1} tok/s); argmax {am_d}", plen as f64 / decode_s);
    let mut runs = Vec::new();
    let mut all_logits: Vec<(usize, Vec<f32>)> = Vec::new();
    let mut ok = true;
    // Free-running, then (when it flips any expert) with the decode path's experts forced at every
    // position, and at its first flipped position only (does that one flip explain the rest?).
    let mut todo: Vec<(usize, &str, Option<Vec<usize>>)> = a.compare_prefill.iter().map(|&c| (c, "free", None)).collect();
    let mut i = 0;
    while i < todo.len() {
        let (chunk, kind, ref force_at) = todo[i].clone();
        i += 1;
        let pf = eng.prefiller(chunk, 1)?;
        let mut sb = eng.session(max_ctx)?;
        if let Some(at) = &force_at {
            sb.forced = rd.to_map((!at.is_empty()).then_some(at.as_slice()));
        }
        let mut rb = Routes::default();
        let t1 = Instant::now();
        let mut am_b = None;
        let mut p = 0;
        while p < plen {
            let end = (p + chunk).min(plen);
            let head = (end == plen).then(|| (end - 1 - p)..(end - p));
            let pst = eng.prefill(&pf, &mut sb, &prompt[p..end], head, false)?;
            for q in p..end {
                for vi in 0..nv {
                    rb.record(vi, q, &eng.pf_chosen(&pf, vi, q - p));
                }
            }
            am_b = pst.argmax.or(am_b);
            p = end;
        }
        let batched_s = t1.elapsed().as_secs_f64();
        let logits_b = eng.pf_logits(&pf, 0).to_vec();
        let (am_b, _) = am_b.unwrap();
        let dl = diff(&logits_b, &logits_d);
        let (tb, td) = (top2(&logits_b), top2(&logits_d));
        // The keys and values each visit holds, position by position; the convolution states.
        let mut kv_rows = Vec::new();
        let (mut kmax, mut vmax, mut krel, mut vrel, mut cmax, mut crel) = (0f64, 0f64, 0f64, 0f64, 0f64, 0f64);
        // The first position whose keys (any visit) differ by more than 1e-4 relative.
        let mut first_off: Option<(usize, usize, f64)> = None;
        for vi in 0..nv {
            let held = plen.min(sb.kv_at[vi].cap);
            let js = plen - held..plen;
            for j in js.clone() {
                let d1 = diff(&sb.kv_row(vi, j).0, &sd.kv_row(vi, j).0);
                if d1.rel_l2 > 1e-4 && first_off.is_none_or(|f| j < f.0) {
                    first_off = Some((j, vi, d1.rel_l2));
                }
            }
            let dk = diff_rows(js.clone().map(|j| (sb.kv_row(vi, j).0, sd.kv_row(vi, j).0)));
            let dv = diff_rows(js.map(|j| (sb.kv_row(vi, j).1, sd.kv_row(vi, j).1)));
            let dc: Vec<super::check::Diff> = (0..4).map(|j| diff(sb.conv_state(vi, j, plen % 2), sd.conv_state(vi, j, plen % 2))).collect();
            kmax = kmax.max(dk.max_abs);
            vmax = vmax.max(dv.max_abs);
            krel = krel.max(dk.rel_l2);
            vrel = vrel.max(dv.rel_l2);
            for x in &dc {
                cmax = cmax.max(x.max_abs);
                crel = crel.max(x.rel_l2);
            }
            kv_rows.push(json!({"visit": vi + 1, "positions": held, "k_max_abs": dk.max_abs, "k_max_ref": dk.max_ref, "k_rel_l2": dk.rel_l2,
                "v_max_abs": dv.max_abs, "v_rel_l2": dv.rel_l2,
                "conv": dc.iter().map(|x| json!({"max_abs": x.max_abs, "max_ref": x.max_ref, "rel_l2": x.rel_l2})).collect::<Vec<_>>()}));
        }
        let (n, flips, order, flip_at) = route_diffs(&rb, &rd);
        let (gen_b, _) = greedy(eng, &mut sb, am_b, ngen)?;
        drop(sb);
        let forced_n = force_at.as_ref().map(|v| if v.is_empty() { "every position".to_string() } else { format!("{v:?}") });
        println!("{id}: batched in chunks of {chunk}, {kind}{}: {batched_s:.2} s ({:.1} tok/s); last logits max |Δ| {:.3e} (rel L2 {:.3e}), top-2 {:?} vs decode {:?}",
            forced_n.as_ref().map_or(String::new(), |f| format!(" (the decode path's experts forced at {f})")), plen as f64 / batched_s, dl.max_abs, dl.rel_l2, tb, td);
        println!("  KV: k max |Δ| {kmax:.3e} (worst visit rel L2 {krel:.3e}), v max |Δ| {vmax:.3e} (rel L2 {vrel:.3e}); conv states max |Δ| {cmax:.3e} (rel L2 {crel:.3e}); first key over 1e-4: {first_off:?}");
        println!("  routes: {flips} set flips and {order} rank-order differences in {n} visit-routes; first flips {:?}", &flip_at[..flip_at.len().min(12)]);
        ok &= tb.0.0 == td.0.0;
        if kind == "free" && flips > 0 {
            todo.push((chunk, "forced", Some(vec![])));
            todo.push((chunk, "first flip forced", Some(vec![flip_at[0].0])));
        }
        runs.push(json!({"chunk": chunk, "kind": kind, "forced_at": force_at, "s": batched_s, "tok_s": plen as f64 / batched_s, "argmax": am_b, "argmax_same": tb.0.0 == td.0.0,
            "logits": {"max_abs": dl.max_abs, "max_ref": dl.max_ref, "rel_l2": dl.rel_l2, "top2": [tb.0, tb.1], "decode_top2": [td.0, td.1]},
            "kv": {"k_max_abs": kmax, "k_rel_l2_worst_visit": krel, "v_max_abs": vmax, "v_rel_l2_worst_visit": vrel, "first_key_over_1e-4": first_off.map(|f| json!({"position": f.0, "visit": f.1 + 1, "rel_l2": f.2})), "per_visit": kv_rows},
            "conv": {"max_abs": cmax, "rel_l2_worst": crel},
            "routes": {"compared": n, "set_flips": flips, "order_only": order, "flips_at": flip_at.iter().map(|&(p, v)| json!({"position": p, "visit": v + 1})).collect::<Vec<_>>()},
            "greedy": gen_b}));
        if kind == "free" {
            all_logits.push((chunk, logits_b));
        }
    }
    let (gen_d, _) = greedy(eng, &mut sd, am_d, ngen)?;
    for r in runs.iter_mut() {
        let same = r["greedy"].as_array().map(|g| g.iter().zip(&gen_d).all(|(x, y)| x.as_u64() == Some(*y as u64)));
        r["greedy_same_as_decode"] = json!(same);
        println!("{id}: chunk {}: {} greedy tokens after the prefill identical to the decode path's: {:?}", r["chunk"], ngen, same);
        ok &= same == Some(true);
    }
    let mut pairs = Vec::new();
    for i in 0..all_logits.len() {
        for j in i + 1..all_logits.len() {
            let dd = diff(&all_logits[i].1, &all_logits[j].1);
            println!("{id}: last logits, chunk {} vs chunk {}: max |Δ| {:.3e} rel L2 {:.3e}", all_logits[i].0, all_logits[j].0, dd.max_abs, dd.rel_l2);
            pairs.push(json!({"chunks": [all_logits[i].0, all_logits[j].0], "max_abs": dd.max_abs, "rel_l2": dd.rel_l2}));
        }
    }
    let (kv_held, kv_alloc) = sd.kv_bytes();
    let out = json!({"prompt": id, "prompt_len": plen, "decode": {"s": decode_s, "tok_s": plen as f64 / decode_s, "argmax": am_d, "greedy": gen_d},
        "batched": runs, "chunk_vs_chunk": pairs, "kv_cache_bytes_held": kv_held, "kv_cache_bytes_allocated": kv_alloc,
        "memory": meter.finish(), "model": a.model.display().to_string(), "top_k": cfg.top_k});
    if let Some(t) = &a.json {
        write_json(&fill(t, id), &out)?;
    }
    Ok(ok)
}

fn rows_n(chunks: &[PfStats]) -> f64 {
    chunks.iter().map(|c| c.rows).sum::<usize>() as f64
}
