//! `inkpot run <model> --batch <schedule>`: batched teacher-forced check and multi-row decode benchmark.
//! Each record of a group is prefilled alone (batched in chunks that stop at the
//! prompt's last token, as serve does, or `--prefill decode`: as decode steps); then the group's
//! generated tokens are teacher-forced together, one B-row step (`Engine::step_rows`) a position, with
//! streams joining and leaving at given steps. A group of one runs `Engine::step`, the solo path: the
//! reference every batched stream must equal bit for bit.

use std::path::{Path, PathBuf};
use std::time::Instant;

use serde_json::{Value, json};

use super::engine::{Engine, KvFormat, Session, StepStats};
use crate::reference::cmd::top2;
use crate::reference::config::TextConfig;
use crate::reference::weights::{Bf16Source, Weights};
use crate::routes::Routes;
use crate::safetensors::SafeTensors;
use crate::serve::Flags;

const USAGE: &str = "\
usage: inkpot run <model.safetensors> --batch <schedule> [--prefill batched|decode] [--chunk 512] [--kv f32|half]
                  [--pack <f>] [--oracle oracle] [--out-dir <dir>] [--json <f>] [--profile]
                  [--force-routes <routes.json> --force-row <id>]
  B1's batched teacher-forced check. <schedule>: groups separated by ';', each a comma list of
  <id>[@join[-leave]] (the global step a stream joins at, default 0, and leaves before), an id naming
  <oracle>/<id>.json (its prompt_ids and gen_ids). Each stream's prompt runs alone, then the group's
  teacher-forced positions run as B-row steps. Writes <out-dir>/<group>/tf-<id>.json (the top-2 ids and
  logits at every teacher-forced position, as `inkpot run --teacher-forced`) and <id>.tf.routes.json (the
  experts at every position), and per group the steps' walls: aggregate tok/s over the steps where every
  stream of the group decoded. --force-routes F --force-row ID: that file's experts forced on that stream.";

struct Stream {
    id: String,
    prompt: Vec<u32>,
    gtoks: Vec<u32>,
    join: usize,
    leave: usize,
    s: Session,
    routes: Routes,
    tf: Vec<Value>,
    matches: usize,
    /// Teacher-forced positions run.
    done: usize,
}

impl Stream {
    fn x(&self) -> usize {
        self.prompt.len() - 1
    }
    fn active(&self, t: usize) -> bool {
        self.join <= t && t < self.leave && self.done < self.gtoks.len()
    }
    /// The token the next teacher-forced step runs: the prompt's last, then the generated ones.
    fn token(&self) -> u32 {
        if self.done == 0 { self.prompt[self.x()] } else { self.gtoks[self.done - 1] }
    }
}

fn group_json(st: &[StepStats]) -> Value {
    let mut mb: std::collections::BTreeMap<String, f64> = std::collections::BTreeMap::new();
    for s in st {
        for (gr, n) in &s.group_bytes {
            *mb.entry(gr.name().to_string()).or_default() += *n as f64 / 1e6 / st.len() as f64;
        }
    }
    let mut g: std::collections::BTreeMap<String, f64> = std::collections::BTreeMap::new();
    let mut k: std::collections::BTreeMap<String, (f64, usize)> = std::collections::BTreeMap::new();
    for s in st {
        for (gr, t) in &s.group_gpu_s {
            *g.entry(gr.name().to_string()).or_default() += t / st.len() as f64;
        }
        for (name, (t, n)) in &s.kernel_gpu_s {
            let e = k.entry(name.clone()).or_default();
            e.0 += t / st.len() as f64;
            e.1 += n;
        }
    }
    json!({"group_gpu_ms_a_step": g.iter().map(|(n, t)| (n.clone(), json!(t * 1e3))).collect::<serde_json::Map<_, _>>(),
           "group_mb_a_step": mb.iter().map(|(n, v)| (n.clone(), json!(v))).collect::<serde_json::Map<_, _>>(),
           "kernel_gpu_ms_a_step": k.iter().map(|(n, (t, c))| json!({"kernel": n, "ms": t * 1e3, "dispatches_a_step": *c as f64 / st.len() as f64})).collect::<Vec<_>>()})
}

pub fn cli(args: &[String]) -> Result<bool, String> {
    if args.iter().any(|a| a == "--help" || a == "-h") {
        println!("{USAGE}");
        return Ok(true);
    }
    let mut f = Flags::parse(args, &["profile"])?;
    let model = match f.positional.as_slice() {
        [p] => PathBuf::from(p),
        _ => return Err(format!("run takes one safetensors file\n{USAGE}")),
    };
    let schedule = f.take("batch").ok_or(USAGE)?;
    let decode_prefill = match f.take("prefill").as_deref() {
        None | Some("batched") => false,
        Some("decode") => true,
        Some(m) => return Err(format!("--prefill takes batched or decode, not {m:?}")),
    };
    let chunk: usize = f.num("chunk")?.unwrap_or(512);
    let kv = KvFormat::parse(f.take("kv").as_deref().unwrap_or("f32"))?;
    let pack_path = f.take("pack").map(PathBuf::from);
    let oracle = PathBuf::from(f.take("oracle").unwrap_or_else(|| "oracle".into()));
    let out_dir = f.take("out-dir").map(PathBuf::from);
    let json_out = f.take("json").map(PathBuf::from);
    let profile = f.switch("profile");
    let force = f.take("force-routes").map(PathBuf::from);
    let force_row = f.take("force-row");
    f.done()?;
    if force.is_some() != force_row.is_some() {
        return Err("--force-routes and --force-row go together".into());
    }
    let st = SafeTensors::open(&model).map_err(|e| e.to_string())?;
    let cfg = TextConfig::load(&model.parent().unwrap_or(Path::new(".")).join("config.json"))?;
    let pack = pack_path.as_deref().map(crate::pack::Pack::open).transpose()?;
    let src = pack.as_ref().map(|p| p as &dyn Bf16Source);
    let rw = Weights::with_source(&st, cfg, src)?;
    let eng = Engine::with_pack(&st, &rw, kv, pack.as_ref())?;
    let _meter = crate::meter::Meter::start(st.map.as_ptr(), st.map.len(), Some(15));
    let pf = if decode_prefill { None } else { Some(eng.prefiller(chunk, 1)?) };
    let nv = eng.plan.visits.len();
    let groups: Vec<Vec<(String, usize, usize)>> = schedule
        .split(';')
        .filter(|g| !g.trim().is_empty())
        .map(|g| {
            g.split(',')
                .map(|e| {
                    let (id, when) = e.trim().split_once('@').unwrap_or((e.trim(), ""));
                    let (j, l) = when.split_once('-').unwrap_or((when, ""));
                    let num = |v: &str, d: usize| if v.is_empty() { Ok(d) } else { v.parse::<usize>().map_err(|_| format!("bad step {v:?} in {e:?}")) };
                    Ok((id.to_string(), num(j, 0)?, num(l, usize::MAX)?))
                })
                .collect::<Result<Vec<_>, String>>()
        })
        .collect::<Result<_, _>>()?;
    let bmax = groups.iter().map(Vec::len).max().unwrap_or(1);
    if bmax > 8 {
        return Err("a group holds at most 8 streams".into());
    }
    let rows = eng.rows(bmax.max(1))?;
    let mut report = Vec::new();
    for (gi, g) in groups.iter().enumerate() {
        let name = g.iter().map(|e| e.0.as_str()).collect::<Vec<_>>().join("+");
        let mut ss: Vec<Stream> = Vec::new();
        let t_pf = Instant::now();
        for (id, join, leave) in g {
            let path = if id.ends_with(".json") { PathBuf::from(id) } else { oracle.join(format!("{id}.json")) };
            let o: Value = serde_json::from_str(&std::fs::read_to_string(&path).map_err(|e| format!("{}: {e}", path.display()))?).map_err(|e| e.to_string())?;
            let ids = |k: &str| -> Result<Vec<u32>, String> { o[k].as_array().ok_or(format!("{}: no {k}", path.display())).map(|a| a.iter().map(|x| x.as_u64().unwrap_or(0) as u32).collect()) };
            let (prompt, gtoks) = (ids("prompt_ids")?, ids("gen_ids")?);
            if prompt.is_empty() || gtoks.is_empty() {
                return Err(format!("{}: an empty prompt or generation", path.display()));
            }
            let mut s = eng.session(prompt.len() + gtoks.len() + 1)?;
            if force_row.as_deref() == Some(id.as_str()) {
                s.forced = Routes::load(force.as_ref().unwrap(), nv, eng.cfg.top_k)?.to_map(None);
            }
            // The same record twice in a group (a stream beside itself): the second is <id>#2 in the outputs.
            let n = ss.iter().filter(|x| x.id == *id || x.id.starts_with(&format!("{id}#"))).count();
            let name = if n == 0 { id.clone() } else { format!("{id}#{}", n + 1) };
            let mut st = Stream { id: name, prompt, gtoks, join: *join, leave: *leave, s, routes: Routes::default(), tf: Vec::new(), matches: 0, done: 0 };
            // The prompt alone, up to its last token: batched chunks that stop there (serve's prefill_ops),
            // or decode steps.
            let x = st.x();
            let mut p = 0;
            while p < x {
                match &pf {
                    Some(pf) => {
                        let end = (p + chunk).min(x);
                        eng.prefill(pf, &mut st.s, &st.prompt[p..end], None, false)?;
                        for q in p..end {
                            for vi in 0..nv {
                                st.routes.record(vi, q, &eng.pf_chosen(pf, vi, q - p));
                            }
                        }
                        p = end;
                    }
                    None => {
                        eng.step(&mut st.s, st.prompt[p], false, false)?;
                        for vi in 0..nv {
                            st.routes.record(vi, p, &eng.chosen(vi));
                        }
                        p += 1;
                    }
                }
            }
            ss.push(st);
        }
        let prefill_s = t_pf.elapsed().as_secs_f64();
        // The teacher-forced positions, one step of every active stream at a time.
        let solo = ss.len() == 1;
        let mut steps: Vec<(usize, StepStats)> = Vec::new();
        let mut t = 0usize;
        while ss.iter().any(|s| s.done < s.gtoks.len() && s.leave > t) {
            let act: Vec<usize> = (0..ss.len()).filter(|&k| ss[k].active(t)).collect();
            t += 1;
            if act.is_empty() {
                continue;
            }
            let toks: Vec<u32> = act.iter().map(|&k| ss[k].token()).collect();
            let st = if solo {
                eng.step(&mut ss[0].s, toks[0], true, profile)?
            } else {
                let mut refs: Vec<&mut Session> = Vec::new();
                for (k, s) in ss.iter_mut().enumerate() {
                    if act.contains(&k) {
                        refs.push(&mut s.s);
                    }
                }
                eng.step_rows(&rows, &mut refs, &toks, true, profile)?.0
            };
            for (r, &k) in act.iter().enumerate() {
                let l: &[f32] = if solo { eng.logits() } else { rows.logits(&eng, r) };
                let ((i1, v1), (i2, v2)) = top2(l);
                let s = &mut ss[k];
                let p = s.x() + s.done;
                let want = s.gtoks[s.done] as usize;
                s.matches += (want == i1) as usize;
                s.tf.push(json!({"position": p, "argmax": i1, "top2": [[i1, v1], [i2, v2]], "margin": v1 - v2, "target": want, "match": want == i1,
                    "gen_index": s.done, "oracle_token": want, "logit_of_oracle_token": l[want]}));
                for vi in 0..nv {
                    let e = if solo { eng.chosen(vi) } else { rows.chosen(&eng, r, vi) };
                    s.routes.record(vi, p, &e);
                }
                s.done += 1;
            }
            steps.push((act.len(), st));
        }
        // Aggregate over the steps where every stream of the group decoded.
        let full: Vec<&StepStats> = steps.iter().filter(|(b, _)| *b == ss.len()).map(|(_, s)| s).collect();
        let wall: f64 = full.iter().map(|s| s.wall_s).sum();
        let mut walls: Vec<f64> = full.iter().map(|s| s.wall_s).collect();
        walls.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let med = walls.get(walls.len() / 2).copied().unwrap_or(0.0);
        let tok = full.len() * ss.len();
        let median = |mut v: Vec<f64>| {
            v.sort_by(|a, b| a.partial_cmp(b).unwrap());
            v.get(v.len() / 2).copied().unwrap_or(0.0)
        };
        let med_gpu = median(full.iter().map(|s| s.gpu_s).collect());
        let med_enc = median(full.iter().map(|s| s.encode_s).collect());
        let gj = json!({
            "group": name, "b": ss.len(), "prefill": if decode_prefill { "decode" } else { "batched" }, "chunk": chunk, "kv": kv.name(), "pack": pack.is_some(),
            "prefill_s": prefill_s, "steps": steps.len(), "full_steps": full.len(),
            "aggregate_tok_s": if wall > 0.0 { tok as f64 / wall } else { 0.0 },
            "aggregate_tok_s_median_step": if med > 0.0 { ss.len() as f64 / med } else { 0.0 },
            "per_stream_tok_s_median_step": if med > 0.0 { 1.0 / med } else { 0.0 },
            "median_step_ms": med * 1e3, "median_gpu_ms": med_gpu * 1e3, "median_encode_ms": med_enc * 1e3,
            "dispatches_a_step": full.first().map(|s| s.dispatches),
            "profile": if profile && !full.is_empty() { group_json(&full.iter().map(|s| (*s).clone()).collect::<Vec<_>>()) } else { Value::Null },
            "streams": ss.iter().map(|s| json!({"id": s.id, "join": s.join, "leave": if s.leave == usize::MAX { Value::Null } else { json!(s.leave) }, "prompt": s.prompt.len(), "positions": s.tf.len(), "matches": s.matches})).collect::<Vec<_>>(),
        });
        println!(
            "batch {gi} [{name}]: B = {}, {} steps ({} with all), aggregate {:.2} tok/s (median step {:.2} ms), matches {}",
            ss.len(),
            steps.len(),
            full.len(),
            gj["aggregate_tok_s"].as_f64().unwrap(),
            med * 1e3,
            ss.iter().map(|s| format!("{} {}/{}", s.id, s.matches, s.tf.len())).collect::<Vec<_>>().join(", ")
        );
        if let Some(dir) = &out_dir {
            let d = dir.join(format!("{gi:02}-{name}"));
            std::fs::create_dir_all(&d).map_err(|e| e.to_string())?;
            for s in &ss {
                let tfj = json!({"prompt": s.id, "prompt_len": s.prompt.len(), "batch": name, "b": ss.len(),
                    "teacher_forced": {"positions": s.tf.len(), "scored": s.tf.len(), "matches": s.matches, "per_position": s.tf}});
                std::fs::write(d.join(format!("tf-{}.json", s.id)), serde_json::to_string_pretty(&tfj).unwrap()).map_err(|e| e.to_string())?;
                s.routes.save(&d.join(format!("{}.tf.routes.json", s.id)), &s.id, nv, eng.cfg.top_k)?;
            }
            std::fs::write(d.join("group.json"), serde_json::to_string_pretty(&gj).unwrap()).map_err(|e| e.to_string())?;
        }
        report.push(gj);
    }
    if let Some(j) = &json_out {
        std::fs::write(j, serde_json::to_string_pretty(&json!({"model": model.display().to_string(), "groups": report})).unwrap()).map_err(|e| e.to_string())?;
    }
    Ok(true)
}
