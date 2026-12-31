//! Rung 2 (`inkpot synth`): pure-Rust `uce-gemma` voice & concept compiler,
//! orthogonal basis bank, neutral `Inkling-2-Mini-Base` turn stem, and `<0.5s`
//! 0-step cartridge + 3+1 X/Y pad synthesizer.

pub mod basis;
pub mod card_v2;
pub mod compile;
pub mod spec;
pub mod uce;

use std::path::{Path, PathBuf};

use serde_json::json;

use basis::BasisBank;
use compile::{build_basis_bank, default_text_config, synthesize_cartridge, synthesize_cartridge_quiet};
use spec::SynthSpec;
use uce::UceGemma;

const DEFAULT_BASIS_CANDIDATES: [&str; 2] = [
    "artifacts/inkpot-basis-v1.safetensors",
    "data/inkpot-basis-v1.safetensors",
];

const DEFAULT_BASE_BASIS_CANDIDATES: [&str; 2] = [
    "artifacts/inkpot-basis-base-v1.safetensors",
    "data/inkpot-basis-base-v1.safetensors",
];

const SYNTH_USAGE: &str = "\
usage:
  inkpot synth (--spec <spec.json> | --import-card-v2 <card.json|card.png>) --out <char_dir>
               [--basis <inkpot-basis-v1.safetensors>] [--uce-dir <uce-gemma-dir>]
               [--harvest <model.safetensors> [--config <config.json>] [--threads 12]]
               [--json <report.json>]
               [--experimental-use-inkling-base [--trunk instruct|base]]
  inkpot synth --build-basis --model <model.safetensors>
               [--base-model <base.safetensors>] [--uce-dir <uce-gemma-dir>]
               [--out <basis.safetensors>] [--threads 12] [--streams-cache <dir>]
               [--experimental-use-inkling-base [--trunk instruct|base]]

  Note: Inkling-2-Mini-Base (--trunk base or spec target_trunk=\"base\") is experimental and
  requires --experimental-use-inkling-base.
";

fn search_basis_candidates_with(
    env_val: Option<String>,
    candidates: &[&str],
    inkpot_dir: Option<PathBuf>,
    home_filename: &str,
    cwd: Option<&Path>,
    search_exe_and_manifest: bool,
) -> Option<PathBuf> {
    if let Some(env_p) = env_val {
        let p = PathBuf::from(env_p);
        if p.is_file() {
            return Some(p);
        }
    }
    for cand in candidates {
        let p = match cwd {
            Some(root) => root.join(cand),
            None => PathBuf::from(cand),
        };
        if p.is_file() {
            return Some(p);
        }
    }
    if let Some(dir) = inkpot_dir {
        let p = dir.join(home_filename);
        if p.is_file() {
            return Some(p);
        }
    }
    if search_exe_and_manifest {
        if let Ok(exe) = std::env::current_exe() {
            let mut cur = exe.parent();
            for _ in 0..5 {
                let Some(dir) = cur else { break };
                for cand in candidates {
                    let p = dir.join(cand);
                    if p.is_file() {
                        return Some(p);
                    }
                }
                cur = dir.parent();
            }
        }
        let manifest_root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
        for cand in candidates {
            let p = manifest_root.join(cand);
            if p.is_file() {
                return Some(p);
            }
        }
    }
    None
}

/// Locate the default Instruct basis bank (`inkpot-basis-v1.safetensors`).
pub fn find_basis() -> Option<PathBuf> {
    search_basis_candidates_with(
        std::env::var("INKPOT_BASIS").ok(),
        &DEFAULT_BASIS_CANDIDATES,
        crate::init::inkpot_home(),
        "inkpot-basis-v1.safetensors",
        None,
        true,
    )
}

/// Locate the basis bank matching `trunk` (`"base"` or `"instruct"` / `"mini"`).
/// For `"base"`, searches `INKPOT_BASIS_BASE` and `inkpot-basis-base-v1.safetensors` paths first,
/// falling back to `find_basis()` with a note if the Base-native basis bank is not installed yet.
pub fn find_basis_for_trunk(trunk: &str) -> Option<PathBuf> {
    find_basis_for_trunk_quiet(trunk, false)
}

pub fn find_basis_for_trunk_quiet(trunk: &str, quiet: bool) -> Option<PathBuf> {
    find_basis_for_trunk_in(
        trunk,
        std::env::var("INKPOT_BASIS_BASE").ok(),
        std::env::var("INKPOT_BASIS").ok(),
        crate::init::inkpot_home(),
        None,
        true,
        quiet,
    )
}

#[cfg(test)]
fn find_basis_for_trunk_with(
    trunk: &str,
    env_base: Option<String>,
    env_instruct: Option<String>,
    home_dir: Option<PathBuf>,
    cwd: Option<&Path>,
    search_exe_and_manifest: bool,
    quiet: bool,
) -> Option<PathBuf> {
    find_basis_for_trunk_in(
        trunk,
        env_base,
        env_instruct,
        home_dir.map(|h| h.join(".inkpot")),
        cwd,
        search_exe_and_manifest,
        quiet,
    )
}

fn find_basis_for_trunk_in(
    trunk: &str,
    env_base: Option<String>,
    env_instruct: Option<String>,
    inkpot_dir: Option<PathBuf>,
    cwd: Option<&Path>,
    search_exe_and_manifest: bool,
    quiet: bool,
) -> Option<PathBuf> {
    if trunk.trim().eq_ignore_ascii_case("base") {
        if let Some(p) = search_basis_candidates_with(
            env_base,
            &DEFAULT_BASE_BASIS_CANDIDATES,
            inkpot_dir.clone(),
            "inkpot-basis-base-v1.safetensors",
            cwd,
            search_exe_and_manifest,
        ) {
            return Some(p);
        }
        if let Some(fallback) = search_basis_candidates_with(
            env_instruct,
            &DEFAULT_BASIS_CANDIDATES,
            inkpot_dir,
            "inkpot-basis-v1.safetensors",
            cwd,
            search_exe_and_manifest,
        ) {
            if !quiet && !crate::is_tui_stderr_suppressed() {
                eprintln!(
                    "inkpot synth: note: Base-native basis bank (inkpot-basis-base-v1.safetensors) not found; \
                     falling back to {}",
                    fallback.display()
                );
            }
            return Some(fallback);
        }
        None
    } else {
        search_basis_candidates_with(
            env_instruct,
            &DEFAULT_BASIS_CANDIDATES,
            inkpot_dir,
            "inkpot-basis-v1.safetensors",
            cwd,
            search_exe_and_manifest,
        )
    }
}

fn resolve_default_uce_dir() -> Option<PathBuf> {
    crate::init::resolve_default_uce_dir()
}

/// In-process cartridge + 3+1 pad synthesis entry point used by `inkpot studio` (`^S`).
/// Returns `Ok(Some(summary_msg))` when a basis bank is available and synthesized cleanly,
/// or `Ok(None)` if no basis bank is installed on disk yet.
pub fn synthesize_in_process(spec_path: &Path, out_dir: &Path) -> Result<Option<String>, String> {
    let spec = SynthSpec::load(spec_path)?;
    let Some(bpath) = find_basis_for_trunk_quiet(&spec.target_trunk, true) else {
        return Ok(None);
    };
    let cfg = default_text_config();
    let basis = BasisBank::load(&bpath, &cfg)?;
    let uce_loaded = match resolve_default_uce_dir() {
        Some(d) => Some(UceGemma::load(&d)?),
        None => None,
    };
    let rep = synthesize_cartridge_quiet(&spec, &basis, uce_loaded.as_ref(), None, None, 8, out_dir, true)?;
    Ok(Some(format!(
        "Synthesized {} ({:.0} ms; {:.1} MB adapter + {:.1} MB knobs{})",
        spec.id,
        rep.elapsed_ms,
        rep.adapter_bytes as f64 / (1024.0 * 1024.0),
        rep.knobs_bytes as f64 / (1024.0 * 1024.0),
        if rep.used_uce { " + UCE" } else { "" },
    )))
}

#[derive(Clone, Debug)]
pub struct SynthArgs {
    pub spec: Option<PathBuf>,
    pub import_card: Option<PathBuf>,
    pub out: PathBuf,
    pub basis: Option<PathBuf>,
    pub uce_dir: Option<PathBuf>,
    pub harvest_model: Option<PathBuf>,
    pub config: Option<PathBuf>,
    pub json_out: Option<PathBuf>,
    pub trunk: Option<String>,
    pub experimental_base: bool,
    pub threads: usize,
}

#[derive(Clone, Debug)]
pub struct BuildBasisArgs {
    pub model: PathBuf,
    pub base_model: Option<PathBuf>,
    pub uce_dir: Option<PathBuf>,
    pub out: PathBuf,
    pub streams_cache: Option<PathBuf>,
    pub trunk: String,
    pub experimental_base: bool,
    pub threads: usize,
}

#[derive(Clone, Debug)]
pub enum SynthCommand {
    Synth(SynthArgs),
    BuildBasis(BuildBasisArgs),
}

pub fn parse_args(args: &[String]) -> Result<SynthCommand, String> {
    let mut build_basis = false;
    let mut spec_path: Option<PathBuf> = None;
    let mut import_card: Option<PathBuf> = None;
    let mut out_path: Option<PathBuf> = None;
    let mut basis_path: Option<PathBuf> = None;
    let mut uce_dir: Option<PathBuf> = None;
    let mut harvest_model: Option<PathBuf> = None;
    let mut base_model: Option<PathBuf> = None;
    let mut model_path: Option<PathBuf> = None;
    let mut config_path: Option<PathBuf> = None;
    let mut streams_cache: Option<PathBuf> = None;
    let mut json_out: Option<PathBuf> = None;
    let mut trunk: Option<String> = None;
    let mut experimental_base = false;
    let mut threads: usize = 12;

    let mut it = args.iter();
    while let Some(a) = it.next() {
        let next_val = |flag: &str, it: &mut std::slice::Iter<'_, String>| -> Result<String, String> {
            it.next()
                .cloned()
                .ok_or_else(|| format!("synth: {flag} needs a value"))
        };
        match a.as_str() {
            "--build-basis" => build_basis = true,
            "--experimental-use-inkling-base" => experimental_base = true,
            "--spec" => spec_path = Some(PathBuf::from(next_val("--spec", &mut it)?)),
            "--import-card-v2" => {
                import_card = Some(PathBuf::from(next_val("--import-card-v2", &mut it)?))
            }
            "--out" => out_path = Some(PathBuf::from(next_val("--out", &mut it)?)),
            "--basis" => basis_path = Some(PathBuf::from(next_val("--basis", &mut it)?)),
            "--uce-dir" => uce_dir = Some(PathBuf::from(next_val("--uce-dir", &mut it)?)),
            "--harvest" => harvest_model = Some(PathBuf::from(next_val("--harvest", &mut it)?)),
            "--model" => model_path = Some(PathBuf::from(next_val("--model", &mut it)?)),
            "--base-model" => base_model = Some(PathBuf::from(next_val("--base-model", &mut it)?)),
            "--config" => config_path = Some(PathBuf::from(next_val("--config", &mut it)?)),
            "--streams-cache" => {
                streams_cache = Some(PathBuf::from(next_val("--streams-cache", &mut it)?))
            }
            "--json" => json_out = Some(PathBuf::from(next_val("--json", &mut it)?)),
            "--trunk" => {
                let raw = next_val("--trunk", &mut it)?;
                let norm = match raw.trim().to_ascii_lowercase().as_str() {
                    "instruct" | "mini" => "instruct".into(),
                    "base" => "base".into(),
                    _ => return Err(format!("synth: --trunk takes instruct or base, not {raw:?}")),
                };
                trunk = Some(norm);
            }
            "--threads" => {
                let s = next_val("--threads", &mut it)?;
                threads = s
                    .parse()
                    .map_err(|_| format!("synth: bad --threads {s:?}"))?;
                if threads == 0 {
                    return Err("synth: --threads must be >= 1".into());
                }
            }
            other => return Err(format!("synth: unknown flag {other:?}\n{SYNTH_USAGE}")),
        }
    }

    if build_basis {
        let build_trunk = trunk.unwrap_or_else(|| "instruct".into());
        if build_trunk == "base" {
            crate::serve::require_experimental_base(
                crate::serve::Trunk::Base,
                experimental_base,
            )?;
        }
        let mpath = model_path
            .or(harvest_model)
            .ok_or("synth --build-basis needs --model <model.safetensors>")?;
        let out = out_path.unwrap_or_else(|| {
            if build_trunk == "base" {
                PathBuf::from("artifacts/inkpot-basis-base-v1.safetensors")
            } else {
                PathBuf::from("artifacts/inkpot-basis-v1.safetensors")
            }
        });
        return Ok(SynthCommand::BuildBasis(BuildBasisArgs {
            model: mpath,
            base_model,
            uce_dir,
            out,
            streams_cache,
            trunk: build_trunk,
            experimental_base,
            threads,
        }));
    }

    if trunk.as_deref() == Some("base") {
        crate::serve::require_experimental_base(crate::serve::Trunk::Base, experimental_base)?;
    }
    let out_dir = out_path.ok_or("synth needs --out <char_dir>")?;
    match (spec_path.as_deref(), import_card.as_deref()) {
        (Some(_), None) | (None, Some(_)) => {}
        (Some(_), Some(_)) => {
            return Err("synth: pass either --spec or --import-card-v2, not both".into());
        }
        (None, None) => {
            return Err("synth needs --spec <spec.json> or --import-card-v2 <card.json>".into());
        }
    }
    Ok(SynthCommand::Synth(SynthArgs {
        spec: spec_path,
        import_card,
        out: out_dir,
        basis: basis_path,
        uce_dir,
        harvest_model,
        config: config_path,
        json_out,
        trunk,
        experimental_base,
        threads,
    }))
}

pub fn run_build_basis(a: &BuildBasisArgs) -> Result<bool, String> {
    if a.trunk == "base" {
        crate::serve::require_experimental_base(crate::serve::Trunk::Base, a.experimental_base)?;
        eprintln!("{}", crate::serve::BASE_TRUNK_EXPERIMENTAL_NOTICE);
    }
    let bytes = build_basis_bank(
        &a.model,
        a.base_model.as_deref(),
        a.uce_dir.as_deref(),
        &a.out,
        a.threads,
        a.streams_cache.as_deref(),
        &a.trunk,
    )?;
    println!(
        "inkpot synth: built {} basis bank {} ({:.2} MB)",
        a.trunk,
        a.out.display(),
        bytes as f64 / (1024.0 * 1024.0)
    );
    Ok(true)
}

pub fn run_synth(a: &SynthArgs) -> Result<bool, String> {
    if a.trunk.as_deref() == Some("base") {
        crate::serve::require_experimental_base(crate::serve::Trunk::Base, a.experimental_base)?;
    }
    let mut spec = match (a.spec.as_deref(), a.import_card.as_deref()) {
        (Some(sp), None) => SynthSpec::load(sp)?,
        (None, Some(cp)) => SynthSpec::import_card_v2(cp)?,
        (Some(_), Some(_)) => {
            return Err("synth: pass either --spec or --import-card-v2, not both".into());
        }
        (None, None) => {
            return Err("synth needs --spec <spec.json> or --import-card-v2 <card.json>".into());
        }
    };
    if let Some(ref forced_trunk) = a.trunk {
        spec.target_trunk = forced_trunk.clone();
    }
    if spec.target_trunk == "base" {
        crate::serve::require_experimental_base(crate::serve::Trunk::Base, a.experimental_base)?;
        eprintln!("{}", crate::serve::BASE_TRUNK_EXPERIMENTAL_NOTICE);
    }

    let bpath = a
        .basis
        .clone()
        .or_else(|| find_basis_for_trunk(&spec.target_trunk))
        .ok_or("synth: no --basis provided and no matching basis bank found")?;
    let basis_label = bpath
        .file_name()
        .and_then(|s| s.to_str())
        .map(str::to_string)
        .unwrap_or_else(|| bpath.display().to_string());

    let cfg = match a.config.as_deref() {
        Some(p) => crate::reference::config::TextConfig::load(p)?,
        None => default_text_config(),
    };
    let basis = BasisBank::load(&bpath, &cfg)?;

    let uce_loaded = match a.uce_dir.clone().or_else(resolve_default_uce_dir) {
        Some(d) => Some(UceGemma::load(&d)?),
        None => None,
    };

    let rep = synthesize_cartridge(
        &spec,
        &basis,
        uce_loaded.as_ref(),
        a.harvest_model.as_deref(),
        a.config.as_deref(),
        a.threads,
        &a.out,
    )?;

    let summary = json!({
        "id": spec.id,
        "target_trunk": spec.target_trunk,
        "basis": basis_label,
        "out_dir": rep.out_dir,
        "elapsed_ms": (rep.elapsed_ms * 10.0).round() / 10.0,
        "uce_ms": (rep.uce_ms * 10.0).round() / 10.0,
        "used_uce": rep.used_uce,
        "used_harvest": rep.used_harvest,
        "folded_turn_stem": rep.folded_turn_stem,
        "adapter_bytes": rep.adapter_bytes,
        "knobs_bytes": rep.knobs_bytes,
        "active_knobs": rep.active_knobs,
        "voice_weights": rep.voice_weights,
        "uce_tags": rep.uce_tags,
    });

    if let Some(ref jp) = a.json_out {
        if let Some(parent) = jp.parent().filter(|p| !p.as_os_str().is_empty()) {
            std::fs::create_dir_all(parent).map_err(|e| format!("{}: {e}", parent.display()))?;
        }
        std::fs::write(jp, serde_json::to_string_pretty(&summary).unwrap() + "\n")
            .map_err(|e| format!("{}: {e}", jp.display()))?;
    }

    println!(
        "inkpot synth: {} -> {} ({:.1} ms; adapter={:.1} KB, knobs={:.1} KB, trunk={}, basis={}, turn_stem={}, knobs={})",
        spec.id,
        Path::new(&rep.out_dir).display(),
        rep.elapsed_ms,
        rep.adapter_bytes as f64 / 1024.0,
        rep.knobs_bytes as f64 / 1024.0,
        spec.target_trunk,
        basis_label,
        rep.folded_turn_stem,
        rep.active_knobs.join(","),
    );
    Ok(true)
}

pub fn cli(args: &[String]) -> Result<bool, String> {
    if args.is_empty() || args.iter().any(|a| a == "-h" || a == "--help") {
        print!("{SYNTH_USAGE}");
        return Ok(true);
    }
    match parse_args(args)? {
        SynthCommand::BuildBasis(a) => run_build_basis(&a),
        SynthCommand::Synth(a) => run_synth(&a),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn find_basis_for_trunk_resolves_base_instruct_env_home_and_fallback() {
        let tmp = std::env::temp_dir().join(format!("inkpot-basis-find-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&tmp);
        let cwd = tmp.join("cwd");
        let home = tmp.join("home");
        let env_dir = tmp.join("env");
        std::fs::create_dir_all(cwd.join("artifacts")).unwrap();
        std::fs::create_dir_all(home.join(".inkpot")).unwrap();
        std::fs::create_dir_all(&env_dir).unwrap();

        let cwd_inst = cwd.join("artifacts/inkpot-basis-v1.safetensors");
        let cwd_base = cwd.join("artifacts/inkpot-basis-base-v1.safetensors");
        let home_base = home.join(".inkpot/inkpot-basis-base-v1.safetensors");
        let env_base = env_dir.join("custom-base.safetensors");
        let env_inst = env_dir.join("custom-inst.safetensors");
        std::fs::write(&cwd_inst, b"inst").unwrap();

        // 1. No base basis present -> "base" falls back cleanly to instruct basis!
        assert_eq!(
            find_basis_for_trunk_with("base", None, None, Some(home.clone()), Some(&cwd), false, true),
            Some(cwd_inst.clone())
        );
        assert_eq!(
            find_basis_for_trunk_with("instruct", None, None, Some(home.clone()), Some(&cwd), false, true),
            Some(cwd_inst.clone())
        );

        // 2. ~/.inkpot/inkpot-basis-base-v1.safetensors takes precedence over fallback for "base"
        std::fs::write(&home_base, b"home-base").unwrap();
        assert_eq!(
            find_basis_for_trunk_with("base", None, None, Some(home.clone()), Some(&cwd), false, true),
            Some(home_base.clone())
        );

        // 3. ./artifacts/inkpot-basis-base-v1.safetensors beats ~/.inkpot
        std::fs::write(&cwd_base, b"cwd-base").unwrap();
        assert_eq!(
            find_basis_for_trunk_with("base", None, None, Some(home.clone()), Some(&cwd), false, true),
            Some(cwd_base.clone())
        );

        // 4. INKPOT_BASIS_BASE / INKPOT_BASIS env overrides win
        std::fs::write(&env_base, b"env-base").unwrap();
        std::fs::write(&env_inst, b"env-inst").unwrap();
        assert_eq!(
            find_basis_for_trunk_with(
                "base",
                Some(env_base.display().to_string()),
                Some(env_inst.display().to_string()),
                Some(home.clone()),
                Some(&cwd),
                false,
                true,
            ),
            Some(env_base)
        );
        assert_eq!(
            find_basis_for_trunk_with(
                "mini",
                Some(cwd_base.display().to_string()),
                Some(env_inst.display().to_string()),
                Some(home),
                Some(&cwd),
                false,
                true,
            ),
            Some(env_inst)
        );

        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn cli_trunk_base_overrides_instruct_spec_target_trunk() {
        let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
        let spec_path = root.join("examples/characters/noir_detective/spec.json");
        let base_basis = root.join("artifacts/inkpot-basis-base-v1.safetensors");
        if !spec_path.is_file() || !base_basis.is_file() {
            return;
        }
        let tmp = std::env::temp_dir().join(format!("inkpot-m2-trunk-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&tmp);
        let out_dir = tmp.join("noir_base");
        let rep_json = tmp.join("report.json");
        let args: Vec<String> = [
            "--spec",
            spec_path.to_str().unwrap(),
            "--experimental-use-inkling-base",
            "--trunk",
            "base",
            "--out",
            out_dir.to_str().unwrap(),
            "--json",
            rep_json.to_str().unwrap(),
        ]
        .iter()
        .map(|s| s.to_string())
        .collect();
        assert!(cli(&args).unwrap());
        let rep: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(&rep_json).unwrap()).unwrap();
        assert_eq!(rep["target_trunk"], "base");
        assert_eq!(rep["folded_turn_stem"], true);
        assert_eq!(rep["basis"], "inkpot-basis-base-v1.safetensors");

        let char_json: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(out_dir.join("character.json")).unwrap())
                .unwrap();
        assert_eq!(char_json["target_trunk"], "base");

        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn experimental_base_flag_gates_synth_and_build_basis() {
        let to_args = |xs: &[&str]| -> Vec<String> { xs.iter().map(|s| s.to_string()).collect() };

        // 1. `inkpot synth --trunk base` requires `--experimental-use-inkling-base`.
        let err = parse_args(&to_args(&[
            "--spec",
            "s.json",
            "--out",
            "out_dir",
            "--trunk",
            "base",
        ]))
        .unwrap_err();
        assert_eq!(err, crate::serve::EXPERIMENTAL_BASE_REQUIRED_ERR);

        let ok = parse_args(&to_args(&[
            "--spec",
            "s.json",
            "--out",
            "out_dir",
            "--trunk",
            "base",
            "--experimental-use-inkling-base",
        ]))
        .unwrap();
        match ok {
            SynthCommand::Synth(a) => {
                assert_eq!(a.trunk.as_deref(), Some("base"));
                assert!(a.experimental_base);
            }
            SynthCommand::BuildBasis(_) => panic!("expected SynthCommand::Synth"),
        }

        // 2. `inkpot synth --build-basis --trunk base` requires `--experimental-use-inkling-base`.
        let bb_err = parse_args(&to_args(&[
            "--build-basis",
            "--model",
            "m.safetensors",
            "--trunk",
            "base",
        ]))
        .unwrap_err();
        assert_eq!(bb_err, crate::serve::EXPERIMENTAL_BASE_REQUIRED_ERR);

        let bb_ok = parse_args(&to_args(&[
            "--build-basis",
            "--model",
            "m.safetensors",
            "--trunk",
            "base",
            "--experimental-use-inkling-base",
        ]))
        .unwrap();
        match bb_ok {
            SynthCommand::BuildBasis(a) => {
                assert_eq!(a.trunk, "base");
                assert!(a.experimental_base);
            }
            SynthCommand::Synth(_) => panic!("expected SynthCommand::BuildBasis"),
        }

        let bb_inst = parse_args(&to_args(&["--build-basis", "--model", "m.safetensors"])).unwrap();
        match bb_inst {
            SynthCommand::BuildBasis(a) => {
                assert_eq!(a.trunk, "instruct");
                assert!(!a.experimental_base);
            }
            SynthCommand::Synth(_) => panic!("expected SynthCommand::BuildBasis"),
        }

        // 3. A spec with `target_trunk: "base"` fails without the flag, succeeds when overridden
        //    with `--trunk instruct`, and succeeds with `--experimental-use-inkling-base`.
        let tmp = std::env::temp_dir().join(format!("inkpot-exp-base-synth-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&tmp);
        std::fs::create_dir_all(&tmp).unwrap();
        let base_spec = tmp.join("base_spec.json");
        std::fs::write(
            &base_spec,
            r#"{
              "id": "legacy_base_test",
              "name": "Legacy Base",
              "description": "Test legacy base spec",
              "target_trunk": "base",
              "dials": {"warmth": 0.4}
            }"#,
        )
        .unwrap();

        let out_blocked = tmp.join("out_blocked");
        let spec_err = cli(&to_args(&[
            "--spec",
            base_spec.to_str().unwrap(),
            "--out",
            out_blocked.to_str().unwrap(),
        ]))
        .unwrap_err();
        assert_eq!(spec_err, crate::serve::EXPERIMENTAL_BASE_REQUIRED_ERR);

        let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
        let inst_basis = root.join("artifacts/inkpot-basis-v1.safetensors");
        if inst_basis.is_file() {
            // Overriding with `--trunk instruct` works without `--experimental-use-inkling-base`.
            let out_inst = tmp.join("out_inst");
            assert!(
                cli(&to_args(&[
                    "--spec",
                    base_spec.to_str().unwrap(),
                    "--trunk",
                    "instruct",
                    "--out",
                    out_inst.to_str().unwrap(),
                ]))
                .unwrap()
            );
            let cj: serde_json::Value = serde_json::from_str(
                &std::fs::read_to_string(out_inst.join("character.json")).unwrap(),
            )
            .unwrap();
            assert_eq!(cj["target_trunk"], "instruct");

            // Passing `--experimental-use-inkling-base` allows synthesizing the Base spec cleanly.
            let out_base = tmp.join("out_base");
            assert!(
                cli(&to_args(&[
                    "--spec",
                    base_spec.to_str().unwrap(),
                    "--experimental-use-inkling-base",
                    "--out",
                    out_base.to_str().unwrap(),
                ]))
                .unwrap()
            );
            let cj_base: serde_json::Value = serde_json::from_str(
                &std::fs::read_to_string(out_base.join("character.json")).unwrap(),
            )
            .unwrap();
            assert_eq!(cj_base["target_trunk"], "base");
        }

        let _ = std::fs::remove_dir_all(&tmp);
    }
}
