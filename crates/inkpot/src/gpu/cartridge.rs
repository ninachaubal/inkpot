//! Metal GPU buffers & runtime active plan for low-rank character cartridges and live knobs.
//!
//! Each `Cartridge`'s factor tensors (BF16 or F32) are packed into a single 16-byte-aligned Metal
//! `Buffer` (`~1.5 MB` for `knobs.safetensors`, `~650 KB` for `vllm_warm_pushback`). Activating a
//! character with per-request knob multipliers clones only the `MTLBuffer` handle (0 bytes copied,
//! 0 ms) and returns a layer-indexed `GpuActiveAdapter`.

use std::collections::{BTreeMap, HashMap};

use crate::cartridge::{
    Cartridge, CharacterManifest, FactorData, LoraPair, MAX_KNOB_MAGNITUDE, Registry, Target,
    VariantId, compute_variant_key, effective_knob_multiplier,
};
use crate::metal::{self, Buffer, Gpu};

/// Maximum supported LoRA rank per individual term (matches threadgroup buffer size in `lora.metal`).
pub const LORA_MAX_RANK: usize = 512;

#[derive(Clone, Copy, Debug)]
pub struct GpuLoraPair {
    pub a_off: usize,
    pub a_f32: bool,
    pub b_off: usize,
    pub b_f32: bool,
    pub rank: usize,
    pub in_dim: usize,
    pub out_dim: usize,
    pub base_scale: f32,
}

#[derive(Clone, Copy, Debug)]
pub struct GpuActiveTerm {
    pub pair: GpuLoraPair,
    pub scale: f32,
}

#[derive(Clone, Debug, Default)]
pub struct GpuLayerAdapter {
    pub wq: Vec<GpuActiveTerm>,
    pub wk: Vec<GpuActiveTerm>,
    pub wv: Vec<GpuActiveTerm>,
    pub wr: Vec<GpuActiveTerm>,
    pub wo: Vec<GpuActiveTerm>,
    pub wgate: Vec<GpuActiveTerm>,
    pub wsink: Vec<GpuActiveTerm>,
    pub k_conv_proj: Vec<GpuActiveTerm>,
    pub v_conv_proj: Vec<GpuActiveTerm>,
    pub ctl_down: [Vec<GpuActiveTerm>; 4],
    pub ctl_forget: [Vec<GpuActiveTerm>; 4],
    pub ctl_gain: [Vec<GpuActiveTerm>; 4],
    pub router: Vec<GpuActiveTerm>,
}

impl GpuLayerAdapter {
    fn push(&mut self, target: Target, term: GpuActiveTerm) {
        match target {
            Target::AttnWq => self.wq.push(term),
            Target::AttnWk => self.wk.push(term),
            Target::AttnWv => self.wv.push(term),
            Target::AttnWr => self.wr.push(term),
            Target::AttnWo => self.wo.push(term),
            Target::AttnGate => self.wgate.push(term),
            Target::AttnSink => self.wsink.push(term),
            Target::AttnKConvProj => self.k_conv_proj.push(term),
            Target::AttnVConvProj => self.v_conv_proj.push(term),
            Target::CtrlDown(s) => self.ctl_down[s.index()].push(term),
            Target::CtrlForget(s) => self.ctl_forget[s.index()].push(term),
            Target::CtrlGain(s) => self.ctl_gain[s.index()].push(term),
            Target::MlpRouter => self.router.push(term),
        }
    }

    #[inline]
    pub fn terms(&self, target: Target) -> &[GpuActiveTerm] {
        match target {
            Target::AttnWq => &self.wq,
            Target::AttnWk => &self.wk,
            Target::AttnWv => &self.wv,
            Target::AttnWr => &self.wr,
            Target::AttnWo => &self.wo,
            Target::AttnGate => &self.wgate,
            Target::AttnSink => &self.wsink,
            Target::AttnKConvProj => &self.k_conv_proj,
            Target::AttnVConvProj => &self.v_conv_proj,
            Target::CtrlDown(s) => &self.ctl_down[s.index()],
            Target::CtrlForget(s) => &self.ctl_forget[s.index()],
            Target::CtrlGain(s) => &self.ctl_gain[s.index()],
            Target::MlpRouter => &self.router,
        }
    }
}

/// Active GPU low-rank adapter for one forward pass / request (cheap to construct per request).
#[derive(Clone)]
pub struct GpuActiveAdapter {
    pub buf: Buffer,
    pub character_id: String,
    pub variant_key: u64,
    pub variant_id: VariantId,
    pub effective_knobs: BTreeMap<String, f32>,
    pub layers: Vec<GpuLayerAdapter>,
    pub total_terms: usize,
}

impl GpuActiveAdapter {
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.total_terms == 0
    }

    #[inline]
    pub fn terms(&self, layer: usize, target: Target) -> &[GpuActiveTerm] {
        if self.total_terms == 0 {
            &[]
        } else {
            self.layers[layer].terms(target)
        }
    }
}

/// One character cartridge resident in a single compact Metal buffer.
pub struct GpuCartridge {
    pub buf: Buffer,
    pub bytes: usize,
    pub manifest: CharacterManifest,
    pub base_terms: BTreeMap<(usize, Target), Vec<GpuLoraPair>>,
    pub knobs: BTreeMap<String, BTreeMap<(usize, Target), GpuLoraPair>>,
    pub n_layers: usize,
    pub has_tier_b: bool,
}

fn align16(n: usize) -> usize {
    (n + 15) & !15
}

impl GpuCartridge {
    pub fn upload(gpu: &Gpu, cart: &Cartridge) -> Result<GpuCartridge, String> {
        let mut blob: Vec<u8> = Vec::with_capacity(cart.param_bytes() + 256);
        let mut pack_pair = |p: &LoraPair| -> Result<GpuLoraPair, String> {
            if p.rank > LORA_MAX_RANK {
                return Err(format!(
                    "cartridge {:?}: rank {} exceeds GPU kernel limit {LORA_MAX_RANK}",
                    cart.manifest.id, p.rank
                ));
            }
            let a_off = align16(blob.len());
            blob.resize(a_off, 0u8);
            let a_f32 = matches!(p.a, FactorData::F32(_));
            blob.extend_from_slice(&p.a.as_le_bytes());

            let b_off = align16(blob.len());
            blob.resize(b_off, 0u8);
            let b_f32 = matches!(p.b, FactorData::F32(_));
            blob.extend_from_slice(&p.b.as_le_bytes());

            Ok(GpuLoraPair {
                a_off,
                a_f32,
                b_off,
                b_f32,
                rank: p.rank,
                in_dim: p.in_dim,
                out_dim: p.out_dim,
                base_scale: p.base_scale,
            })
        };

        let mut base_terms: BTreeMap<(usize, Target), Vec<GpuLoraPair>> = BTreeMap::new();
        for (&key, pairs) in &cart.base_terms {
            let mut v = Vec::with_capacity(pairs.len());
            for p in pairs {
                v.push(pack_pair(p)?);
            }
            base_terms.insert(key, v);
        }

        let mut knobs: BTreeMap<String, BTreeMap<(usize, Target), GpuLoraPair>> = BTreeMap::new();
        for (kname, map) in &cart.knobs {
            let mut gmap = BTreeMap::new();
            for (&key, p) in map {
                gmap.insert(key, pack_pair(p)?);
            }
            knobs.insert(kname.clone(), gmap);
        }

        let bytes = blob.len().max(16);
        let buf = gpu.buffer(bytes)?;
        if !blob.is_empty() {
            metal::buffer_slice_mut::<u8>(&buf, blob.len()).copy_from_slice(&blob);
        }

        Ok(GpuCartridge {
            buf,
            bytes: blob.len(),
            manifest: cart.manifest.clone(),
            base_terms,
            knobs,
            n_layers: cart.n_layers,
            has_tier_b: cart.has_tier_b,
        })
    }

    pub fn resolve_knobs(&self, overrides: &BTreeMap<String, f32>) -> Result<BTreeMap<String, f32>, String> {
        let mut eff = self.manifest.default_knobs.clone();
        for (k, &v) in overrides {
            if !v.is_finite() || v.abs() > MAX_KNOB_MAGNITUDE {
                return Err(format!(
                    "knob {k:?} must be a finite number in [-{MAX_KNOB_MAGNITUDE}, {MAX_KNOB_MAGNITUDE}], got {v}"
                ));
            }
            if !self.knobs.contains_key(k) {
                let avail: Vec<&str> = self.knobs.keys().map(String::as_str).collect();
                return Err(format!(
                    "unknown knob {k:?} for character {:?} (available knobs: {avail:?})",
                    self.manifest.id
                ));
            }
            eff.insert(k.clone(), v);
        }
        Ok(eff)
    }

    pub fn activate(&self, overrides: &BTreeMap<String, f32>) -> Result<GpuActiveAdapter, String> {
        let effective_knobs = self.resolve_knobs(overrides)?;
        let mut layers: Vec<GpuLayerAdapter> = (0..self.n_layers).map(|_| GpuLayerAdapter::default()).collect();
        let mut total_terms = 0usize;
        let mut has_active_base = false;

        for (&(layer, target), pairs) in &self.base_terms {
            for &p in pairs {
                if p.base_scale != 0.0 {
                    layers[layer].push(target, GpuActiveTerm { pair: p, scale: p.base_scale });
                    total_terms += 1;
                    has_active_base = true;
                }
            }
        }

        let mut active_knobs: BTreeMap<String, f32> = BTreeMap::new();
        for (kname, &mult) in &effective_knobs {
            if mult == 0.0 {
                continue;
            }
            if let Some(map) = self.knobs.get(kname) {
                for (&(layer, target), &p) in map {
                    let eff = effective_knob_multiplier(kname, target, mult) * p.base_scale;
                    if eff != 0.0 {
                        layers[layer].push(target, GpuActiveTerm { pair: p, scale: eff });
                        total_terms += 1;
                    }
                }
                active_knobs.insert(kname.clone(), mult);
            }
        }

        let (variant_key, variant_id) = if total_terms == 0 {
            (0, VariantId::base())
        } else {
            let vid = VariantId::from_active(
                &self.manifest.id,
                has_active_base.then_some(self.manifest.scale),
                &active_knobs,
            );
            let vk = compute_variant_key(
                &self.manifest.id,
                has_active_base.then_some(self.manifest.scale),
                &active_knobs,
            );
            (vk, vid)
        };

        Ok(GpuActiveAdapter {
            buf: self.buf.clone(),
            character_id: self.manifest.id.clone(),
            variant_key,
            variant_id,
            effective_knobs,
            layers,
            total_terms,
        })
    }
}

/// GPU-uploaded mirror of `crate::cartridge::Registry` for multi-character `inkpot serve`.
pub struct GpuRegistry {
    pub by_id: HashMap<String, GpuCartridge>,
}

impl GpuRegistry {
    pub fn upload(gpu: &Gpu, reg: &Registry) -> Result<GpuRegistry, String> {
        let mut by_id = HashMap::with_capacity(reg.characters.len());
        for (id, cart) in &reg.characters {
            by_id.insert(id.clone(), GpuCartridge::upload(gpu, cart)?);
        }
        Ok(GpuRegistry { by_id })
    }

    pub fn total_bytes(&self) -> usize {
        self.by_id.values().map(|c| c.bytes).sum()
    }
}
