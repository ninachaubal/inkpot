//! The model's tensors as views into the mmapped file. The BF16 matrices and the experts are read in
//! place, row by row, every time they are used; only small vectors (norm weights, queries, clip
//! scales, conv taps, tensor scales) are copied out as f32.
//!
//! Names are the file's (`model.llm.…`); the mapping to mlx-lm's module names is in
//! mlx-lm `models/inkling2/checkpoint.py` (`_RENAMES`) and in docs/MODEL.md.

use crate::formats::{bf16_to_f32, decode_mxfp8_row, decode_nvfp4_row, nvfp4_global_scale};
use crate::safetensors::{Dtype, SafeTensors, TensorInfo};

use super::config::TextConfig;
use super::edit::Edit;

#[cfg(target_endian = "big")]
compile_error!("the safetensors data is little-endian and is read in place");

/// A row-major BF16 matrix in the file: `rows` × `cols`.
#[derive(Clone, Copy)]
pub struct Bf16Mat<'a> {
    pub data: &'a [u16],
    pub rows: usize,
    pub cols: usize,
}

impl Bf16Mat<'_> {
    /// The whole matrix widened to f32 (for small ones).
    pub fn to_f32(&self) -> Vec<f32> {
        self.data[..self.rows * self.cols].iter().map(|&b| bf16_to_f32(b)).collect()
    }

    pub fn row_to_f32(&self, r: usize, out: &mut [f32]) {
        let src = &self.data[r * self.cols..(r + 1) * self.cols];
        for (o, &b) in out.iter_mut().zip(src) {
            *o = bf16_to_f32(b);
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ExpertFormat {
    Nvfp4,
    Mxfp8,
}

/// One of a layer's two expert matrices (`w13`: gate and up rows interleaved, or `w2`: down), for all
/// experts: [experts, rows, cols] in NVFP4 or MXFP8.
pub struct ExpertMat<'a> {
    pub format: ExpertFormat,
    pub data: &'a [u8],
    pub scales: &'a [u8],
    pub rows: usize,
    pub cols: usize,
    /// NVFP4: each expert's tensor scale g (see `formats`); empty for MXFP8.
    pub global: Vec<f32>,
}

impl ExpertMat<'_> {
    fn row_bytes(&self) -> (usize, usize) {
        match self.format {
            ExpertFormat::Nvfp4 => (self.cols / 2, self.cols / 16),
            ExpertFormat::Mxfp8 => (self.cols, self.cols / 32),
        }
    }

    /// Decode row `r` of expert `e` into `out` (`cols` values).
    pub fn decode_row(&self, e: usize, r: usize, out: &mut [f32], e4m3: &[f32; 256]) {
        let (nb, ns) = self.row_bytes();
        let i = e * self.rows + r;
        let data = &self.data[i * nb..(i + 1) * nb];
        let scales = &self.scales[i * ns..(i + 1) * ns];
        match self.format {
            ExpertFormat::Nvfp4 => decode_nvfp4_row(data, scales, self.global[e], out),
            ExpertFormat::Mxfp8 => decode_mxfp8_row(data, scales, e4m3, out),
        }
    }
}

/// The K and V short convolutions: static taps on sliding layers, static plus input-dependent taps
/// on full-attention layers.
pub enum KvConv<'a> {
    /// `w[c·K + k]`: tap k of channel c, k = K−1 for the current token (a causal cross-correlation).
    Static(Vec<f32>),
    /// `static_w[lag·C + c]`, lag 0 = the current token; `proj` (H·K × hidden) gives the per-token
    /// taps `dyn[h·K + lag]`, shared by the C/H channels of head h.
    Dynamic { static_w: Vec<f32>, proj: Bf16Mat<'a> },
}

/// A loop controller (mlx-lm `MessageGate`): down (rank × 2·hidden, BF16), forget and gain
/// (hidden × rank; the reference casts both to f32, which is exact).
pub struct Controller<'a> {
    pub down: Bf16Mat<'a>,
    pub forget: Bf16Mat<'a>,
    pub gain: Bf16Mat<'a>,
}

pub struct Layer<'a> {
    pub index: usize,
    pub sliding: bool,
    pub heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    pub rel_len: usize,
    /// The depth-mix queries of the attention input (1 × hidden on sliding layers, 3 × hidden =
    /// q, k, v on full ones); none on layer 0.
    pub attn_query: Option<Vec<f32>>,
    pub mlp_query: Vec<f32>,
    /// Sliding layers: one input norm; full layers: q, k, v input norms.
    pub input_norms: Vec<Vec<f32>>,
    pub mlp_norm: Vec<f32>,
    pub wq: Bf16Mat<'a>,
    pub wk: Bf16Mat<'a>,
    pub wv: Bf16Mat<'a>,
    pub wr: Bf16Mat<'a>,
    pub wo: Bf16Mat<'a>,
    pub wgate: Bf16Mat<'a>,
    pub wsink: Bf16Mat<'a>,
    pub q_clip: Vec<f32>,
    pub rel_clip: Vec<f32>,
    /// d_rel × R.
    pub rel_proj: Bf16Mat<'a>,
    pub k_conv: KvConv<'a>,
    pub v_conv: KvConv<'a>,
    pub attn_post_conv: Vec<f32>,
    pub mlp_post_conv: Vec<f32>,
    /// experts × hidden; the reference casts it to f32 (exact).
    pub router: Bf16Mat<'a>,
    pub router_bias: Vec<f32>,
    pub w13: ExpertMat<'a>,
    pub w2: ExpertMat<'a>,
    /// Core layers: the q, k, v and mlp controllers.
    pub controllers: Option<[Controller<'a>; 4]>,
}

pub struct Weights<'a> {
    pub st: &'a SafeTensors,
    pub cfg: TextConfig,
    pub embed: Bf16Mat<'a>,
    pub embed_norm: Vec<f32>,
    pub layers: Vec<Layer<'a>>,
    pub final_query: Vec<f32>,
    pub norm: Vec<f32>,
    pub unembed: Bf16Mat<'a>,
    /// Per core layer i: the four message queries (q, k, v, mlp), 4 × hidden.
    pub message_queries: Vec<Vec<f32>>,
    /// W1 (`--edit`): what was replaced or deleted at load; empty without an edit.
    pub edit_log: Vec<serde_json::Value>,
    /// A1: the edit this view carries (`GpuWeights::new` places the same replacements).
    pub edit: Option<&'a Edit>,
}

/// Where the small BF16 vectors the reference copies at load come from, when not the model file
/// (M3: a pack holds raw copies of them, so a `--pack` run reads no page of the model's BF16 region).
pub trait Bf16Source: Sync {
    fn bf16_bytes(&self, name: &str) -> Option<&[u8]>;
}

struct Get<'a> {
    st: &'a SafeTensors,
    src: Option<&'a dyn Bf16Source>,
    /// W1: replacement tensors by name (`--edit`), and the names read from them.
    edit: Option<&'a Edit>,
    used: std::cell::RefCell<Vec<String>>,
}

impl<'a> Get<'a> {
    fn info(&self, name: &str) -> Result<&'a TensorInfo, String> {
        self.st.header.get(name).ok_or_else(|| format!("tensor {name} is not in the file"))
    }

    fn shaped(&self, name: &str, dtype: &[Dtype], shape: &[usize]) -> Result<&'a TensorInfo, String> {
        let t = self.info(name)?;
        let s: Vec<usize> = t.shape.iter().map(|&d| d as usize).collect();
        if !dtype.contains(&t.dtype) || s != shape {
            return Err(format!("{name}: {} {:?}, expected {:?} {shape:?}", t.dtype, t.shape, dtype));
        }
        Ok(t)
    }

    fn bf16(&self, name: &str, rows: usize, cols: usize) -> Result<Bf16Mat<'a>, String> {
        self.bf16_shaped(name, &[rows, cols], rows, cols)
    }

    fn bf16_shaped(&self, name: &str, shape: &[usize], rows: usize, cols: usize) -> Result<Bf16Mat<'a>, String> {
        let t = self.shaped(name, &[Dtype::BF16], shape)?;
        if let Some(r) = self.edit.and_then(|e| e.replace.get(name)) {
            self.used.borrow_mut().push(name.to_string());
            return Ok(Bf16Mat { data: r.bf16.ok_or(format!("{name}: the replacement is not BF16"))?, rows, cols });
        }
        let bytes = self.st.bytes(t);
        // SAFETY: u16 has no invalid bit patterns; the prefix/suffix check rejects misalignment.
        let (pre, data, post) = unsafe { bytes.align_to::<u16>() };
        if !pre.is_empty() || !post.is_empty() {
            return Err(format!("{name}: not 2-byte aligned in the file"));
        }
        Ok(Bf16Mat { data, rows, cols })
    }

    /// A small tensor copied out as f32 (BF16 widened exactly, F32 as stored).
    fn vec(&self, name: &str, shape: &[usize]) -> Result<Vec<f32>, String> {
        let t = self.shaped(name, &[Dtype::BF16, Dtype::F32], shape)?;
        let edited = self.edit.and_then(|e| e.replace.get(name)).map(|r| r.bytes);
        if edited.is_some() {
            self.used.borrow_mut().push(name.to_string());
        }
        let b = match (t.dtype, self.src.and_then(|s| s.bf16_bytes(name))) {
            _ if edited.is_some() => edited.unwrap(),
            (Dtype::BF16, Some(b)) if b.len() as u64 == t.nbytes() => b,
            (Dtype::BF16, Some(_)) => return Err(format!("{name}: the pack's copy has another size than the file's")),
            _ => self.st.bytes(t),
        };
        Ok(match t.dtype {
            Dtype::BF16 => b.chunks_exact(2).map(|c| bf16_to_f32(u16::from_le_bytes([c[0], c[1]]))).collect(),
            _ => b.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect(),
        })
    }

    fn experts(&self, prefix: &str, n_experts: usize, rows: usize, cols: usize) -> Result<ExpertMat<'a>, String> {
        let w = self.info(prefix)?;
        let format = match w.dtype {
            Dtype::U8 => ExpertFormat::Nvfp4,
            Dtype::F8E4M3 => ExpertFormat::Mxfp8,
            d => return Err(format!("{prefix}: dtype {d} is neither NVFP4 codes (U8) nor MXFP8 values (F8_E4M3)")),
        };
        let (data, scales, global) = match format {
            ExpertFormat::Nvfp4 => {
                let d = self.shaped(prefix, &[Dtype::U8], &[n_experts, rows, cols / 2])?;
                let s = self.shaped(&format!("{prefix}_scale"), &[Dtype::F8E4M3], &[n_experts, rows, cols / 16])?;
                let amax = self.vec(&format!("{prefix}_amax"), &[n_experts])?;
                let den = self.vec(&format!("{prefix}_outer_scale_denominator"), &[1])?[0];
                let g = amax.iter().map(|&a| nvfp4_global_scale(a, den)).collect();
                (self.st.bytes(d), self.st.bytes(s), g)
            }
            ExpertFormat::Mxfp8 => {
                let d = self.shaped(prefix, &[Dtype::F8E4M3], &[n_experts, rows, cols])?;
                let s = self.shaped(&format!("{prefix}_scale"), &[Dtype::U8], &[n_experts, rows, cols / 32])?;
                (self.st.bytes(d), self.st.bytes(s), Vec::new())
            }
        };
        Ok(ExpertMat { format, data, scales, rows, cols, global })
    }
}

impl<'a> Weights<'a> {
    pub fn new(st: &'a SafeTensors, cfg: TextConfig) -> Result<Weights<'a>, String> {
        Self::with_source(st, cfg, None)
    }

    /// As `new`, the small BF16 vectors from `src` where it has them (a pack's raw copies).
    pub fn with_source(st: &'a SafeTensors, cfg: TextConfig, src: Option<&'a dyn Bf16Source>) -> Result<Weights<'a>, String> {
        Self::build(st, cfg, src, None)
    }

    /// W1: as `new`, with an edit's replacement tensors and gate deletions applied in private memory.
    pub fn with_edit(st: &'a SafeTensors, cfg: TextConfig, edit: &'a Edit) -> Result<Weights<'a>, String> {
        edit.check_against(st)?;
        let w = Self::build(st, cfg, None, Some(edit))?;
        Ok(w)
    }

    /// A1: as `with_source`, with an edit's replacement tensors (`inkpot run` and `serve --edit`; the engine's
    /// weights take the edit from this view, so the two cannot disagree).
    pub fn with_source_edit(st: &'a SafeTensors, cfg: TextConfig, src: Option<&'a dyn Bf16Source>, edit: Option<&'a Edit>) -> Result<Weights<'a>, String> {
        if let Some(e) = edit {
            e.check_against(st)?;
        }
        Self::build(st, cfg, src, edit)
    }

    fn build(st: &'a SafeTensors, cfg: TextConfig, src: Option<&'a dyn Bf16Source>, edit: Option<&'a Edit>) -> Result<Weights<'a>, String> {
        let g = Get { st, src, edit, used: Default::default() };
        let mut edit_log = Vec::new();
        let c = &cfg;
        let d = c.hidden;
        let mut layers = Vec::with_capacity(c.n_layers);
        for i in 0..c.n_layers {
            let p = format!("model.llm.layers.{i}.");
            let (heads, kv_heads, hd) = c.attn_dims(i);
            let sliding = c.local[i];
            let r = c.rel_len(i);
            let kvd = kv_heads * hd;
            let attn_query = if i == 0 {
                None
            } else {
                let name = format!("model.llm.attn_res.attn_queries.{}", i - 1);
                Some(if sliding { g.vec(&name, &[d])? } else { g.vec(&name, &[3, d])? })
            };
            let input_norms = if sliding {
                vec![g.vec(&format!("{p}attn_norm.weight"), &[d])?]
            } else {
                ["q", "k", "v"].iter().map(|x| g.vec(&format!("{p}{x}_input_norm.weight"), &[d])).collect::<Result<_, _>>()?
            };
            let conv = |which: &str| -> Result<KvConv<'a>, String> {
                if sliding {
                    Ok(KvConv::Static(g.vec(&format!("{p}attn.{which}_sconv.weight"), &[kvd, 1, c.conv_k])?))
                } else {
                    Ok(KvConv::Dynamic {
                        static_w: g.vec(&format!("{p}attn.{which}_sconv.static_w"), &[c.conv_k, kvd])?,
                        proj: g.bf16(&format!("{p}attn.{which}_sconv.weight_proj"), kv_heads * c.conv_k, d)?,
                    })
                }
            };
            let controllers = if c.in_core(i) {
                let ctl = |name: &str| -> Result<Controller<'a>, String> {
                    let q = format!("{p}controllers.{name}.");
                    Ok(Controller {
                        down: g.bf16(&format!("{q}down_weight"), c.gate_rank, 2 * d)?,
                        forget: g.bf16(&format!("{q}forget_weight"), d, c.gate_rank)?,
                        gain: g.bf16(&format!("{q}gain_weight"), d, c.gate_rank)?,
                    })
                };
                Some([ctl("attn")?, ctl("k")?, ctl("v")?, ctl("mlp")?])
            } else {
                None
            };
            layers.push(Layer {
                index: i,
                sliding,
                heads,
                kv_heads,
                head_dim: hd,
                rel_len: r,
                attn_query,
                mlp_query: g.vec(&format!("model.llm.attn_res.mlp_queries.{i}"), &[d])?,
                input_norms,
                mlp_norm: g.vec(&format!("{p}mlp_norm.weight"), &[d])?,
                wq: g.bf16(&format!("{p}attn.wq_du.weight"), heads * hd, d)?,
                wk: g.bf16(&format!("{p}attn.wk_dv.weight"), kvd, d)?,
                wv: g.bf16(&format!("{p}attn.wv_dv.weight"), kvd, d)?,
                wr: g.bf16(&format!("{p}attn.wr_du.weight"), heads * c.d_rel, d)?,
                wo: g.bf16(&format!("{p}attn.wo_ud.weight"), d, heads * hd)?,
                wgate: g.bf16(&format!("{p}attn.gate_attn.weight"), heads * hd, d)?,
                wsink: g.bf16(&format!("{p}attn.attn_sink_proj.weight"), heads, d)?,
                q_clip: g.vec(&format!("{p}attn.q_l2_clip.scale"), &[heads, hd])?,
                rel_clip: g.vec(&format!("{p}attn.rel_l2_clip.scale"), &[heads, c.d_rel])?,
                rel_proj: g.bf16(&format!("{p}attn.rel_logits_proj.proj"), c.d_rel, r)?,
                k_conv: conv("k")?,
                v_conv: conv("v")?,
                attn_post_conv: g.vec(&format!("{p}attn_sconv.weight"), &[d, 1, c.conv_k])?,
                mlp_post_conv: g.vec(&format!("{p}mlp_sconv.weight"), &[d, 1, c.conv_k])?,
                router: g.bf16(&format!("{p}mlp.gate.weight"), c.n_experts, d)?,
                router_bias: g.vec(&format!("{p}mlp.gate.bias"), &[c.n_experts])?,
                w13: {
                    let mut w13 = g.experts(&format!("{p}mlp.experts.w13_weight"), c.n_experts, 2 * c.intermediate, d)?;
                    if let Some(mask) = edit.and_then(|e| e.gate_delete.get(&i)) {
                        let (data, mut log) = super::edit::delete_gate(&w13, c.n_experts, mask)?;
                        log["layer"] = serde_json::json!(i);
                        edit_log.push(log);
                        w13.data = data;
                    }
                    w13
                },
                w2: g.experts(&format!("{p}mlp.experts.w2_weight"), c.n_experts, d, c.intermediate)?,
                controllers,
            });
        }
        // The checkpoint has [query, mlp] rows and [key, value] rows per core layer; the reference
        // reorders them to (q, k, v, mlp) (checkpoint.py `sanitize`).
        let nc = c.n_core();
        let q = g.vec("model.llm.middle_cycle_cross_pass_queries", &[2 * nc, d])?;
        let kv = g.vec("model.llm.middle_cycle_cross_pass_kv_queries", &[2 * nc, d])?;
        let message_queries = (0..nc)
            .map(|i| {
                let row = |m: &Vec<f32>, j: usize| m[(2 * i + j) * d..(2 * i + j + 1) * d].to_vec();
                [row(&q, 0), row(&kv, 0), row(&kv, 1), row(&q, 1)].concat()
            })
            .collect();
        let (embed, unembed) = (g.bf16("model.llm.embed.weight", c.vocab, d)?, g.bf16("model.llm.unembed.weight", c.vocab, d)?);
        let embed_norm = g.vec("model.llm.embed_norm.weight", &[d])?;
        let final_query = g.vec("model.llm.attn_res.output_query", &[d])?;
        let norm = g.vec("model.llm.norm.weight", &[d])?;
        if let Some(e) = edit {
            let used = g.used.borrow();
            let mut unused: Vec<&String> = e.replace.keys().filter(|n| !used.contains(n)).collect();
            unused.sort();
            if !unused.is_empty() {
                return Err(format!("--edit: the reference never reads {unused:?}"));
            }
            if let Some(l) = e.gate_delete.keys().find(|&&l| l >= c.n_layers) {
                return Err(format!("--edit: gate_delete layer {l} is not a layer"));
            }
            let mut names: Vec<&String> = used.iter().collect();
            names.sort();
            edit_log.push(serde_json::json!({"replaced": names, "replacement_bytes": e.changed_bytes(st)}));
        }
        Ok(Weights {
            embed,
            embed_norm,
            layers,
            final_query,
            norm,
            unembed,
            message_queries,
            edit_log,
            edit,
            st,
            cfg,
        })
    }
}
