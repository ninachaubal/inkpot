//! The model's tensors for the GPU: where each one lives in the no-copy Metal buffers that wrap the
//! mmapped file. Nothing is copied or decoded here: a kernel gets a tensor's buffer and byte offset
//! and reads it as released (BF16 in place; NVFP4 and MXFP8 decoded inside the kernel that uses
//! them). The one table we make is each NVFP4 matrix's per-expert scale gs = g / 2688 (128 floats
//! per matrix), formed exactly as the reference's decoder forms it.
//!
//! The file is wrapped as one buffer per run of text tensors: the vision tower (`model.visual.*`)
//! is one contiguous block in the middle of the file and is left out (DESIGN.md Decided 5: it is
//! never mapped into use), so the real file gives two buffers, around it.
//!
//! M3, with a pack (`crate::pack`): every BF16 tensor of the text model comes from the pack instead,
//! the large matrices coded with drinkme's BF16 codec (a `T` with `px`, decoded inside the kernels,
//! shaders/pack.metal) and the small vectors as raw copies. The model file is then wrapped only
//! around the tensors the pack does not hold (the F32 vectors and the experts), so its BF16 region
//! is in no buffer: Metal never makes it resident.

use objc2_metal::MTLBuffer;

use crate::metal::{Buffer, Gpu};
use crate::reference::config::TextConfig;
use crate::reference::edit::Edit;
use crate::reference::weights::{ExpertFormat, KvConv, Weights};
use crate::safetensors::{Dtype, SafeTensors};

/// The VM page on this Mac (arm64 macOS): no-copy buffers start and end on one.
pub const PAGE: usize = 16384;

/// A tensor (or a part of one) in weight buffer `buf`, at byte `off` of it. `px`: a BF16 matrix
/// coded in the pack; `buf`/`off`/`bytes` are then its region (palette, directory, streams).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct T {
    pub buf: usize,
    pub off: usize,
    pub bytes: usize,
    pub px: Option<Px>,
}

/// A coded matrix's shape: `rows` × `cols` in segments of `seg` columns; `payload` the bytes a full
/// read takes (drinkme's: palette, directory and streams).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Px {
    pub rows: usize,
    pub cols: usize,
    pub seg: usize,
    pub payload: usize,
}

impl T {
    pub fn sub(&self, off: usize, bytes: usize) -> T {
        assert!(off + bytes <= self.bytes, "sub-tensor out of range");
        assert!(self.px.is_none(), "a sub-tensor of a coded matrix");
        T { buf: self.buf, off: self.off + off, bytes, px: None }
    }

    /// The bytes a kernel reads to read all of it.
    pub fn read_bytes(&self) -> usize {
        self.px.map_or(self.bytes, |p| p.payload)
    }
}

pub struct Experts {
    pub format: ExpertFormat,
    pub data: T,
    pub scales: T,
    /// NVFP4: the offset (floats) of this matrix's 128 gs values in `GpuWeights::gs`.
    pub gs: u32,
    /// Bytes one expert's matrix (data + scales) occupies; for the read accounting.
    pub expert_bytes: usize,
}

pub enum Conv {
    Static(T),
    Dynamic { static_w: T, proj: T },
}

pub struct Ctl {
    pub down: T,
    pub forget: T,
    pub gain: T,
}

pub struct GLayer {
    /// The attention depth-mix queries (F32): one, or q, k, v on full layers; none on layer 0.
    pub attn_query: Vec<T>,
    pub mlp_query: T,
    pub input_norms: Vec<T>,
    pub mlp_norm: T,
    pub wq: T,
    pub wk: T,
    pub wv: T,
    pub wr: T,
    pub wo: T,
    pub wgate: T,
    pub wsink: T,
    pub q_clip: T,
    pub rel_clip: T,
    pub rel_proj: T,
    pub k_conv: Conv,
    pub v_conv: Conv,
    pub attn_post_conv: T,
    pub mlp_post_conv: T,
    pub router: T,
    pub router_bias: T,
    pub w13: Experts,
    pub w2: Experts,
    pub controllers: Option<[Ctl; 4]>,
}

pub struct GpuWeights {
    /// The no-copy buffers, and the file range [start, start + len) each one wraps (the model's;
    /// with a pack, its data region is the last buffer, `pack_buf`).
    pub bufs: Vec<Buffer>,
    pub ranges: Vec<(usize, usize)>,
    pub pack_buf: Option<usize>,
    pub embed: T,
    pub embed_norm: T,
    pub layers: Vec<GLayer>,
    pub final_query: T,
    pub norm: T,
    pub unembed: T,
    /// Per core layer: the four message queries (q, k, v, mlp), F32 rows of the two message tensors.
    pub message_queries: Vec<[T; 4]>,
    /// gs = g / 2688 per expert, for every NVFP4 matrix.
    pub gs: Buffer,
    pub gs_values: Vec<f32>,
}

pub use crate::wrap::{text_ranges, unpacked_ranges};

struct Look<'a> {
    st: &'a SafeTensors,
    ranges: &'a [(usize, usize)],
    pack: Option<(&'a crate::pack::Pack, usize)>,
    /// A1 (`--edit`): the replacement tensors, each raw in its own buffer (gpu/edit.rs).
    edit: Option<&'a super::edit::Placed>,
}

impl Look<'_> {
    fn t(&self, name: &str) -> Result<T, String> {
        let info = self.st.header.get(name).ok_or_else(|| format!("tensor {name} is not in the file"))?;
        if let Some(t) = self.edit.and_then(|e| e.get(name)) {
            return Ok(t);
        }
        if let Some((pk, buf)) = self.pack.filter(|_| crate::pack::is_text_bf16(info)) {
            let e = pk.get(name).ok_or_else(|| format!("{name} is not in the pack {}", pk.path.display()))?;
            let px = e.layout.map(|l| Px { rows: l.rows, cols: l.cols, seg: l.seg, payload: e.payload });
            return Ok(T { buf, off: e.offset, bytes: e.bytes, px });
        }
        let abs = self.st.header.data_start as usize + info.begin as usize;
        let bytes = info.nbytes() as usize;
        let align = match info.dtype {
            Dtype::F32 => 4,
            _ => 16,
        };
        if abs % align != 0 {
            return Err(format!("{name}: at file offset {abs}, not {align}-byte aligned"));
        }
        let (buf, &(start, _)) = self
            .ranges
            .iter()
            .enumerate()
            .find(|&(_, &(s, l))| abs >= s && abs + bytes <= s + l)
            .ok_or_else(|| format!("{name} is in no wrapped range"))?;
        Ok(T { buf, off: abs - start, bytes, px: None })
    }
}

impl GpuWeights {
    /// `w` is the reference's view of the same file: it has checked every name, shape and dtype.
    /// `pack`: its BF16 tensors come from the pack (`Pack::check_model` has matched it to `st`).
    /// `edit` (A1): its replacement tensors, raw in buffers of their own; `w` must carry the same edit.
    pub fn new(gpu: &Gpu, st: &SafeTensors, w: &Weights, pack: Option<&crate::pack::Pack>, edit: Option<&Edit>) -> Result<GpuWeights, String> {
        if edit.map(|e| e as *const Edit) != w.edit.map(|e| e as *const Edit) {
            return Err("--edit: the reference view and the GPU weights carry a different edit".into());
        }
        let c: &TextConfig = &w.cfg;
        let d = c.hidden;
        let ranges = match pack {
            Some(_) => unpacked_ranges(st),
            None => text_ranges(st)?,
        };
        let max = gpu.info().max_buffer_length as usize;
        let mut bufs = Vec::new();
        for &(start, len) in &ranges {
            if len > max {
                return Err(format!("a weight range of {len} B exceeds maxBufferLength {max}"));
            }
            let ptr = std::ptr::NonNull::new(st.map.as_ptr().wrapping_add(start) as *mut std::ffi::c_void).unwrap();
            // SAFETY: page-aligned (the mapping starts on a page, `start` is a multiple of PAGE),
            // whole pages of a live mapping (the last page past the file's end is mapped by the
            // kernel), and the mapping (`st`) outlives the engine that holds these buffers.
            let b = unsafe { gpu.buffer_no_copy(ptr, len)? };
            assert_eq!(crate::metal::buffer_slice::<u8>(&b, 1).as_ptr(), st.map.as_ptr().wrapping_add(start), "the buffer must alias the file's pages");
            bufs.push(b);
        }
        let pack_buf = match pack {
            Some(pk) => {
                let len = pk.data_len;
                if len > max {
                    return Err(format!("the pack's data region of {len} B exceeds maxBufferLength {max}"));
                }
                let base = pk.map.as_ptr().wrapping_add(crate::pack::DATA_START);
                let ptr = std::ptr::NonNull::new(base as *mut std::ffi::c_void).unwrap();
                // SAFETY: DATA_START is a page multiple of a page-aligned mapping and the data region
                // is page-rounded inside the file; the pack (`pk`) outlives the engine.
                let b = unsafe { gpu.buffer_no_copy(ptr, len)? };
                assert_eq!(crate::metal::buffer_slice::<u8>(&b, 1).as_ptr(), base, "the buffer must alias the pack's pages");
                bufs.push(b);
                Some(bufs.len() - 1)
            }
            None => None,
        };
        let placed = edit.map(|e| super::edit::Placed::new(gpu, e, &mut bufs)).transpose()?;
        let lk = Look { st, ranges: &ranges, pack: pack.zip(pack_buf), edit: placed.as_ref() };
        let t = |n: &str| lk.t(n);
        let mut gs_values: Vec<f32> = Vec::new();
        let mut layers = Vec::with_capacity(c.n_layers);
        for (i, rl) in w.layers.iter().enumerate() {
            let p = format!("model.llm.layers.{i}.");
            let attn_query = if i == 0 {
                vec![]
            } else {
                let q = t(&format!("model.llm.attn_res.attn_queries.{}", i - 1))?;
                let nq = q.bytes / (4 * d);
                (0..nq).map(|j| q.sub(j * 4 * d, 4 * d)).collect()
            };
            let input_norms = if rl.sliding {
                vec![t(&format!("{p}attn_norm.weight"))?]
            } else {
                ["q", "k", "v"].iter().map(|x| t(&format!("{p}{x}_input_norm.weight"))).collect::<Result<_, _>>()?
            };
            let conv = |which: &str, k: &KvConv| -> Result<Conv, String> {
                Ok(match k {
                    KvConv::Static(_) => Conv::Static(t(&format!("{p}attn.{which}_sconv.weight"))?),
                    KvConv::Dynamic { .. } => Conv::Dynamic {
                        static_w: t(&format!("{p}attn.{which}_sconv.static_w"))?,
                        proj: t(&format!("{p}attn.{which}_sconv.weight_proj"))?,
                    },
                })
            };
            let mut experts = |name: &str, m: &crate::reference::weights::ExpertMat| -> Result<Experts, String> {
                let data = t(&format!("{p}mlp.experts.{name}_weight"))?;
                let scales = t(&format!("{p}mlp.experts.{name}_weight_scale"))?;
                let gs = gs_values.len() as u32;
                if m.format == ExpertFormat::Nvfp4 {
                    // The reference's decoder: gs = g / 2688 (formats::decode_nvfp4_row).
                    gs_values.extend(m.global.iter().map(|&g| g / 2688.0f32));
                }
                let ne = c.n_experts;
                Ok(Experts { format: m.format, data, scales, gs, expert_bytes: (data.bytes + scales.bytes) / ne })
            };
            let w13 = experts("w13", &rl.w13)?;
            let w2 = experts("w2", &rl.w2)?;
            let controllers = if c.in_core(i) {
                let ctl = |n: &str| -> Result<Ctl, String> {
                    let q = format!("{p}controllers.{n}.");
                    Ok(Ctl { down: t(&format!("{q}down_weight"))?, forget: t(&format!("{q}forget_weight"))?, gain: t(&format!("{q}gain_weight"))? })
                };
                Some([ctl("attn")?, ctl("k")?, ctl("v")?, ctl("mlp")?])
            } else {
                None
            };
            layers.push(GLayer {
                attn_query,
                mlp_query: t(&format!("model.llm.attn_res.mlp_queries.{i}"))?,
                input_norms,
                mlp_norm: t(&format!("{p}mlp_norm.weight"))?,
                wq: t(&format!("{p}attn.wq_du.weight"))?,
                wk: t(&format!("{p}attn.wk_dv.weight"))?,
                wv: t(&format!("{p}attn.wv_dv.weight"))?,
                wr: t(&format!("{p}attn.wr_du.weight"))?,
                wo: t(&format!("{p}attn.wo_ud.weight"))?,
                wgate: t(&format!("{p}attn.gate_attn.weight"))?,
                wsink: t(&format!("{p}attn.attn_sink_proj.weight"))?,
                q_clip: t(&format!("{p}attn.q_l2_clip.scale"))?,
                rel_clip: t(&format!("{p}attn.rel_l2_clip.scale"))?,
                rel_proj: t(&format!("{p}attn.rel_logits_proj.proj"))?,
                k_conv: conv("k", &rl.k_conv)?,
                v_conv: conv("v", &rl.v_conv)?,
                attn_post_conv: t(&format!("{p}attn_sconv.weight"))?,
                mlp_post_conv: t(&format!("{p}mlp_sconv.weight"))?,
                router: t(&format!("{p}mlp.gate.weight"))?,
                router_bias: t(&format!("{p}mlp.gate.bias"))?,
                w13,
                w2,
                controllers,
            });
        }
        // The checkpoint's [query, mlp] and [key, value] rows per core layer, in the reference's
        // order (q, k, v, mlp): checkpoint.py `sanitize`.
        let (mq, mkv) = (t("model.llm.middle_cycle_cross_pass_queries")?, t("model.llm.middle_cycle_cross_pass_kv_queries")?);
        let row = |m: &T, j: usize| m.sub(j * 4 * d, 4 * d);
        let message_queries = (0..c.n_core()).map(|i| [row(&mq, 2 * i), row(&mkv, 2 * i), row(&mkv, 2 * i + 1), row(&mq, 2 * i + 1)]).collect();
        let gs = gpu.buffer(gs_values.len().max(4) * 4)?;
        crate::metal::buffer_slice_mut::<f32>(&gs, gs_values.len()).copy_from_slice(&gs_values);
        let gw = GpuWeights {
            embed: t("model.llm.embed.weight")?,
            embed_norm: t("model.llm.embed_norm.weight")?,
            layers,
            final_query: t("model.llm.attn_res.output_query")?,
            norm: t("model.llm.norm.weight")?,
            unembed: t("model.llm.unembed.weight")?,
            message_queries,
            gs,
            gs_values,
            bufs,
            ranges,
            pack_buf,
        };
        if let Some(p) = &placed {
            p.all_read()?;
        }
        Ok(gw)
    }

    pub fn buf(&self, t: &T) -> &Buffer {
        &self.bufs[t.buf]
    }

    /// Bytes of the model file wrapped for the GPU.
    pub fn wrapped_bytes(&self) -> usize {
        self.ranges.iter().map(|r| r.1).sum()
    }

    /// Bytes of the pack wrapped for the GPU (its data region).
    pub fn pack_bytes(&self) -> usize {
        self.pack_buf.map_or(0, |b| self.bufs[b].length())
    }
}
