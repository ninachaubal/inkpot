//! The text model's hyper-parameters, from `config.json`'s `text_config`, and the visit schedule.

use serde_json::Value;

#[derive(Clone, Debug, PartialEq)]
pub struct TextConfig {
    pub hidden: usize,
    pub n_layers: usize,
    /// Rows of the embedding and the head (padded).
    pub vocab: usize,
    /// Logits kept after the head: the rest is padding.
    pub unpadded_vocab: usize,
    pub n_heads: usize,
    pub n_kv_heads: usize,
    pub head_dim: usize,
    pub swa_n_heads: usize,
    pub swa_n_kv_heads: usize,
    pub swa_head_dim: usize,
    pub window: usize,
    /// `local[i]`: layer i is a sliding-window layer.
    pub local: Vec<bool>,
    pub d_rel: usize,
    /// The relative bias table's extent for the full-attention layers (the sliding ones use `window`).
    pub rel_extent: usize,
    pub log_n_floor: f32,
    pub log_alpha: f32,
    pub eps: f32,
    pub qk_clip: f32,
    pub rel_clip: f32,
    pub conv_k: usize,
    pub block: usize,
    pub n_experts: usize,
    pub top_k: usize,
    pub intermediate: usize,
    pub gate_softcap: f32,
    pub up_softcap: f32,
    pub route_scale: f32,
    pub final_softcap: f32,
    pub core_start: usize,
    pub core_end: usize,
    pub passes: usize,
    pub gate_rank: usize,
}

/// One layer visit: which layer runs, in which pass of the loop (0 outside the core).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Visit {
    pub layer: usize,
    pub pass: usize,
}

impl TextConfig {
    pub fn from_json(text: &str) -> Result<TextConfig, String> {
        let root: Value = serde_json::from_str(text).map_err(|e| format!("config.json: {e}"))?;
        let tc = root.get("text_config").unwrap_or(&root);
        let lc = tc.get("loop_config").ok_or("config.json: no text_config.loop_config")?;
        let u = |v: &Value, k: &str| -> Result<usize, String> {
            v.get(k).and_then(Value::as_u64).map(|x| x as usize).ok_or(format!("config.json: no integer {k}"))
        };
        let f = |k: &str| -> Result<f32, String> {
            tc.get(k).and_then(Value::as_f64).map(|x| x as f32).ok_or(format!("config.json: no number {k}"))
        };
        let n_layers = u(tc, "num_hidden_layers")?;
        let mut local = vec![false; n_layers];
        for id in tc.get("local_layer_ids").and_then(Value::as_array).ok_or("config.json: no local_layer_ids")? {
            let i = id.as_u64().ok_or("config.json: bad local_layer_ids")? as usize;
            *local.get_mut(i).ok_or("config.json: local layer out of range")? = true;
        }
        let c = TextConfig {
            hidden: u(tc, "hidden_size")?,
            n_layers,
            vocab: u(tc, "vocab_size")?,
            unpadded_vocab: u(tc, "unpadded_vocab_size")?,
            n_heads: u(tc, "num_attention_heads")?,
            n_kv_heads: u(tc, "num_key_value_heads")?,
            head_dim: u(tc, "head_dim")?,
            swa_n_heads: u(tc, "swa_num_attention_heads")?,
            swa_n_kv_heads: u(tc, "swa_num_key_value_heads")?,
            swa_head_dim: u(tc, "swa_head_dim")?,
            window: u(tc, "sliding_window_size")?,
            local,
            d_rel: u(tc, "d_rel")?,
            rel_extent: u(tc, "rel_extent")?,
            log_n_floor: f("log_scaling_n_floor")?,
            log_alpha: f("log_scaling_alpha")?,
            eps: f("rms_norm_eps")?,
            qk_clip: f("qk_l2_clip_threshold")?,
            rel_clip: f("rel_l2_clip_threshold")?,
            conv_k: u(tc, "sconv_kernel_size")?,
            block: u(tc, "n_layers_per_attn_res_block")?,
            n_experts: u(tc, "n_routed_experts")?,
            top_k: u(tc, "num_experts_per_tok")?,
            intermediate: u(tc, "intermediate_size")?,
            gate_softcap: f("mlp_gate_softcap")?,
            up_softcap: f("mlp_up_softcap")?,
            route_scale: f("route_scale")?,
            final_softcap: f("final_logit_softcapping")?,
            core_start: u(lc, "core_start")?,
            core_end: u(lc, "core_end")?,
            passes: u(lc, "num_passes")?,
            gate_rank: u(lc, "gate_rank")?,
        };
        c.check()?;
        Ok(c)
    }

    pub fn load(path: &std::path::Path) -> Result<TextConfig, String> {
        TextConfig::from_json(&std::fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))?)
    }

    fn check(&self) -> Result<(), String> {
        let ok = self.core_start <= self.core_end
            && self.core_end <= self.n_layers
            && self.passes >= 1
            && self.unpadded_vocab <= self.vocab
            && self.n_heads % self.n_kv_heads == 0
            && self.swa_n_heads % self.swa_n_kv_heads == 0
            && self.top_k <= self.n_experts
            && self.conv_k >= 1
            && self.block >= 1
            && self.hidden % 32 == 0
            && self.intermediate % 32 == 0;
        if ok { Ok(()) } else { Err(format!("config.json: inconsistent text_config {self:?}")) }
    }

    /// Heads, KV heads and head size of layer `l`.
    pub fn attn_dims(&self, l: usize) -> (usize, usize, usize) {
        if self.local[l] {
            (self.swa_n_heads, self.swa_n_kv_heads, self.swa_head_dim)
        } else {
            (self.n_heads, self.n_kv_heads, self.head_dim)
        }
    }

    /// The relative bias extent R of layer `l`: biases exist for distances 0..R.
    pub fn rel_len(&self, l: usize) -> usize {
        if self.local[l] { self.window } else { self.rel_extent }
    }

    pub fn in_core(&self, l: usize) -> bool {
        (self.core_start..self.core_end).contains(&l)
    }

    pub fn n_core(&self) -> usize {
        self.core_end - self.core_start
    }

    /// The visits in execution order: the prelude once, the core `passes` times, the rest once
    /// (mlx-lm `TextModel.layer_visits`). Each visit has its own KV and convolution state.
    pub fn visits(&self) -> Vec<Visit> {
        let mut v: Vec<Visit> = (0..self.core_start).map(|layer| Visit { layer, pass: 0 }).collect();
        for pass in 0..self.passes {
            v.extend((self.core_start..self.core_end).map(|layer| Visit { layer, pass }));
        }
        v.extend((self.core_end..self.n_layers).map(|layer| Visit { layer, pass: 0 }));
        v
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    /// The real text_config (thinkingmachines/Inkling-2-Mini@ed40e7da), as far as the forward uses it.
    pub(crate) const INKLING2_MINI: &str = r#"{"text_config":{"hidden_size":2304,"num_hidden_layers":24,
        "vocab_size":201024,"unpadded_vocab_size":200058,"num_attention_heads":24,"num_key_value_heads":8,
        "head_dim":128,"d_rel":16,"rel_extent":1024,"log_scaling_n_floor":8192,"log_scaling_alpha":0.1,
        "rms_norm_eps":1e-06,"qk_l2_clip_threshold":22.627416997969522,"rel_l2_clip_threshold":8.0,
        "local_layer_ids":[0,1,2,3,4,6,7,8,9,10,12,13,14,15,16,18,19,20,21,22],"sconv_kernel_size":4,
        "final_logit_softcapping":30.0,"swa_head_dim":128,"swa_num_attention_heads":24,
        "swa_num_key_value_heads":8,"sliding_window_size":1024,"n_layers_per_attn_res_block":6,
        "n_routed_experts":128,"num_experts_per_tok":8,"intermediate_size":1152,"mlp_gate_softcap":4.0,
        "mlp_up_softcap":25.0,"route_scale":8.0,
        "loop_config":{"core_start":6,"core_end":18,"num_passes":3,"gate_rank":64}}}"#;

    #[test]
    fn the_visit_schedule() {
        let c = TextConfig::from_json(INKLING2_MINI).unwrap();
        let v = c.visits();
        assert_eq!(v.len(), 48);
        let layers: Vec<usize> = v.iter().map(|x| x.layer).collect();
        let mut want: Vec<usize> = (0..6).collect();
        for _ in 0..3 {
            want.extend(6..18);
        }
        want.extend(18..24);
        assert_eq!(layers, want);
        assert_eq!(v[5], Visit { layer: 5, pass: 0 });
        assert_eq!(v[6], Visit { layer: 6, pass: 0 });
        assert_eq!(v[18], Visit { layer: 6, pass: 1 });
        assert_eq!(v[41], Visit { layer: 17, pass: 2 });
        assert_eq!(v[42], Visit { layer: 18, pass: 0 });
        // The four full-attention layers, and which visits run them (one of each per prelude/suffix,
        // three each for the two in the core): 1 + 3 + 3 + 1 = 8 of the 48.
        let full: Vec<usize> = (0..24).filter(|&l| !c.local[l]).collect();
        assert_eq!(full, [5, 11, 17, 23]);
        assert_eq!(v.iter().filter(|x| !c.local[x.layer]).count(), 8);
        // Block boundaries (a new residual stream starts): layers 0, 6, 12, 18.
        let starts: Vec<usize> = (0..24).filter(|l| l % c.block == 0).collect();
        assert_eq!(starts, [0, 6, 12, 18]);
        assert_eq!(c.rel_len(0), 1024);
        assert_eq!(c.rel_len(5), 1024);
        assert_eq!(c.attn_dims(5), (24, 8, 128));
    }
}
