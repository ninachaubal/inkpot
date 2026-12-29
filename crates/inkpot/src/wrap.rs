//! The model file's ranges the GPU wraps as no-copy buffers (gpu::weights), kept free of Metal so
//! that `inspect` can report them on any host.

use crate::safetensors::SafeTensors;

/// The VM page on this Mac (arm64 macOS): no-copy buffers start and end on one.
pub const PAGE: usize = 16384;

pub fn floor_page(x: usize) -> usize {
    x / PAGE * PAGE
}

pub fn ceil_page(x: usize) -> usize {
    x.div_ceil(PAGE) * PAGE
}

/// The file ranges to wrap: the whole file, or the file minus the vision tower's block.
pub fn text_ranges(st: &SafeTensors) -> Result<Vec<(usize, usize)>, String> {
    let ds = st.header.data_start as usize;
    let file_len = st.map.len();
    let span = |begin: u64, end: u64| (ds + begin as usize, ds + end as usize);
    let vis: Vec<(usize, usize)> =
        st.header.tensors.iter().filter(|t| t.name.starts_with("model.visual.")).map(|t| span(t.begin, t.end)).collect();
    if vis.is_empty() {
        return Ok(vec![(0, ceil_page(file_len))]);
    }
    let (vs, ve) = (vis.iter().map(|v| v.0).min().unwrap(), vis.iter().map(|v| v.1).max().unwrap());
    for t in st.header.tensors.iter().filter(|t| !t.name.starts_with("model.visual.")) {
        let (b, e) = span(t.begin, t.end);
        if b < ve && e > vs {
            return Err(format!("{} lies inside the vision tower's block; wrap the whole file instead", t.name));
        }
    }
    Ok(vec![(0, ceil_page(vs)), (floor_page(ve), ceil_page(file_len) - floor_page(ve))])
}

/// With a pack: the page-rounded spans of the tensors the pack does not hold (no vision tower),
/// merged where they touch. On the real file: the F32 vectors before the BF16 region, and the
/// experts after the vision tower.
pub fn unpacked_ranges(st: &SafeTensors) -> Vec<(usize, usize)> {
    let ds = st.header.data_start as usize;
    let mut spans: Vec<(usize, usize)> = st
        .header
        .tensors
        .iter()
        .filter(|t| !t.name.starts_with("model.visual.") && !crate::pack::is_text_bf16(t))
        .map(|t| (floor_page(ds + t.begin as usize), ceil_page(ds + t.end as usize)))
        .collect();
    spans.sort();
    let mut out: Vec<(usize, usize)> = Vec::new();
    for (b, e) in spans {
        match out.last_mut() {
            Some(last) if b <= last.1 => last.1 = last.1.max(e),
            _ => out.push((b, e)),
        }
    }
    out.into_iter().map(|(b, e)| (b, e - b)).collect()
}

