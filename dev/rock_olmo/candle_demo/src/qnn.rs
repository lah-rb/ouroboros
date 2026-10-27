//! The quantized building blocks qolmo2 is made of, over a GGUF read through any `Read + Seek`: a file on the
//! server, the browser's byte buffer in the wasm build. They mirror candle-transformers' `quantized_nn` and
//! `quantized_var_builder` (the server used those until 2026-10-27) with two changes the browser needs:
//!
//! - the weights are read tensor by tensor from the reader into their quantized form, so nothing holds a second
//!   copy of the file (`from_gguf_buffer` would keep the 1.6 GB buffer beside the 1.6 GB of tensors);
//! - a Q8_0 embedding table stays quantized and its rows are dequantized as they are looked up, instead of the
//!   820 MB f32 copy candle-transformers makes (OLMo 2's vocabulary is 100,352 x 2,048). The numbers are the
//!   same: a row is dequantized exactly as `BlockQ8_0::to_float` does it.

use candle_core::quantized::{gguf_file, GgmlDType, QMatMul, QTensor};
use candle_core::{Device, Module, Result, Shape, Tensor};
use std::collections::HashMap;
use std::sync::Arc;

#[derive(Clone)]
pub struct VarBuilder {
    data: Arc<HashMap<String, Arc<QTensor>>>,
    path: Vec<String>,
    device: Device,
}

impl VarBuilder {
    /// Every tensor the GGUF holds, read from `reader` (already parsed into `content`) onto `device`.
    pub fn from_content<R: std::io::Read + std::io::Seek>(content: &gguf_file::Content, reader: &mut R, device: &Device) -> Result<Self> {
        let mut data = HashMap::with_capacity(content.tensor_infos.len());
        for name in content.tensor_infos.keys() {
            data.insert(name.clone(), Arc::new(content.tensor(reader, name, device)?));
        }
        Ok(Self { data: Arc::new(data), path: Vec::new(), device: device.clone() })
    }

    pub fn pp<S: ToString>(&self, s: S) -> Self {
        let mut path = self.path.clone();
        path.push(s.to_string());
        Self { data: self.data.clone(), path, device: self.device.clone() }
    }

    pub fn device(&self) -> &Device {
        &self.device
    }

    fn full(&self, name: &str) -> String {
        if self.path.is_empty() {
            name.to_string()
        } else {
            format!("{}.{name}", self.path.join("."))
        }
    }

    pub fn get<S: Into<Shape>>(&self, s: S, name: &str) -> Result<Arc<QTensor>> {
        let path = self.full(name);
        let Some(q) = self.data.get(&path) else { candle_core::bail!("cannot find tensor {path}") };
        let shape = s.into();
        if q.shape() != &shape {
            candle_core::bail!("shape mismatch for {path}, got {:?}, expected {shape:?}", q.shape());
        }
        Ok(q.clone())
    }
}

pub struct Linear {
    weight: QMatMul,
}

pub fn linear_no_bias(in_dim: usize, out_dim: usize, vb: VarBuilder) -> Result<Linear> {
    Ok(Linear { weight: QMatMul::from_arc(vb.get((out_dim, in_dim), "weight")?)? })
}

impl Module for Linear {
    fn forward(&self, xs: &Tensor) -> Result<Tensor> {
        self.weight.forward(xs)
    }
}

pub struct RmsNorm {
    weight: Tensor,
    eps: f64,
}

impl RmsNorm {
    pub fn new(size: usize, eps: f64, vb: VarBuilder) -> Result<Self> {
        Ok(Self { weight: vb.get(size, "weight")?.dequantize(vb.device())?, eps })
    }
}

impl Module for RmsNorm {
    fn forward(&self, xs: &Tensor) -> Result<Tensor> {
        candle_nn::ops::rms_norm(xs, &self.weight, self.eps as f32)
    }
}

const QK8_0: usize = 32;
const Q8_0_BLOCK_BYTES: usize = 2 + QK8_0; // an f16 scale, then 32 int8 values

pub struct Embedding {
    hidden: usize,
    /// The Q8_0 table as stored, rows dequantized on lookup.
    quantized: Option<Arc<QTensor>>,
    /// Any other storage: dequantized once, as candle-transformers does.
    dense: Option<Tensor>,
}

impl Embedding {
    pub fn new(vocab: usize, hidden: usize, vb: VarBuilder) -> Result<Self> {
        let q = vb.get((vocab, hidden), "weight")?;
        if q.dtype() == GgmlDType::Q8_0 && hidden % QK8_0 == 0 && matches!(vb.device(), Device::Cpu) {
            return Ok(Self { hidden, quantized: Some(q), dense: None });
        }
        Ok(Self { hidden, quantized: None, dense: Some(q.dequantize(vb.device())?) })
    }

    /// The embeddings of `ids`, shape (1, n, hidden), f32.
    pub fn lookup(&self, ids: &[u32], device: &Device) -> Result<Tensor> {
        if let Some(dense) = &self.dense {
            let input = Tensor::new(ids, device)?;
            return dense.index_select(&input, 0)?.unsqueeze(0);
        }
        let q = self.quantized.as_ref().expect("an embedding has a table");
        let data = q.data()?;
        let row_bytes = self.hidden / QK8_0 * Q8_0_BLOCK_BYTES;
        let mut out = Vec::with_capacity(ids.len() * self.hidden);
        for &id in ids {
            let start = id as usize * row_bytes;
            let Some(row) = data.get(start..start + row_bytes) else { candle_core::bail!("token id {id} is outside the embedding table") };
            for block in row.chunks_exact(Q8_0_BLOCK_BYTES) {
                let d = half::f16::from_le_bytes([block[0], block[1]]).to_f32();
                out.extend(block[2..].iter().map(|&b| b as i8 as f32 * d));
            }
        }
        Tensor::from_vec(out, (1, ids.len(), self.hidden), device)
    }
}

/// candle-transformers' `utils::repeat_kv`: each key/value head repeated for the query heads it serves.
pub fn repeat_kv(xs: Tensor, n_rep: usize) -> Result<Tensor> {
    if n_rep == 1 {
        Ok(xs)
    } else {
        let (b, n_kv, seq, hd) = xs.dims4()?;
        Tensor::cat(&vec![&xs; n_rep], 2)?.reshape((b, n_kv * n_rep, seq, hd))
    }
}
