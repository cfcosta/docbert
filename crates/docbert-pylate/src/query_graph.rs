//! Model-local CUDA graph for GTE singleton queries.
//!
//! All captured buffers live inside `Slot` (no thread-local HtoD cache), so
//! the graph runs directly on the caller's thread without a worker-thread hop
//! even when MCP dispatches requests across different Tokio workers.

use std::sync::Arc;

use candle_core::{
    CpuStorage,
    CudaStorage,
    DType,
    Device,
    InplaceOp1,
    Layout,
    Result,
    Tensor,
    backend::BackendStorage,
    cuda_backend::{
        CudaStorageSlice,
        WrapErr,
        cudarc::driver::{CudaGraph, CudaStream, sys},
    },
};
use tokenizers::Encoding;

use crate::{
    BaseModel,
    ColBERT,
    ColbertError,
    l2norm_cuda,
    model::{DenseLayer, normalize_and_mask_padded},
    modernbert::ModernBert,
};

const WIDTH: usize = 48;
const DIM: usize = 128;
const PACKED_U32S: usize = 2 * WIDTH + 4;

/// Graph capture is deferred until the first eligible singleton arrives.
/// Keep a failed graph retired for the rest of the model's lifetime.
#[derive(Default)]
pub(crate) enum QueryGraph {
    #[default]
    Pending,
    Active(Box<QueryRunner>),
    Unavailable,
}

/// Owns a `CudaGraph` with explicit CUDA context binding on `Drop`.
///
/// `CudaGraph` is `!Send`/`!Sync` because `CUgraphExec` is not internally
/// synchronized and `CudaGraph::drop` omits `bind_to_thread()`. `SendGraph`
/// exposes only `&mut self` access (`launch` and `Drop`), so sharing
/// `&SendGraph` across threads cannot touch the underlying CUDA handles,
/// while exclusive `&mut` calls serialize every CUDA graph operation and bind
/// the CUDA context first.
struct SendGraph {
    graph: Option<CudaGraph>,
    stream: Arc<CudaStream>,
}

// SAFETY: No thread-local pointers are captured in the graph, and `launch` /
// `Drop` bind the CUDA primary context to the active thread before calling CUDA.
unsafe impl Send for SendGraph {}
// SAFETY: `SendGraph` has private fields and no `&self` methods touching
// `CudaGraph`, so shared references cannot access the graph concurrently.
unsafe impl Sync for SendGraph {}

impl SendGraph {
    fn launch(&mut self) -> Result<()> {
        self.graph
            .as_ref()
            .expect("graph alive until Drop")
            .launch()
            .w()
    }
}

impl Drop for SendGraph {
    fn drop(&mut self) {
        let _ = self.stream.context().bind_to_thread();
        self.graph.take();
    }
}

struct Slot {
    graph: SendGraph,
    input: Tensor,
    output: Tensor,
}

pub(crate) struct QueryRunner {
    // Drop the captured graph before the weight tensors it references.
    slot: Option<Slot>,
    encoder: ModernBert,
    projection: DenseLayer,
    device: Device,
    stream: Arc<CudaStream>,
    replays: usize,
    #[cfg(test)]
    fail_next: bool,
}

struct UploadU32<'a>(&'a [u32; PACKED_U32S]);

impl InplaceOp1 for UploadU32<'_> {
    fn name(&self) -> &'static str {
        "docbert_query_upload_u32"
    }

    fn cpu_fwd(&self, _: &mut CpuStorage, _: &Layout) -> Result<()> {
        candle_core::bail!("query upload CUDA op received CPU storage")
    }

    fn cuda_fwd(
        &self,
        storage: &mut CudaStorage,
        layout: &Layout,
    ) -> Result<()> {
        if !layout.is_contiguous() || layout.dims() != [PACKED_U32S] {
            candle_core::bail!("unexpected query input buffer layout")
        }
        let stream = storage.device().cuda_stream();
        let CudaStorageSlice::U32(slice) = &mut storage.slice else {
            candle_core::bail!("query input buffer must be U32")
        };
        let mut dst = slice.slice_mut(
            layout.start_offset()..layout.start_offset() + PACKED_U32S,
        );
        stream.memcpy_htod(self.0.as_slice(), &mut dst).w()
    }
}

impl ColBERT {
    fn start_query_graph(&self) -> Result<QueryGraph> {
        let (BaseModel::ModernBert(model), Device::Cuda(device), [head]) =
            (&self.model, &self.device, self.dense_layers.as_slice())
        else {
            return Ok(QueryGraph::Unavailable);
        };
        let stream = device.cuda_stream();
        if self.dtype != DType::BF16
            || self.query_length != WIDTH
            || self.do_query_expansion
            || head.residual.is_some()
            || head.linear.weight().dims() != [DIM, 768]
            || !model.supports_query_graph(WIDTH)
            || stream.cu_stream()
                != stream.context().per_thread_stream().cu_stream()
        {
            return Ok(QueryGraph::Unavailable);
        }
        // The weights may still be loading on another thread's per-thread stream.
        stream.context().synchronize().w()?;
        Ok(QueryGraph::Active(Box::new(QueryRunner {
            slot: None,
            encoder: model.clone(),
            projection: head.clone(),
            device: self.device.clone(),
            stream,
            replays: 0,
            #[cfg(test)]
            fail_next: false,
        })))
    }

    /// Successful launches on this model, or None before the first launch
    /// and when the device or model cannot replay queries.
    pub fn cuda_query_graph_replays(&self) -> Option<usize> {
        match &self.query_graph {
            QueryGraph::Active(runner) => Some(runner.replays),
            _ => None,
        }
    }

    pub(crate) fn replay_query(
        &mut self,
        encoding: &Encoding,
    ) -> Option<(Tensor, u32)> {
        if self.dtype != DType::BF16
            || matches!(self.query_graph, QueryGraph::Unavailable)
        {
            return None;
        }
        let device = self.device.as_cuda_device().ok()?;
        let (input, valid) =
            pack_input(encoding.get_ids(), encoding.get_attention_mask())?;
        if matches!(self.query_graph, QueryGraph::Pending) {
            self.query_graph = self.start_query_graph().unwrap_or_else(|err| {
                eprintln!("docbert: CUDA query graph unavailable: {err}");
                QueryGraph::Unavailable
            });
        }
        let QueryGraph::Active(runner) = &mut self.query_graph else {
            return None;
        };
        if !Arc::ptr_eq(&runner.stream, &device.cuda_stream()) {
            return None;
        }
        match runner.encode(&input, valid as usize) {
            Ok(output) => {
                runner.replays += 1;
                Some((output, valid))
            }
            Err(err) => {
                self.query_graph = QueryGraph::Unavailable;
                // The caller still has the original encoding. Retry it
                // eagerly and leave replay off for subsequent queries.
                eprintln!(
                    "docbert: CUDA query graph disabled after failure: {err}"
                );
                None
            }
        }
    }
}

fn pack_input(ids: &[u32], mask: &[u32]) -> Option<([u32; PACKED_U32S], u32)> {
    if ids.len() != WIDTH || mask.len() != WIDTH {
        return None;
    }
    // A full-width query uses the same packed strides. Its final key
    // offset is simply WIDTH. Reject holes and non-binary masks.
    let valid = mask.iter().take_while(|&&x| x == 1).count();
    if valid == 0 || mask[valid..].iter().any(|&x| x != 0) {
        return None;
    }
    let mut input = [0u32; PACKED_U32S];
    input[..WIDTH].copy_from_slice(ids);
    input[WIDTH..2 * WIDTH].copy_from_slice(mask);
    input[2 * WIDTH] = 0;
    input[2 * WIDTH + 1] = WIDTH as u32;
    input[2 * WIDTH + 2] = 0;
    input[2 * WIDTH + 3] = valid as u32;
    Some((input, valid as u32))
}

impl QueryRunner {
    fn encode(
        &mut self,
        input: &[u32; PACKED_U32S],
        len: usize,
    ) -> std::result::Result<Tensor, ColbertError> {
        #[cfg(test)]
        if self.fail_next {
            self.fail_next = false;
            return Err(ColbertError::Operation(
                "forced query graph failure".into(),
            ));
        }
        self.stream.context().bind_to_thread().w()?;
        let cached = if let Some(slot) = self.slot.as_mut() {
            slot.input.inplace_op1(&UploadU32(input))?;
            slot
        } else {
            let input_tensor = Tensor::from_slice(
                input.as_slice(),
                PACKED_U32S,
                &self.device,
            )?;
            self.slot.insert(Slot::capture(
                &self.encoder,
                &self.projection,
                input_tensor,
                &self.stream,
            )?)
        };
        cached.graph.launch()?;
        // Copy only the valid prefix (len * 128 floats), not all 48 rows.
        let output = cached.output.narrow(1, 0, len)?.force_contiguous()?;
        // Complete both graph execution and the copy before returning so the
        // result is safe on any thread/stream and slot buffers are idle.
        self.stream.synchronize().w()?;
        Ok(output)
    }
}

impl Slot {
    fn capture(
        model: &ModernBert,
        projection: &DenseLayer,
        input: Tensor,
        stream: &Arc<CudaStream>,
    ) -> Result<Self> {
        // Preserve space for eager encoding and PLAID scratch.
        if stream.context().mem_get_info().w()?.0 < 256 << 20 {
            candle_core::bail!("low CUDA memory before query graph capture")
        }
        let ids = input.narrow(0, 0, WIDTH)?.unsqueeze(0)?;
        let mask = input.narrow(0, WIDTH, WIDTH)?.unsqueeze(0)?;
        let query_offsets = input.narrow(0, 2 * WIDTH, 2)?;
        let key_offsets = input.narrow(0, 2 * WIDTH + 2, 2)?;
        let output =
            Tensor::zeros((1, WIDTH, DIM), DType::F32, input.device())?;
        let forward = || -> Result<()> {
            let hidden = model.forward_graph_query(
                &ids,
                &query_offsets,
                &key_offsets,
            )?;
            let projected = DenseLayer::project_raw(
                std::slice::from_ref(projection),
                &hidden,
            )?;
            if !l2norm_cuda::try_l2norm_mask_into(&output, &projected, &mask)? {
                let projected = projected.to_dtype(DType::F32)?;
                output.slice_set(
                    &normalize_and_mask_padded(&projected, &mask)?,
                    0,
                    0,
                )?;
            }
            Ok(())
        };
        // Cache constant kernel metadata (such as index_select dims/strides)
        // in Candle's process-global CUDA_PARAM_CACHE instead of capturing
        // transient host-stack HtoD copies.
        let _constants = input
            .device()
            .as_cuda_device()?
            .enable_cuda_graph_htod_cache();
        forward()?;
        stream.synchronize().w()?;
        let graph = capture_graph(stream, forward)?;
        graph.upload().w()?;
        Ok(Self {
            graph: SendGraph {
                graph: Some(graph),
                stream: Arc::clone(stream),
            },
            input,
            output,
        })
    }
}

fn capture_graph(
    stream: &Arc<CudaStream>,
    forward: impl FnOnce() -> Result<()>,
) -> Result<CudaGraph> {
    stream
        .begin_capture(
            sys::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_THREAD_LOCAL,
        )
        .w()?;
    // Always end capture, including on a failed operation or unwind.
    let result =
        std::panic::catch_unwind(std::panic::AssertUnwindSafe(forward));
    let graph = stream.end_capture(sys::CUgraphInstantiate_flags(0));
    match result {
        Ok(result) => result?,
        Err(panic) => std::panic::resume_unwind(panic),
    }
    graph
        .w()?
        .ok_or_else(|| candle_core::Error::Msg("empty CUDA graph".into()))
}

#[cfg(test)]
mod tests {
    use std::thread;

    use super::*;

    #[test]
    fn packs_nonempty_prefixes_with_or_without_right_padding() {
        let ids = [5; WIDTH];
        let mut mask = [0; WIDTH];
        assert!(pack_input(&ids, &mask).is_none());
        mask[..7].fill(1);
        let (packed, n) = pack_input(&ids, &mask).unwrap();
        assert_eq!(n, 7);
        assert_eq!(&packed[..WIDTH], &ids);
        assert_eq!(&packed[WIDTH..2 * WIDTH], &mask);
        assert_eq!(&packed[2 * WIDTH..], &[0, WIDTH as u32, 0, n]);
        assert!(pack_input(&ids[1..], &mask).is_none());
        assert!(pack_input(&ids, &mask[1..]).is_none());
        mask[3] = 0;
        assert!(pack_input(&ids, &mask).is_none());
        mask[3] = 2;
        assert!(pack_input(&ids, &mask).is_none());
        mask.fill(1);
        let (packed, n) = pack_input(&ids, &mask).unwrap();
        assert_eq!(n, WIDTH as u32);
        assert_eq!(&packed[2 * WIDTH..], &[0, WIDTH as u32, 0, n]);
    }

    fn gte(device: Device) -> ColBERT {
        let path = std::env::var("DOCBERT_MODEL")
            .unwrap_or_else(|_| "lightonai/GTE-ModernColBERT-v1".into());
        ColBERT::from(&path)
            .with_device(device)
            .with_query_prompt(String::new())
            .try_into()
            .unwrap()
    }

    fn bits(t: &Tensor) -> (Vec<usize>, Vec<u32>) {
        let flat = t.flatten_all().unwrap().to_vec1::<f32>().unwrap();
        assert!(flat.iter().all(|x| x.is_finite()));
        (
            t.dims().to_vec(),
            flat.into_iter().map(f32::to_bits).collect(),
        )
    }

    #[test]
    #[ignore = "requires Ampere+ CUDA and the GTE checkpoint"]
    fn replay_refreshes_inputs_and_never_overwrites_results() {
        let mut model = gte(Device::new_cuda(0).unwrap());
        let mut queries = vec![
            "a different first length".to_owned(),
            "a".into(),
            "b".into(),
            "東京, ação 🦀".into(),
            "long query ".repeat(128),
        ];
        queries.extend((0..=WIDTH).rev().map(|i| "a ".repeat(i)));
        for i in 0..64 {
            queries.push(format!(
                "paper {i} {}",
                "attention, retrieval 東京 ação 🦀 ".repeat(12)
            ));
        }
        // An explicit stream cannot use the per-thread query graph.
        // Compare with that independent encoder, including padded prefixes.
        let mut reference = gte(Device::new_cuda_with_stream(0).unwrap());
        let eager: Vec<_> = queries
            .iter()
            .map(|q| {
                bits(&reference.encode(std::slice::from_ref(q), true).unwrap())
            })
            .collect();
        // Prompts are part of the text before tokenization. They require
        // no separate graph and must not be dropped on replay.
        let prompt = "Find a paper about ";
        reference.query_prompt = prompt.into();
        let prompted = bits(&reference.encode(&queries[..1], true).unwrap());
        assert_ne!(prompted, eager[0]);
        assert_eq!(reference.cuda_query_graph_replays(), None);
        drop(reference);
        assert!(eager.iter().any(|(dims, _)| dims[1] == WIDTH));
        assert!(eager.iter().any(|(dims, _)| dims[1] < WIDTH));
        let pair = &queries[1..3];
        let batch = bits(&model.encode(pair, true).unwrap());
        let docs = bits(&model.encode(pair, false).unwrap());
        assert!(matches!(model.query_graph, QueryGraph::Pending));
        // Capture with no padding first, then alternate short, full
        // and truncated inputs on the very same graph.
        assert_eq!(
            bits(&model.encode(&queries[4..5], true).unwrap()),
            eager[4]
        );
        assert_eq!(model.cuda_query_graph_replays(), Some(1));
        let mut results = Vec::new();
        for (i, q) in queries.iter().enumerate() {
            let mut encode =
                || model.encode(std::slice::from_ref(q), true).unwrap();
            let t = if i == 1 {
                thread::scope(|scope| scope.spawn(encode).join().unwrap())
            } else {
                encode()
            };
            assert_eq!(model.cuda_query_graph_replays(), Some(i + 2));
            results.push(t);
        }
        assert_eq!(bits(&model.encode(pair, true).unwrap()), batch);
        assert_eq!(bits(&model.encode(pair, false).unwrap()), docs);
        assert_eq!(model.cuda_query_graph_replays(), Some(queries.len() + 1));
        drop(model);
        for (i, (result, expected)) in results.iter().zip(eager).enumerate() {
            assert_eq!(bits(result), expected, "query {i}");
        }
        let mut model = gte(Device::new_cuda(0).unwrap());
        model.query_prompt = prompt.into();
        // Capture on a short-lived thread that exits before the next replay
        // and drop on this thread, verifying no thread-local pointers remain.
        let captured = thread::scope(|scope| {
            scope
                .spawn(|| model.encode(&queries[..1], true).unwrap())
                .join()
                .unwrap()
        });
        assert_eq!(bits(&captured), prompted);
        assert_eq!(bits(&model.encode(&queries[..1], true).unwrap()), prompted);
        assert_eq!(model.cuda_query_graph_replays(), Some(2));
    }

    #[test]
    #[ignore = "requires Ampere+ CUDA and the GTE checkpoint"]
    fn replay_failure_recovers_on_the_same_input() {
        let device = Device::new_cuda(0).unwrap();
        let stream = device.as_cuda_device().unwrap().cuda_stream();
        let err =
            capture_graph(&stream, || candle_core::bail!("forced failure"))
                .err()
                .unwrap();
        assert!(err.to_string().contains("forced failure"));
        assert_eq!(
            stream.capture_status().unwrap(),
            sys::CUstreamCaptureStatus::CU_STREAM_CAPTURE_STATUS_NONE
        );
        let mut model = gte(device);
        let query = ["same input".into()];
        let expected = bits(&model.encode(&query, true).unwrap());
        assert_ne!(
            bits(&model.encode(&["another".into()], true).unwrap()),
            expected
        );
        assert_eq!(model.cuda_query_graph_replays(), Some(2));
        let QueryGraph::Active(runner) = &mut model.query_graph else {
            panic!("the first padded query should activate the query graph")
        };
        runner.fail_next = true;
        for _ in 0..2 {
            assert_eq!(bits(&model.encode(&query, true).unwrap()), expected);
            assert!(matches!(model.query_graph, QueryGraph::Unavailable));
            assert_eq!(model.cuda_query_graph_replays(), None);
        }
    }

    #[test]
    #[ignore = "requires Ampere+ CUDA and the GTE checkpoint"]
    fn unsupported_settings_stay_eager() {
        let mut model = gte(Device::new_cuda(0).unwrap());
        model.do_query_expansion = true;
        assert!(matches!(
            model.start_query_graph().unwrap(),
            QueryGraph::Unavailable
        ));
        model.do_query_expansion = false;
        model.query_length -= 1;
        assert!(matches!(
            model.start_query_graph().unwrap(),
            QueryGraph::Unavailable
        ));
        model.query_length = WIDTH;
        model.dtype = DType::F16;
        assert!(matches!(
            model.start_query_graph().unwrap(),
            QueryGraph::Unavailable
        ));
        drop(model);
        let model = gte(Device::new_cuda_with_stream(0).unwrap());
        assert!(matches!(
            model.start_query_graph().unwrap(),
            QueryGraph::Unavailable
        ));
    }
}
