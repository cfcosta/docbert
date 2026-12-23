//! Optional, model-local CUDA graph for padded GTE singleton queries.
//!
//! The graph and all captured pointers stay on one thread, including when
//! MCP dispatches the next request on a different Tokio worker. Only host
//! token IDs and a completed, independently owned result cross that boundary.

use std::{
    sync::{Arc, mpsc},
    thread,
};

use candle_core::{
    DType,
    Device,
    Result,
    Tensor,
    cuda_backend::{
        WrapErr,
        cudarc::driver::{CudaGraph, CudaStream, sys},
    },
};
use tokenizers::Encoding;

use crate::{
    BaseModel,
    ColBERT,
    ColbertError,
    model::{DenseLayer, normalize_and_mask_padded},
    modernbert::ModernBert,
};

const WIDTH: usize = 48;
const DIM: usize = 128;

struct Request {
    input: Vec<u32>,
    reply: mpsc::Sender<Result<Tensor>>,
}

pub(crate) struct Worker {
    requests: Option<mpsc::SyncSender<Request>>,
    thread: Option<thread::JoinHandle<()>>,
    stream: Arc<CudaStream>,
    replays: usize,
}

impl Drop for Worker {
    fn drop(&mut self) {
        // Close the channel before waiting. The worker drops the graph
        // before its weight references and thread-local constant cache.
        self.requests.take();
        if let Some(thread) = self.thread.take() {
            let _ = thread.join();
        }
    }
}

impl ColBERT {
    /// Opt into replay for the validated BF16 GTE layout. Other models,
    /// expansion, explicit streams and non-CUDA devices keep eager encoding.
    /// Capture happens on the first eligible request.
    pub fn enable_cuda_query_graph(&mut self) -> Result<bool> {
        if self.query_graph.is_some() {
            return Ok(true);
        }
        let (BaseModel::ModernBert(model), Device::Cuda(device), [head]) =
            (&self.model, &self.device, self.dense_layers.as_slice())
        else {
            return Ok(false);
        };
        let stream = device.cuda_stream();
        if self.dtype != DType::BF16
            || self.query_length != WIDTH
            || self.do_query_expansion
            || !self.query_prompt.is_empty()
            || head.residual.is_some()
            || head.linear.weight().dims() != [DIM, 768]
            || !model.supports_query_graph(WIDTH)
            || stream.cu_stream()
                != stream.context().per_thread_stream().cu_stream()
        {
            return Ok(false);
        }
        // The weights may still be loading on this thread's default stream.
        stream.synchronize().w()?;
        let encoder = model.clone();
        let projection = head.clone();
        let device = self.device.clone();
        let (requests, queue) = mpsc::sync_channel::<Request>(0);
        let thread = thread::Builder::new()
            .name("docbert-query".into())
            .spawn(move || {
                let mut slot = None;
                for request in queue {
                    let result = run(
                        &encoder,
                        &projection,
                        &device,
                        &mut slot,
                        request.input,
                    );
                    let failed = result.is_err();
                    if request.reply.send(result).is_err() || failed {
                        break;
                    }
                }
            })?;
        self.query_graph = Some(Worker {
            requests: Some(requests),
            thread: Some(thread),
            stream,
            replays: 0,
        });
        Ok(true)
    }

    /// Successful launches for this model. None means replay is disabled.
    pub fn cuda_query_graph_replays(&self) -> Option<usize> {
        self.query_graph.as_ref().map(|w| w.replays)
    }

    pub(crate) fn replay_query(
        &mut self,
        encoding: &Encoding,
    ) -> Option<(Tensor, u32)> {
        let worker = self.query_graph.as_mut()?;
        let device = self.device.as_cuda_device().ok()?;
        if self.dtype != DType::BF16
            || !Arc::ptr_eq(&worker.stream, &device.cuda_stream())
        {
            return None;
        }
        let (input, valid) =
            pack_input(encoding.get_ids(), encoding.get_attention_mask())?;
        match worker.encode(input) {
            Ok(output) => {
                worker.replays += 1;
                Some((output, valid))
            }
            Err(err) => {
                self.query_graph = None;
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

fn pack_input(ids: &[u32], mask: &[u32]) -> Option<(Vec<u32>, u32)> {
    if ids.len() != WIDTH || mask.len() != WIDTH {
        return None;
    }
    // A full-width query uses the original unmasked attention kernel.
    let valid = mask.iter().position(|&x| x == 0)?;
    if valid == 0
        || mask[..valid].iter().any(|&x| x != 1)
        || mask[valid..].iter().any(|&x| x != 0)
    {
        return None;
    }
    let mut input = Vec::with_capacity(2 * WIDTH + 2);
    input.extend_from_slice(ids);
    input.extend_from_slice(mask);
    input.extend([0, valid as u32]);
    Some((input, valid as u32))
}

impl Worker {
    fn encode(
        &self,
        input: Vec<u32>,
    ) -> std::result::Result<Tensor, ColbertError> {
        let stopped =
            || ColbertError::Operation("CUDA query worker stopped".into());
        let (reply, receiver) = mpsc::channel();
        self.requests
            .as_ref()
            .ok_or_else(stopped)?
            .send(Request { input, reply })
            .map_err(|_| stopped())?;
        Ok(receiver.recv().map_err(|_| stopped())??)
    }
}

struct Slot {
    graph: CudaGraph,
    input: Tensor,
    output: Tensor,
}

fn run(
    model: &ModernBert,
    projection: &DenseLayer,
    device: &Device,
    slot: &mut Option<Slot>,
    input: Vec<u32>,
) -> Result<Tensor> {
    let stream = device.as_cuda_device()?.cuda_stream();
    let len = input[2 * WIDTH + 1] as usize;
    let input = Tensor::from_vec(input, 2 * WIDTH + 2, device)?;
    let cached = if let Some(slot) = slot.as_ref() {
        slot.input.slice_set(&input, 0, 0)?;
        slot
    } else {
        slot.insert(Slot::capture(model, projection, input, &stream)?)
    };
    cached.graph.launch().w()?;
    let output = cached.output.copy()?.narrow(1, 0, len)?;
    // The consumer may be using a different per-thread stream.
    stream.synchronize().w()?;
    Ok(output)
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
        let key_offsets = input.narrow(0, 2 * WIDTH, 2)?;
        let output =
            Tensor::zeros((1, WIDTH, DIM), DType::F32, input.device())?;
        let forward = || -> Result<()> {
            let hidden = model.forward_graph_query(&ids, &key_offsets)?;
            let projected = DenseLayer::project_all(
                std::slice::from_ref(projection),
                &hidden,
            )?;
            output.slice_set(
                &normalize_and_mask_padded(&projected, &mask)?,
                0,
                0,
            )
        };
        // Only constant shape metadata is cached. The single input
        // buffer supplies all request-specific data on every launch.
        let _constants = input
            .device()
            .as_cuda_device()?
            .enable_cuda_graph_htod_cache();
        forward()?;
        stream.synchronize().w()?;
        let graph = capture_graph(stream, forward)?;
        Ok(Self {
            graph,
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
    use super::*;

    #[test]
    fn packs_only_nonempty_right_padded_prefixes() {
        let ids = [5; WIDTH];
        let mut mask = [0; WIDTH];
        assert!(pack_input(&ids, &mask).is_none());
        mask[..7].fill(1);
        let (packed, n) = pack_input(&ids, &mask).unwrap();
        assert_eq!(n, 7);
        assert_eq!(&packed[..WIDTH], &ids);
        assert_eq!(&packed[WIDTH..2 * WIDTH], &mask);
        assert_eq!(&packed[2 * WIDTH..], &[0, n]);
        assert!(pack_input(&ids[1..], &mask).is_none());
        assert!(pack_input(&ids, &mask[1..]).is_none());
        mask[3] = 0;
        assert!(pack_input(&ids, &mask).is_none());
        mask[3] = 2;
        assert!(pack_input(&ids, &mask).is_none());
        mask.fill(1);
        assert!(pack_input(&ids, &mask).is_none());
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
        let eager: Vec<_> = queries
            .iter()
            .map(|q| {
                bits(&model.encode(std::slice::from_ref(q), true).unwrap())
            })
            .collect();
        assert!(eager.iter().any(|(dims, _)| dims[1] == WIDTH));
        assert!(eager.iter().any(|(dims, _)| dims[1] < WIDTH));
        let pair = &queries[1..3];
        let batch = bits(&model.encode(pair, true).unwrap());
        let docs = bits(&model.encode(pair, false).unwrap());
        assert!(model.enable_cuda_query_graph().unwrap());
        let mut results = Vec::new();
        let mut count = 0;
        for (i, q) in queries.iter().enumerate() {
            let mut encode =
                || model.encode(std::slice::from_ref(q), true).unwrap();
            let t = if i == 1 {
                thread::scope(|scope| scope.spawn(encode).join().unwrap())
            } else {
                encode()
            };
            count += usize::from(eager[i].0[1] < WIDTH);
            assert_eq!(model.cuda_query_graph_replays(), Some(count));
            results.push(t);
        }
        assert!(model.enable_cuda_query_graph().unwrap());
        assert_eq!(bits(&model.encode(pair, true).unwrap()), batch);
        assert_eq!(bits(&model.encode(pair, false).unwrap()), docs);
        assert_eq!(model.cuda_query_graph_replays(), Some(count));
        drop(model);
        for (i, (result, expected)) in results.iter().zip(eager).enumerate() {
            assert_eq!(bits(result), expected, "query {i}");
        }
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
        assert!(model.enable_cuda_query_graph().unwrap());
        assert_eq!(
            bits(&model.encode(&["another".into()], true).unwrap()).0[0],
            1
        );
        assert_eq!(model.cuda_query_graph_replays(), Some(1));
        model.query_graph.as_mut().unwrap().requests.take();
        assert_eq!(bits(&model.encode(&query, true).unwrap()), expected);
        assert_eq!(model.cuda_query_graph_replays(), None);
        assert_eq!(bits(&model.encode(&query, true).unwrap()), expected);
        assert!(model.enable_cuda_query_graph().unwrap());
        assert_eq!(bits(&model.encode(&query, true).unwrap()), expected);
        assert_eq!(model.cuda_query_graph_replays(), Some(1));
    }

    #[test]
    #[ignore = "requires Ampere+ CUDA and the GTE checkpoint"]
    fn unsupported_settings_stay_eager() {
        let mut model = gte(Device::new_cuda(0).unwrap());
        model.do_query_expansion = true;
        assert!(!model.enable_cuda_query_graph().unwrap());
        model.do_query_expansion = false;
        model.query_prompt.push('x');
        assert!(!model.enable_cuda_query_graph().unwrap());
        model.query_prompt.clear();
        model.query_length -= 1;
        assert!(!model.enable_cuda_query_graph().unwrap());
        model.query_length = WIDTH;
        model.dtype = DType::F16;
        assert!(!model.enable_cuda_query_graph().unwrap());
        drop(model);
        let mut model = gte(Device::new_cuda_with_stream(0).unwrap());
        assert!(!model.enable_cuda_query_graph().unwrap());
    }
}
