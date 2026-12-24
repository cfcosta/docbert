//! Overlap pairs of complete CUDA document batches. The primary stays on
//! the caller's stream so the same model can still replay queries.

use candle_core::{
    DType,
    Device,
    Tensor,
    cuda_backend::{
        CudaError,
        WrapErr,
        cudarc::driver::{DriverError, sys::CUresult},
    },
};
use candle_nn::Linear;
use tokenizers::Encoding;

use crate::{BaseModel, ColBERT, ColbertError, model::DenseLayer};

// Includes room for an independent set of weights, two batches of
// activations, the final copy and pooling. The largest observed encoder
// footprint was below 1.5 GiB at the default 64 x 300 token budget.
const MIN_FREE: usize = 2 << 30;
const MAX_TOKENS: usize = 64 * 300;

#[derive(Default)]
pub(crate) struct DocumentBatches {
    worker: Option<Box<Worker>>,
    retired: bool,
    completed: usize,
    #[cfg(test)]
    fail_copy: bool,
}

struct Worker {
    model: BaseModel,
    head: DenseLayer,
    device: Device,
}

impl ColBERT {
    /// Number of pairs completed on separate streams by this encoder.
    pub fn cuda_document_pairs(&self) -> usize {
        self.document_batches.completed
    }

    pub(crate) fn try_document_pair(
        &mut self,
        first: &mut [Encoding],
        second: &mut [Encoding],
    ) -> Result<Option<[Tensor; 2]>, ColbertError> {
        // document_length is public and can change between calls.
        if self.document_batches.retired
            || self.batch_size.saturating_mul(self.document_length) > MAX_TOKENS
        {
            return Ok(None);
        }
        if self.document_batches.worker.is_none() {
            match Worker::create(self) {
                Ok(Some(worker)) => self.document_batches.worker = Some(worker),
                Ok(None) => return Ok(None),
                Err(err) => {
                    self.document_batches.retired = true;
                    eprintln!(
                        "docbert: CUDA document stream unavailable: {err}"
                    );
                    return Ok(None);
                }
            }
        }
        let worker = self.document_batches.worker.as_ref().expect("set above");
        match worker.encode_pair(self, first, second) {
            Ok(result) => {
                self.document_batches.completed += 1;
                Ok(Some(result))
            }
            Err(ColbertError::Candle(err)) if out_of_memory(&err) => {
                // A competing process can allocate after the headroom
                // check. Both tasks have returned. Retry these same batches
                // on the primary stream and release the extra weights.
                self.document_batches.worker = None;
                self.document_batches.retired = true;
                Ok(None)
            }
            Err(err) => Err(err),
        }
    }
}

fn out_of_memory(error: &candle_core::Error) -> bool {
    use candle_core::Error;
    match error {
        Error::Cuda(err) => matches!(
            err.downcast_ref::<CudaError>(),
            Some(CudaError::Cuda(DriverError(
                CUresult::CUDA_ERROR_OUT_OF_MEMORY
            )))
        ),
        Error::WithBacktrace { inner, .. }
        | Error::WithPath { inner, .. }
        | Error::Context { inner, .. } => out_of_memory(inner),
        _ => false,
    }
}

impl Worker {
    fn create(encoder: &ColBERT) -> candle_core::Result<Option<Box<Self>>> {
        let (BaseModel::ModernBert(model), Device::Cuda(primary), [head]) = (
            &encoder.model,
            &encoder.device,
            encoder.dense_layers.as_slice(),
        ) else {
            return Ok(None);
        };
        if encoder.dtype != DType::BF16
            || head.residual.is_some()
            || head.linear.bias().is_some()
            || head.linear.weight().dims() != [128, 768]
            || !model.supports_document_stream()
        {
            return Ok(None);
        }
        let stream = primary.cuda_stream();
        let context = stream.context();
        // Respect a caller that chose an explicit stream.
        if stream.cu_stream() != context.per_thread_stream().cu_stream()
            || context.mem_get_info().w()?.0 < MIN_FREE
        {
            return Ok(None);
        }
        // Use the weights already loaded by the caller. Reading a model
        // path again could mix revisions after a checkpoint replacement.
        let device = Device::new_cuda_with_stream(context.ordinal())?;
        device.as_cuda_device()?.cuda_stream().join(&stream).w()?;
        let model = BaseModel::ModernBert(model.on_document_stream(&device)?);
        let head = DenseLayer {
            linear: Linear::new(head.linear.weight().to_device(&device)?, None),
            residual: None,
        };
        Ok(Some(Box::new(Self {
            model,
            head,
            device,
        })))
    }

    fn encode_pair(
        &self,
        encoder: &ColBERT,
        first: &mut [Encoding],
        second: &mut [Encoding],
    ) -> Result<[Tensor; 2], ColbertError> {
        // Only the explicit stream may move between Rayon threads.
        let mut right = None;
        let left = rayon::in_place_scope(|s| {
            s.spawn(|_| {
                right = Some(encoder.encode_document_batch_on(
                    second,
                    &self.model,
                    std::slice::from_ref(&self.head),
                    &self.device,
                ))
            });
            encoder.encode_document_batch(first)
        })?;
        let result = right.expect("the scope waited for both batches")?;
        let caller = encoder.device.as_cuda_device()?.cuda_stream();
        let other = self.device.as_cuda_device()?.cuda_stream();
        // Finish writing the source before copying it. Prevent its
        // allocation from being recycled until the copy has completed.
        caller.join(&other).w()?;
        #[cfg(test)]
        if encoder.document_batches.fail_copy {
            return Err(candle_core::Error::from(CudaError::Cuda(
                DriverError(CUresult::CUDA_ERROR_OUT_OF_MEMORY),
            ))
            .into());
        }
        let copy = result.to_device(&encoder.device)?;
        other.join(&caller).w()?;
        Ok([left, copy])
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn retries_only_memory_errors() {
        let cuda =
            |code| candle_core::Error::from(CudaError::Cuda(DriverError(code)));
        assert!(out_of_memory(&cuda(CUresult::CUDA_ERROR_OUT_OF_MEMORY)));
        assert!(!out_of_memory(&cuda(CUresult::CUDA_ERROR_ILLEGAL_ADDRESS)));
        assert!(!out_of_memory(&candle_core::Error::Msg(
            "out of memory".into()
        )));
    }

    fn bits(tensor: &Tensor) -> candle_core::Result<Vec<u32>> {
        Ok(tensor
            .flatten_all()?
            .to_vec1::<f32>()?
            .into_iter()
            .map(f32::to_bits)
            .collect())
    }

    #[test]
    #[ignore = "requires Ampere+ CUDA and the GTE checkpoint"]
    fn retries_padded_pairs_and_preserves_query_replay() -> anyhow::Result<()> {
        let path = std::env::var("DOCBERT_MODEL")
            .unwrap_or_else(|_| "lightonai/GTE-ModernColBERT-v1".into());
        let load = |device| {
            ColBERT::try_from(
                ColBERT::from(&path).with_device(device).with_batch_size(16),
            )
        };
        let docs: Vec<_> = (0..43)
            .map(|i| format!("Article {i}. {}", "a ".repeat(181 + i * 2)))
            .collect();
        let query = ["What is a retrieval model?".to_owned()];
        let mut reference = load(Device::new_cuda_with_stream(0)?)?;
        let (rows, lengths) = reference.encode_documents_with_lengths(&docs)?;
        let expected = bits(&rows)?;
        let expected_query = bits(&reference.encode(&query, true)?)?;
        assert_eq!(reference.cuda_document_pairs(), 0);
        drop(rows);
        drop(reference);

        let mut model = load(Device::new_cuda(0)?)?;
        drop(model.encode(&docs[..1], false)?);
        assert!(model.document_batches.worker.is_none());
        let (held, valid) = model.encode_documents_with_lengths(&docs)?;
        assert_eq!(valid, lengths);
        assert_eq!(model.cuda_document_pairs(), 1);
        assert_eq!(bits(&held)?, expected);
        assert_eq!(model.cuda_query_graph_replays(), None);
        assert_eq!(bits(&model.encode(&query, true)?)?, expected_query);
        // Both batches already contain padding when this allocation
        // fails. Retrying must not turn those extra positions into keys.
        model.document_batches.fail_copy = true;
        for _ in 0..2 {
            let (rows, valid) = model.encode_documents_with_lengths(&docs)?;
            assert_eq!(valid, lengths);
            assert_eq!(bits(&rows)?, expected);
            assert!(model.document_batches.retired);
            assert!(model.document_batches.worker.is_none());
            assert_eq!(model.cuda_document_pairs(), 1);
        }
        assert_eq!(bits(&model.encode(&query, true)?)?, expected_query);
        assert_eq!(model.cuda_query_graph_replays(), Some(2));
        drop(model);
        assert_eq!(bits(&held)?, expected);
        Ok(())
    }
}
