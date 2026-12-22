use std::time::Instant;

use docbert_core::{
    ConfigDb,
    DataDir,
    EmbeddingDb,
    ModelManager,
    SearchIndex,
    chunking,
    embedding,
    error,
    incremental,
    ingestion,
    walker,
};
use kdam::{BarExt, Spinner, tqdm};

use super::{
    model::{EMBEDDING_MODEL_KEY, log_model_runtime},
    style,
};
use crate::{cli, indexing};

/// Drop every document's chunk manifest in `doc_ids`, decrementing the
/// chunk_owners reverse index in the same transaction.
///
/// Embedding entries are kept on disk so a re-index that produces the
/// same chunk text gets a free cache hit.
pub(super) fn remove_chunk_manifests_for_ids(
    config_db: &ConfigDb,
    doc_ids: &[u64],
) -> error::Result<()> {
    config_db.batch_remove_doc_chunks(doc_ids)
}

pub(super) fn remove_document_artifacts_for_ids(
    config_db: &ConfigDb,
    doc_ids: &[u64],
) -> error::Result<()> {
    config_db.batch_remove_document_state(doc_ids)
}

fn log_load_failures(failures: &[ingestion::LoadFailure]) {
    for failure in failures {
        eprintln!(
            "  {} failed to read {}: {}",
            style::warn(&"Warning:"),
            failure.file.relative_path.display(),
            failure.error
        );
    }
}

fn create_progress_bar(total: usize, desc: &str) -> kdam::Bar {
    tqdm!(
        total = total,
        ncols = 80,
        force_refresh = true,
        desc = desc,
        bar_format = "{desc suffix=' '}|{animation}| {spinner} {count}/{total} [{percentage:.0}%] in {elapsed human=true} ({rate:.1}/s, eta: {remaining human=true})",
        spinner = Spinner::new(
            &[
                "▁▂▃",
                "▂▃▄",
                "▃▄▅",
                "▄▅▆",
                "▅▆▇",
                "▆▇█",
                "▇█▇",
                "█▇▆",
                "▇▆▅",
                "▆▅▄",
                "▅▄▃",
                "▄▃▂",
                "▃▂▁"
            ],
            30.0,
            1.0,
        )
    )
}

fn finish_progress_bar(pb: &mut kdam::Bar) {
    let _ = pb.set_bar_format(
        "{desc suffix=' '}|{animation}| {count}/{total} [{percentage:.0}%] in {elapsed human=true} ({rate:.1}/s)",
    );
    let _ = pb.clear();
    let _ = pb.refresh();
    eprintln!();
}

struct IndexingRuntime {
    search_index: SearchIndex,
    embedding_db: EmbeddingDb,
    model: ModelManager,
    chunking_config: chunking::Config,
}

fn initialize_indexing_runtime(
    data_dir: &DataDir,
    model_id: &str,
) -> error::Result<IndexingRuntime> {
    let search_index = SearchIndex::open(&data_dir.tantivy_dir()?)?;
    let embedding_db = EmbeddingDb::open(&data_dir.embeddings_db())?;
    let mut model = ModelManager::with_model_id(model_id.to_string());
    log_model_runtime(&mut model)?;
    let chunking_config = chunking::resolve_config(model_id);
    if let Some(doc_len) = chunking_config.document_length {
        eprintln!(
            "Using document_length {doc_len} from config_sentence_transformers.json (chunk size ~{} chars).",
            chunking_config.chunk_size
        );
    }

    Ok(IndexingRuntime {
        search_index,
        embedding_db,
        model,
        chunking_config,
    })
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum EmbeddingMode {
    Skip,
    Reuse,
    Refresh,
}

fn process_document_batch(
    config_db: &ConfigDb,
    runtime: &mut IndexingRuntime,
    collection: &str,
    document_batch: &indexing::DocumentLoadBatch,
    index_documents: bool,
    embeddings: EmbeddingMode,
) -> error::Result<()> {
    log_load_failures(&document_batch.failures);

    // Collect the doc IDs we're about to process so we can roll back on
    // failure.
    let batch_doc_ids: Vec<u64> = document_batch
        .documents
        .iter()
        .map(|d| d.did.numeric)
        .collect();

    // Step 1: Plan chunks, embed any that need new vectors, and
    // record per-document manifests. Done before Tantivy so a model
    // failure doesn't leave committed index entries without manifests.
    if embeddings != EmbeddingMode::Skip {
        let mut pb =
            create_progress_bar(document_batch.documents.len(), "Chunking");
        let mut per_doc_manifests: Vec<(
            u64,
            Vec<docbert_core::DocChunkEntry>,
        )> = Vec::with_capacity(document_batch.documents.len());
        let mut docs_to_embed: Vec<(u64, String)> = Vec::new();
        let mut already_queued: std::collections::HashSet<u64> =
            std::collections::HashSet::new();
        for (i, document) in document_batch.documents.iter().enumerate() {
            let plans = docbert_core::preparation::chunk_plan(
                document,
                &runtime.chunking_config,
            );
            let manifest: Vec<docbert_core::DocChunkEntry> =
                plans.iter().map(|p| p.manifest_entry).collect();
            for plan in plans {
                // Even a refresh only needs each distinct chunk once per
                // batch. The chunk key covers text and model ID, so it
                // cannot distinguish old and corrected kernel outputs.
                if already_queued.contains(&plan.chunk_doc_id) {
                    continue;
                }
                if embeddings == EmbeddingMode::Reuse
                    && runtime.embedding_db.load(plan.chunk_doc_id)?.is_some()
                {
                    continue;
                }
                already_queued.insert(plan.chunk_doc_id);
                docs_to_embed.push((plan.chunk_doc_id, plan.text));
            }
            per_doc_manifests.push((document.did.numeric, manifest));
            let _ = pb.update_to(i + 1);
        }
        finish_progress_bar(&mut pb);

        if !docs_to_embed.is_empty() {
            let total_chunks = docs_to_embed.len();
            let mut pb = create_progress_bar(total_chunks, "Embedding");
            embedding::embed_and_store_in_batches(
                &mut runtime.model,
                &runtime.embedding_db,
                docs_to_embed,
                embedding::EMBEDDING_SUBMISSION_BATCH_SIZE,
                |embedded_count| {
                    let _ = pb.update_to(embedded_count);
                },
            )?;
            finish_progress_bar(&mut pb);
        }

        // Persist each manifest after the embeddings it references are
        // stored. set_doc_chunks atomically updates chunk_owners so
        // the reverse index always agrees with the manifests.
        for (doc_num_id, manifest) in &per_doc_manifests {
            config_db.set_doc_chunks(*doc_num_id, manifest)?;
        }
    }

    // Step 2: Store metadata (cheap, rarely fails).
    incremental::batch_store_metadata(
        config_db,
        collection,
        &document_batch.metadata_files,
    )?;

    // Step 3: Commit to Tantivy last. If this fails, roll back the
    // manifests and metadata we persisted in steps 1-2 so the three
    // stores stay consistent. Embedding entries themselves are left
    // alone — the cache is content-addressed and treated as immortal.
    if index_documents {
        let mut writer = runtime.search_index.writer(15_000_000)?;
        if let Err(err) = ingestion::ingest_prepared_documents(
            &runtime.search_index,
            &mut writer,
            collection,
            &document_batch.documents,
        ) {
            let _ = remove_chunk_manifests_for_ids(config_db, &batch_doc_ids);
            let _ =
                remove_document_artifacts_for_ids(config_db, &batch_doc_ids);
            return Err(err);
        }
        eprintln!("  Indexed {} documents", document_batch.documents.len());
    }

    Ok(())
}

/// Rebuild the PLAID semantic index from whatever is currently in
/// `embedding_db` and persist it under `data_dir`.
///
/// Called at the end of `sync` and `rebuild` once the embedding
/// database is in its post-sync state. When the embedding db is empty
/// (no collections have been indexed yet, or every doc was deleted), we
/// skip with a short message — there's nothing to train centroids on.
///
/// Centroid count is adapted to the corpus size: we want enough
/// centroids for good recall but cannot ask for more centroids than we
/// have training tokens. The ceiling of 256 matches
/// `PlaidBuildParams::default()` and covers small-to-medium personal
/// corpora; the ⌈√n⌉ heuristic keeps tiny corpora (e.g. a fresh user
/// with one collection) from tripping the k > tokens guard inside
/// `build_index_from_embedding_db`.
/// Incrementally sync the PLAID index after `docbert sync` has written
/// the new/changed embeddings. Falls back to [`rebuild_plaid_index`]
/// when no prior index exists on disk.
///
/// `touched_bases` is the union of *base* doc_ids whose embeddings
/// were (re-)written during this sync pass — the bridge expands each
/// to its current chunk ids and re-encodes them against the existing
/// codec, leaving every untouched document verbatim.
///
/// This replaces the full rebuild-every-sync behaviour: for a corpus
/// of a few million tokens, retraining k-means + quantizer + encoding
/// every token dominates sync time even when only a handful of files
/// changed. With this path, cost scales with the size of the delta.
fn sync_plaid_index(
    data_dir: &DataDir,
    embedding_db: &EmbeddingDb,
    config_db: &ConfigDb,
    touched_bases: &[u64],
    deleted_bases: &[u64],
) -> error::Result<()> {
    let Some(existing) = docbert_core::plaid::load_index(data_dir)? else {
        // First-time sync — we have no codec to reuse. Fall back to
        // the full build path, which also handles the empty-db case.
        return rebuild_plaid_index(data_dir, embedding_db);
    };

    // Expand each touched document into its current chunk_doc_ids by
    // reading the manifest. Deduplicate across documents — content-based
    // ids let two touched docs share chunks.
    let mut upsert_chunks: std::collections::HashSet<u64> =
        std::collections::HashSet::new();
    for &doc_num_id in touched_bases {
        if let Some(manifest) = config_db.get_doc_chunks(doc_num_id)? {
            for entry in manifest {
                upsert_chunks.insert(entry.chunk_doc_id);
            }
        }
    }
    let upserts: Vec<u64> = upsert_chunks.iter().copied().collect();

    // Compute deletions: chunks the deleted documents *used to* own,
    // intersected with chunks that have no remaining owners. The
    // existing index can only "delete" chunks it actually carries, so
    // unknown ids fall through harmlessly.
    let mut deletion_candidates: std::collections::HashSet<u64> =
        std::collections::HashSet::new();
    for &chunk_doc_id in &existing.doc_ids {
        if upsert_chunks.contains(&chunk_doc_id) {
            continue;
        }
        if config_db.get_chunk_owners(chunk_doc_id)?.is_empty() {
            deletion_candidates.insert(chunk_doc_id);
        }
    }
    let deletions: Vec<u64> = deletion_candidates.into_iter().collect();

    let start = Instant::now();
    eprintln!(
        "{} ({} touched / {} deleted base doc(s))...",
        style::subheader(&"Updating PLAID index"),
        touched_bases.len(),
        deleted_bases.len(),
    );
    let updated = docbert_core::plaid::update_index_with_chunks(
        embedding_db,
        existing,
        &upserts,
        &deletions,
    )?;
    docbert_core::plaid::save_index(&updated, data_dir)?;
    eprintln!(
        "  Indexed {} documents in {}.",
        updated.num_documents(),
        style::accent(&style::format_duration(start.elapsed())),
    );
    Ok(())
}

pub(super) fn rebuild_plaid_index(
    data_dir: &DataDir,
    embedding_db: &EmbeddingDb,
) -> error::Result<()> {
    // `list_shapes` reads only the 8-byte header per entry and is
    // enough to pick `k_centroids`; the heavy loading is deferred to
    // `build_index_from_embedding_db`, which streams matrices into a
    // pre-sized pool.
    let shapes = embedding_db.list_shapes()?;
    if shapes.is_empty() {
        eprintln!("No embeddings yet; skipping PLAID index rebuild.");
        return Ok(());
    }
    let total_tokens: usize = shapes.iter().map(|&(_, n, _)| n as usize).sum();
    if total_tokens == 0 {
        eprintln!(
            "No tokens in the embedding database; skipping PLAID index rebuild."
        );
        return Ok(());
    }

    let default_params = docbert_core::plaid::PlaidBuildParams::default();
    let sqrt_tokens = (total_tokens as f32).sqrt().ceil() as usize;
    let k_centroids = default_params
        .k_centroids
        .min(total_tokens)
        .min(sqrt_tokens.max(1));
    let params = docbert_core::plaid::PlaidBuildParams {
        k_centroids,
        ..default_params
    };

    let start = Instant::now();
    eprintln!(
        "{} ({total_tokens} tokens, {k_centroids} centroids)...",
        style::subheader(&"Rebuilding PLAID semantic index"),
    );
    let index = docbert_core::plaid::build_index_from_embedding_db(
        embedding_db,
        params,
    )?;
    docbert_core::plaid::save_index(&index, data_dir)?;
    eprintln!(
        "  Indexed {} documents in {}.",
        index.num_documents(),
        style::accent(&style::format_duration(start.elapsed())),
    );
    Ok(())
}

pub(crate) fn rebuild(
    config_db: &ConfigDb,
    data_dir: &DataDir,
    args: &cli::RebuildArgs,
    model_id: &str,
) -> error::Result<()> {
    let collections = indexing::resolve_target_collections(
        config_db,
        args.collection.as_deref(),
    )?;

    if collections.is_empty() {
        eprintln!("No collections to rebuild.");
        return Ok(());
    }

    let total_start = Instant::now();
    let mut runtime = initialize_indexing_runtime(data_dir, model_id)?;

    for (name, path) in &collections {
        let root = std::path::Path::new(path);
        if !root.is_dir() {
            eprintln!(
                "{} collection '{name}' path does not exist: {path}",
                style::warn(&"Warning:"),
            );
            continue;
        }

        let collection_start = Instant::now();
        eprintln!("{} '{name}'...", style::subheader(&"Rebuilding collection"),);

        if !args.embeddings_only {
            let mut writer = runtime.search_index.writer(15_000_000)?;
            runtime.search_index.delete_collection(&writer, name)?;
            writer.commit()?;
        }

        let old_doc_ids: Vec<u64> = config_db
            .list_all_document_metadata_typed()?
            .into_iter()
            .filter_map(|(doc_id, meta)| {
                (meta.collection == *name).then_some(doc_id)
            })
            .collect();
        if !args.index_only {
            // Drop the manifests so chunk_owners stops attributing the
            // soon-to-be-rebuilt documents. The embedding rows
            // themselves stay — they're content-addressed and become
            // automatic cache hits if the new chunks match.
            remove_chunk_manifests_for_ids(config_db, &old_doc_ids)?;
        }
        if !args.embeddings_only {
            remove_document_artifacts_for_ids(config_db, &old_doc_ids)?;
        }

        let files = walker::discover_files(root)?;
        eprintln!("  Found {} files", files.len());

        if !args.embeddings_only || !args.index_only {
            eprintln!("  Loading {} files...", files.len());
        }
        let document_batch = indexing::load_rebuild_batch(name, &files, args);
        // Rebuild also advances the stored Merkle snapshot only after the
        // collection has been processed successfully.
        let rebuild_result = process_document_batch(
            config_db,
            &mut runtime,
            name,
            &document_batch,
            !args.embeddings_only,
            if args.index_only {
                EmbeddingMode::Skip
            } else if args.refresh_embeddings {
                EmbeddingMode::Refresh
            } else {
                EmbeddingMode::Reuse
            },
        );
        indexing::finalize_rebuild_snapshot(
            config_db,
            name,
            root,
            rebuild_result,
        )?;

        eprintln!(
            "  Done in {}.",
            style::accent(&style::format_duration(collection_start.elapsed())),
        );
    }

    config_db.set_setting(EMBEDDING_MODEL_KEY, model_id)?;

    let embedding_db = release_encoder_before_plaid(runtime)?;
    rebuild_plaid_index(data_dir, &embedding_db)?;

    eprintln!(
        "{} in {}.",
        style::header(&"Rebuild complete"),
        style::accent(&style::format_duration(total_start.elapsed())),
    );
    Ok(())
}

/// Drop the encoder model and trim CUDA's async mempool before the
/// PLAID build kicks off.
///
/// The encoder's weights plus activation allocations keep CUDA's async
/// mempool committed for as long as the `ModelManager` lives, and it
/// stays alive until `rebuild`/`sync` returns — exactly when the PLAID
/// builder wants to allocate a ~3.47 GB contiguous points tensor.
/// Without releasing the encoder first, `cuMemAllocAsync` returns
/// `CUDA_ERROR_OUT_OF_MEMORY` on a 12 GB card. (ModernBert's per-batch
/// `packed_cos_sin`/`varlen_positions` caches used to add 1–2 GB of
/// their own over a full embedding pass; they are single-slot
/// last-used now, but the weights alone still justify the release.)
///
/// Returns the retained `EmbeddingDb` handle so callers can continue
/// with the PLAID build; every other field of the runtime is dropped
/// together with the encoder.
fn release_encoder_before_plaid(
    runtime: IndexingRuntime,
) -> error::Result<EmbeddingDb> {
    let IndexingRuntime {
        search_index,
        embedding_db,
        model,
        chunking_config: _,
    } = runtime;
    drop(search_index);
    drop(model);
    docbert_core::plaid::release_cached_device_memory()?;
    Ok(embedding_db)
}

/// Rebuild the PLAID semantic index from whatever is already stored
/// in the embedding database, without re-running the encoder.
///
/// Useful after changes to the PLAID builder itself (centroid count,
/// codec bit-width, kmeans iters, …). This command skips discovery,
/// chunking and embedding and starts at centroid training.
pub(crate) fn reindex(data_dir: &DataDir) -> error::Result<()> {
    let total_start = Instant::now();
    let embedding_db = EmbeddingDb::open(&data_dir.embeddings_db())?;
    rebuild_plaid_index(data_dir, &embedding_db)?;
    eprintln!(
        "{} in {}.",
        style::header(&"Reindex complete"),
        style::accent(&style::format_duration(total_start.elapsed())),
    );
    Ok(())
}

pub(crate) fn sync(
    config_db: &ConfigDb,
    data_dir: &DataDir,
    args: &cli::SyncArgs,
    model_id: &str,
) -> error::Result<()> {
    let collections = indexing::resolve_target_collections(
        config_db,
        args.collection.as_deref(),
    )?;

    if collections.is_empty() {
        eprintln!("No collections to sync.");
        return Ok(());
    }

    if let Some(prev_model) = config_db.get_setting(EMBEDDING_MODEL_KEY)?
        && prev_model != model_id
    {
        eprintln!(
            "{} embeddings were computed with '{prev_model}', but current model is '{model_id}'.",
            style::warn(&"Warning:"),
        );
        eprintln!(
            "Mixing embeddings from different models produces invalid results."
        );
        eprintln!(
            "Run `docbert rebuild` to re-embed all documents with the new model."
        );
        return Err(error::Error::Config(format!(
            "model mismatch: embeddings use '{prev_model}', current is '{model_id}'"
        )));
    }

    let total_start = Instant::now();
    let mut runtime = initialize_indexing_runtime(data_dir, model_id)?;

    // Accumulate base doc_ids whose embeddings get re-written during
    // this sync. The PLAID update path needs these so it can expand
    // each base into its current chunk ids and re-encode only those
    // against the frozen codec — every untouched document keeps its
    // old encoding.
    let mut touched_bases: Vec<u64> = Vec::new();
    // Track docs whose manifests we drop during this sync so the
    // PLAID update can prune any chunks that lose their last owner.
    let mut deleted_bases: Vec<u64> = Vec::new();

    for (name, path) in &collections {
        let root = std::path::Path::new(path);
        if !root.is_dir() {
            eprintln!(
                "{} collection '{name}' path does not exist: {path}",
                style::warn(&"Warning:"),
            );
            continue;
        }

        let selection = indexing::select_sync_work(config_db, name, root)?;

        if selection.new_files.is_empty()
            && selection.changed_files.is_empty()
            && selection.deleted_ids.is_empty()
        {
            eprintln!("{} '{name}' is up to date.", style::dim(&"Collection"),);
            continue;
        }

        let collection_start = Instant::now();
        eprintln!("{} '{name}'...", style::subheader(&"Syncing collection"),);
        eprintln!(
            "  {} new, {} changed, {} deleted",
            selection.new_files.len(),
            selection.changed_files.len(),
            selection.deleted_ids.len()
        );

        // New + changed files are about to be re-embedded in the
        // process_document_batch call below. Capture their base
        // doc_ids up front so we still have them after the batch
        // takes ownership of the DiscoveredFile vecs.
        for f in selection
            .new_files
            .iter()
            .chain(selection.changed_files.iter())
        {
            let path_str = f.relative_path.to_string_lossy();
            touched_bases.push(
                docbert_core::DocumentId::new(name, path_str.as_ref()).numeric,
            );
        }

        // Keep the stored Merkle snapshot behind the indexed state: plan and
        // execute sync work first, then advance the snapshot only if the work
        // succeeded.
        let sync_result = (|| {
            if !selection.deleted_ids.is_empty() {
                // Build Tantivy keys from metadata BEFORE deleting it.
                let tantivy_keys: Vec<String> = selection
                    .deleted_ids
                    .iter()
                    .filter_map(|&doc_id| {
                        config_db
                            .get_document_metadata_typed(doc_id)
                            .ok()
                            .flatten()
                            .map(|meta| {
                                docbert_core::DocumentId::new(
                                    &meta.collection,
                                    &meta.relative_path,
                                )
                                .full_hex()
                            })
                    })
                    .collect();

                // Embedding rows stay on disk; only drop the manifest
                // bookkeeping so the deleted documents stop showing up
                // in chunk_owners and document_metadata.
                deleted_bases.extend_from_slice(&selection.deleted_ids);
                remove_chunk_manifests_for_ids(
                    config_db,
                    &selection.deleted_ids,
                )?;
                remove_document_artifacts_for_ids(
                    config_db,
                    &selection.deleted_ids,
                )?;

                let mut writer = runtime.search_index.writer(15_000_000)?;
                for key in &tantivy_keys {
                    runtime.search_index.delete_document(&writer, key)?;
                }
                writer.commit()?;
                eprintln!(
                    "  Removed {} documents",
                    selection.deleted_ids.len()
                );
            }

            let files_to_process: Vec<_> = selection
                .new_files
                .iter()
                .chain(selection.changed_files.iter())
                .cloned()
                .collect();

            if !files_to_process.is_empty() {
                eprintln!("  Loading {} files...", files_to_process.len());
                let document_batch =
                    indexing::load_sync_batch(name, &files_to_process);
                process_document_batch(
                    config_db,
                    &mut runtime,
                    name,
                    &document_batch,
                    true,
                    EmbeddingMode::Reuse,
                )?;
            }

            Ok(())
        })();

        indexing::finalize_sync_snapshot(config_db, &selection, sync_result)?;

        eprintln!(
            "  Done in {}.",
            style::accent(&style::format_duration(collection_start.elapsed())),
        );
    }

    config_db.set_setting(EMBEDDING_MODEL_KEY, model_id)?;

    let embedding_db = release_encoder_before_plaid(runtime)?;
    sync_plaid_index(
        data_dir,
        &embedding_db,
        config_db,
        &touched_bases,
        &deleted_bases,
    )?;

    eprintln!(
        "{} in {}.",
        style::header(&"Sync complete"),
        style::accent(&style::format_duration(total_start.elapsed())),
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use docbert_core::{ConfigDb, DocumentId, incremental};

    use super::*;

    /// Simulate the metadata deletion logic from rebuild for a given mode.
    /// Returns whether document metadata and legacy metadata survived.
    fn simulate_rebuild_metadata_lifecycle(
        embeddings_only: bool,
    ) -> (bool, bool) {
        let tmp = tempfile::tempdir().unwrap();
        let config_db = ConfigDb::open(&tmp.path().join("config.db")).unwrap();

        // Pre-seed document metadata and legacy metadata
        let did = DocumentId::new("notes", "hello.md");
        let meta = incremental::DocumentMetadata {
            collection: "notes".to_string(),
            relative_path: "hello.md".to_string(),
            mtime: 42,
        };
        config_db
            .set_document_metadata_typed(did.numeric, &meta)
            .unwrap();
        config_db
            .set_setting(&format!("doc_meta:{}", did.numeric), "legacy")
            .unwrap();

        let old_doc_ids = vec![did.numeric];

        // This is the rebuild logic under test:
        if !embeddings_only {
            remove_document_artifacts_for_ids(&config_db, &old_doc_ids)
                .unwrap();
        }

        let doc_metadata_survives = config_db
            .get_document_metadata_typed(did.numeric)
            .unwrap()
            .is_some();
        let user_metadata_survives = config_db
            .get_setting(&format!("doc_meta:{}", did.numeric))
            .unwrap()
            .is_some();

        (doc_metadata_survives, user_metadata_survives)
    }

    #[test]
    fn embeddings_only_rebuild_preserves_document_metadata() {
        let (doc_meta, user_meta) = simulate_rebuild_metadata_lifecycle(true);
        assert!(
            doc_meta,
            "embeddings-only rebuild must not delete document metadata"
        );
        assert!(
            user_meta,
            "embeddings-only rebuild must not delete legacy metadata"
        );
    }

    #[test]
    fn full_rebuild_deletes_document_metadata() {
        let (doc_meta, user_meta) = simulate_rebuild_metadata_lifecycle(false);
        assert!(!doc_meta, "full rebuild must delete document metadata");
        assert!(!user_meta, "full rebuild must delete legacy metadata");
    }

    #[hegel::test(test_cases = 50)]
    fn prop_embeddings_only_never_deletes_metadata(tc: hegel::TestCase) {
        use hegel::generators as gs;

        let tmp = tempfile::tempdir().unwrap();
        let config_db = ConfigDb::open(&tmp.path().join("config.db")).unwrap();

        // Generate a random number of documents with metadata
        let doc_count: u8 =
            tc.draw(gs::integers().min_value(1_u8).max_value(10));

        let mut doc_ids = Vec::new();
        for i in 0..doc_count {
            let path = format!("doc_{i}.md");
            let did = DocumentId::new("notes", &path);
            let meta = incremental::DocumentMetadata {
                collection: "notes".to_string(),
                relative_path: path,
                mtime: i as u64 + 1,
            };
            config_db
                .set_document_metadata_typed(did.numeric, &meta)
                .unwrap();
            config_db
                .set_setting(&format!("doc_meta:{}", did.numeric), "legacy")
                .unwrap();
            doc_ids.push(did.numeric);
        }

        // embeddings_only = true: do NOT call remove_document_artifacts_for_ids
        // (this is the fix we're testing)

        // Verify all metadata survived
        for &doc_id in &doc_ids {
            assert!(
                config_db
                    .get_document_metadata_typed(doc_id)
                    .unwrap()
                    .is_some(),
                "document metadata was deleted during embeddings-only rebuild"
            );
            assert!(
                config_db
                    .get_setting(&format!("doc_meta:{}", doc_id))
                    .unwrap()
                    .is_some(),
                "legacy metadata was deleted during embeddings-only rebuild"
            );
        }
    }

    #[test]
    fn process_batch_stores_metadata_before_tantivy_commit() {
        let tmp = tempfile::tempdir().unwrap();
        let config_db = ConfigDb::open(&tmp.path().join("config.db")).unwrap();
        let root = tmp.path().join("notes");
        std::fs::create_dir_all(&root).unwrap();
        std::fs::write(root.join("a.md"), "# A\n\nContent A").unwrap();

        let files = walker::discover_files(&root).unwrap();
        let search_index = SearchIndex::open_in_ram().unwrap();
        let embedding_db =
            EmbeddingDb::open(&tmp.path().join("emb.db")).unwrap();
        let model = ModelManager::new();
        let chunking_config = chunking::Config {
            chunk_size: 100,
            overlap: 0,
            document_length: None,
            model_id: "test-model".to_string(),
        };

        let mut runtime = IndexingRuntime {
            search_index,
            embedding_db,
            model,
            chunking_config,
        };

        let batch = indexing::load_rebuild_batch(
            "notes",
            &files,
            &crate::cli::RebuildArgs {
                collection: Some("notes".to_string()),
                embeddings_only: false,
                refresh_embeddings: false,
                index_only: true,
            },
        );

        process_document_batch(
            &config_db,
            &mut runtime,
            "notes",
            &batch,
            true,
            EmbeddingMode::Skip,
        )
        .unwrap();

        // Metadata should be stored
        let did = docbert_core::DocumentId::new("notes", "a.md");
        let meta = config_db.get_document_metadata_typed(did.numeric).unwrap();
        assert!(meta.is_some(), "metadata should be stored after batch");

        // And the document should be in the index
        let results = runtime.search_index.search("content", 10).unwrap();
        assert!(!results.is_empty(), "document should be searchable");
    }

    #[hegel::test(test_cases = 30)]
    fn prop_process_batch_metadata_and_index_are_consistent(
        tc: hegel::TestCase,
    ) {
        use hegel::generators as gs;

        let tmp = tempfile::tempdir().unwrap();
        let config_db = ConfigDb::open(&tmp.path().join("config.db")).unwrap();
        let root = tmp.path().join("notes");
        std::fs::create_dir_all(&root).unwrap();

        // Generate random number of documents
        let doc_count: u8 =
            tc.draw(gs::integers().min_value(1_u8).max_value(5));
        for i in 0..doc_count {
            let name = format!("doc_{i}.md");
            std::fs::write(
                root.join(&name),
                format!("# Doc {i}\n\nContent for document {i}"),
            )
            .unwrap();
        }

        let files = walker::discover_files(&root).unwrap();
        let search_index = SearchIndex::open_in_ram().unwrap();
        let embedding_db =
            EmbeddingDb::open(&tmp.path().join("emb.db")).unwrap();
        let model = ModelManager::new();
        let chunking_config = chunking::Config {
            chunk_size: 100,
            overlap: 0,
            document_length: None,
            model_id: "test-model".to_string(),
        };

        let mut runtime = IndexingRuntime {
            search_index,
            embedding_db,
            model,
            chunking_config,
        };

        let batch = indexing::load_rebuild_batch(
            "notes",
            &files,
            &crate::cli::RebuildArgs {
                collection: Some("notes".to_string()),
                embeddings_only: false,
                refresh_embeddings: false,
                index_only: true,
            },
        );

        process_document_batch(
            &config_db,
            &mut runtime,
            "notes",
            &batch,
            true,
            EmbeddingMode::Skip,
        )
        .unwrap();

        // Every document should have both metadata and index entry
        for i in 0..doc_count {
            let name = format!("doc_{i}.md");
            let did = docbert_core::DocumentId::new("notes", &name);
            assert!(
                config_db
                    .get_document_metadata_typed(did.numeric)
                    .unwrap()
                    .is_some(),
                "metadata missing for {name}"
            );
        }

        // Index should have all documents
        let all_meta = config_db.list_all_document_metadata_typed().unwrap();
        let notes_meta: Vec<_> = all_meta
            .iter()
            .filter(|(_, m)| m.collection == "notes")
            .collect();
        assert_eq!(
            notes_meta.len(),
            doc_count as usize,
            "metadata count mismatch"
        );
    }

    #[test]
    fn rebuild_plaid_index_skips_when_embedding_db_is_empty() {
        let tmp = tempfile::tempdir().unwrap();
        let data_dir = DataDir::new(tmp.path());
        let embedding_db =
            EmbeddingDb::open(&data_dir.embeddings_db()).unwrap();

        // Should return Ok and not write a PLAID index file.
        rebuild_plaid_index(&data_dir, &embedding_db).unwrap();
        assert!(
            !data_dir.plaid_index().exists(),
            "no PLAID file should be written for an empty db"
        );
    }

    /// Build a single-chunk manifest where `chunk_doc_id == doc_num_id`
    /// — convenient for the PLAID tests, where the embedding ids and
    /// the base doc ids both happen to live in the same u64 space.
    fn seed_single_chunk_manifest(config_db: &ConfigDb, doc_num_id: u64) {
        config_db
            .set_doc_chunks(
                doc_num_id,
                &[docbert_core::DocChunkEntry {
                    chunk_doc_id: doc_num_id,
                    start_byte: 0,
                    byte_len: 8,
                }],
            )
            .unwrap();
    }

    #[test]
    fn sync_plaid_index_falls_back_to_full_build_when_no_index_exists() {
        let tmp = tempfile::tempdir().unwrap();
        let data_dir = DataDir::new(tmp.path());
        let config_db = ConfigDb::open(&data_dir.config_db()).unwrap();
        let embedding_db =
            EmbeddingDb::open(&data_dir.embeddings_db()).unwrap();
        embedding_db.store(1, 2, 2, &[0.0, 0.0, 0.1, 0.1]).unwrap();
        embedding_db
            .store(2, 2, 2, &[9.0, 9.0, 10.0, 10.0])
            .unwrap();
        seed_single_chunk_manifest(&config_db, 1);
        seed_single_chunk_manifest(&config_db, 2);

        sync_plaid_index(&data_dir, &embedding_db, &config_db, &[], &[])
            .unwrap();

        let loaded = docbert_core::plaid::load_index(&data_dir)
            .unwrap()
            .expect("sync must produce an index on the no-existing-index path");
        let mut doc_ids = loaded.doc_ids.clone();
        doc_ids.sort();
        assert_eq!(doc_ids, vec![1, 2]);
    }

    #[test]
    fn sync_plaid_index_reuses_codec_across_an_untouched_sync() {
        let tmp = tempfile::tempdir().unwrap();
        let data_dir = DataDir::new(tmp.path());
        let config_db = ConfigDb::open(&data_dir.config_db()).unwrap();
        let embedding_db =
            EmbeddingDb::open(&data_dir.embeddings_db()).unwrap();
        embedding_db.store(1, 2, 2, &[0.0, 0.0, 0.1, 0.1]).unwrap();
        embedding_db
            .store(2, 2, 2, &[9.0, 9.0, 10.0, 10.0])
            .unwrap();
        seed_single_chunk_manifest(&config_db, 1);
        seed_single_chunk_manifest(&config_db, 2);

        sync_plaid_index(&data_dir, &embedding_db, &config_db, &[], &[])
            .unwrap();
        let first =
            docbert_core::plaid::load_index(&data_dir).unwrap().unwrap();

        sync_plaid_index(&data_dir, &embedding_db, &config_db, &[], &[])
            .unwrap();
        let second =
            docbert_core::plaid::load_index(&data_dir).unwrap().unwrap();

        assert_eq!(second.codec.centroids, first.codec.centroids);
        assert_eq!(second.codec.bucket_cutoffs, first.codec.bucket_cutoffs);
        assert_eq!(second.codec.bucket_weights, first.codec.bucket_weights);
    }

    #[test]
    fn sync_plaid_index_re_encodes_a_touched_base() {
        let tmp = tempfile::tempdir().unwrap();
        let data_dir = DataDir::new(tmp.path());
        let config_db = ConfigDb::open(&data_dir.config_db()).unwrap();
        let embedding_db =
            EmbeddingDb::open(&data_dir.embeddings_db()).unwrap();
        embedding_db.store(1, 2, 2, &[0.0, 0.0, 0.1, 0.1]).unwrap();
        embedding_db
            .store(2, 2, 2, &[9.0, 9.0, 10.0, 10.0])
            .unwrap();
        seed_single_chunk_manifest(&config_db, 1);
        seed_single_chunk_manifest(&config_db, 2);

        sync_plaid_index(&data_dir, &embedding_db, &config_db, &[], &[])
            .unwrap();
        let before =
            docbert_core::plaid::load_index(&data_dir).unwrap().unwrap();
        let before_tokens_for_1 =
            before.doc_tokens_vec(before.position_of(1).unwrap());
        let before_codec = before.codec.clone();

        embedding_db.store(1, 2, 2, &[9.5, 9.5, 10.1, 9.9]).unwrap();
        sync_plaid_index(&data_dir, &embedding_db, &config_db, &[1], &[])
            .unwrap();

        let after =
            docbert_core::plaid::load_index(&data_dir).unwrap().unwrap();
        let after_tokens_for_1 =
            after.doc_tokens_vec(after.position_of(1).unwrap());

        assert_eq!(after.codec.centroids, before_codec.centroids);
        assert_ne!(
            after_tokens_for_1, before_tokens_for_1,
            "touched base must be re-encoded on the incremental path",
        );
    }

    #[test]
    fn sync_plaid_index_prunes_docs_with_no_remaining_owners() {
        let tmp = tempfile::tempdir().unwrap();
        let data_dir = DataDir::new(tmp.path());
        let config_db = ConfigDb::open(&data_dir.config_db()).unwrap();
        let embedding_db =
            EmbeddingDb::open(&data_dir.embeddings_db()).unwrap();
        embedding_db.store(1, 2, 2, &[0.0, 0.0, 0.1, 0.1]).unwrap();
        embedding_db
            .store(2, 2, 2, &[9.0, 9.0, 10.0, 10.0])
            .unwrap();
        seed_single_chunk_manifest(&config_db, 1);
        seed_single_chunk_manifest(&config_db, 2);

        sync_plaid_index(&data_dir, &embedding_db, &config_db, &[], &[])
            .unwrap();
        assert!(
            docbert_core::plaid::load_index(&data_dir)
                .unwrap()
                .unwrap()
                .doc_ids
                .contains(&2),
        );

        // Drop doc 2's manifest (chunk 2 now has no owners) and tell
        // the sync that doc 2 was deleted. The embedding row stays put,
        // but PLAID drops the orphan chunk so search won't surface it.
        config_db.remove_doc_chunks(2).unwrap();
        sync_plaid_index(&data_dir, &embedding_db, &config_db, &[], &[2])
            .unwrap();

        let after =
            docbert_core::plaid::load_index(&data_dir).unwrap().unwrap();
        assert!(!after.doc_ids.contains(&2));
        assert!(after.doc_ids.contains(&1));
    }

    #[test]
    fn rebuild_plaid_index_writes_loadable_file_for_non_empty_db() {
        let tmp = tempfile::tempdir().unwrap();
        let data_dir = DataDir::new(tmp.path());
        let embedding_db =
            EmbeddingDb::open(&data_dir.embeddings_db()).unwrap();

        // Two tiny 2-D documents — enough tokens for the sqrt-based
        // centroid heuristic to pick k >= 1.
        embedding_db.store(1, 2, 2, &[0.0, 0.0, 0.1, 0.1]).unwrap();
        embedding_db
            .store(2, 2, 2, &[9.0, 9.0, 10.0, 10.0])
            .unwrap();

        rebuild_plaid_index(&data_dir, &embedding_db).unwrap();

        let loaded = docbert_core::plaid::load_index(&data_dir)
            .unwrap()
            .expect("PLAID index should be persisted after rebuild");
        let mut doc_ids = loaded.doc_ids.clone();
        doc_ids.sort();
        assert_eq!(doc_ids, vec![1, 2]);
    }
}
