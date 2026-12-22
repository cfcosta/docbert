use std::path::{Path, PathBuf};

use docbert_core::{
    ConfigDb,
    DocumentId,
    EmbeddingDb,
    SearchIndex,
    incremental::DocumentMetadata,
};
use rmcp::{
    ServiceExt,
    model::{
        CallToolRequestParams,
        ReadResourceRequestParams,
        ResourceContents,
    },
    transport::{ConfigureCommandExt, TokioChildProcess},
};
use serde_json::json;

fn setup_config(
    config_db: &ConfigDb,
    collection_path: &Path,
) -> Result<(), Box<dyn std::error::Error>> {
    config_db.set_collection("notes", collection_path.to_str().unwrap())?;
    config_db.set_context("bert://notes", "Test notes")?;
    Ok(())
}

fn setup_fixture(data_dir: &Path) -> Result<(), Box<dyn std::error::Error>> {
    let collection_dir = data_dir.join("notes");
    std::fs::create_dir_all(&collection_dir)?;
    std::fs::write(
        collection_dir.join("hello.md"),
        "Hello world\nSecond line\n",
    )?;

    let config_db = ConfigDb::open(&data_dir.join("config.db"))?;
    setup_config(&config_db, &collection_dir)?;
    let did = DocumentId::new("notes", "hello.md");
    config_db.set_document_metadata_typed(
        did.numeric,
        &DocumentMetadata {
            collection: "notes".to_string(),
            relative_path: "hello.md".to_string(),
            mtime: 1,
        },
    )?;

    let tantivy_dir = data_dir.join("tantivy");
    std::fs::create_dir_all(&tantivy_dir)?;
    let index = SearchIndex::open(&tantivy_dir)?;
    let mut writer = index.writer(15_000_000)?;
    index.add_document(
        &writer,
        "testid",
        1,
        "notes",
        "hello.md",
        "Hello",
        "Hello world",
        1,
    )?;
    writer.commit()?;

    Ok(())
}

fn setup_empty_mcp_runtime(
    data_dir: &Path,
) -> Result<(), Box<dyn std::error::Error>> {
    let _config_db = ConfigDb::open(&data_dir.join("config.db"))?;
    let tantivy_dir = data_dir.join("tantivy");
    std::fs::create_dir_all(&tantivy_dir)?;
    let _index = SearchIndex::open(&tantivy_dir)?;
    Ok(())
}

fn run_sync(
    data_dir: &Path,
) -> Result<std::process::Output, Box<dyn std::error::Error>> {
    Ok(std::process::Command::new(docbert_bin()?)
        .arg("--data-dir")
        .arg(data_dir)
        .arg("sync")
        .output()?)
}

#[tokio::test]
async fn mcp_server_allows_sync_while_running()
-> Result<(), Box<dyn std::error::Error>> {
    let tempdir = tempfile::tempdir()?;
    setup_empty_mcp_runtime(tempdir.path())?;

    let bin = docbert_bin()?;
    let transport = TokioChildProcess::new(
        tokio::process::Command::new(bin).configure(|cmd| {
            cmd.arg("mcp").env("DOCBERT_DATA_DIR", tempdir.path());
        }),
    )?;

    let client = ().serve(transport).await?;
    let tools = client.peer().list_all_tools().await?;
    assert!(
        !tools.is_empty(),
        "expected docbert MCP server to advertise tools"
    );

    let sync = run_sync(tempdir.path())?;
    assert!(
        sync.status.success(),
        "docbert sync failed while mcp was running\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&sync.stdout),
        String::from_utf8_lossy(&sync.stderr)
    );
    assert!(
        String::from_utf8_lossy(&sync.stderr)
            .contains("No collections to sync.")
    );

    let tools_after = client.peer().list_all_tools().await?;
    assert_eq!(tools_after.len(), tools.len());

    client.cancel().await?;
    Ok(())
}

#[tokio::test]
async fn mcp_stdio_search_roundtrip() -> Result<(), Box<dyn std::error::Error>>
{
    let tempdir = tempfile::tempdir()?;
    setup_fixture(tempdir.path())?;

    let bin = docbert_bin()?;
    let transport = TokioChildProcess::new(
        tokio::process::Command::new(bin).configure(|cmd| {
            cmd.arg("mcp").env("DOCBERT_DATA_DIR", tempdir.path());
        }),
    )?;

    let client = ().serve(transport).await?;

    let tools = client.peer().list_all_tools().await?;
    assert!(
        !tools.is_empty(),
        "expected docbert MCP server to advertise tools"
    );
    let mut names: Vec<_> = tools.iter().map(|t| t.name.as_ref()).collect();
    names.sort_unstable();
    assert_eq!(
        names,
        [
            "bm25_search",
            "get",
            "multi_get",
            "search",
            "semantic_search",
            "status"
        ]
    );
    for tool in &tools {
        assert!(
            !tool.input_schema.contains_key("$schema"),
            "tool {} should omit $schema for MCP client compatibility",
            tool.name
        );
        if let Some(output_schema) = &tool.output_schema {
            assert!(
                !output_schema.contains_key("$schema"),
                "tool {} output schema should omit $schema for MCP client compatibility",
                tool.name
            );
        }
    }

    let args = json!({
        "query": "Hello",
        "limit": 5,
        "bm25Only": true,
        "noFuzzy": true,
        "includeSnippet": false
    });

    let result = client
        .peer()
        .call_tool(
            CallToolRequestParams::new("search")
                .with_arguments(args.as_object().unwrap().clone()),
        )
        .await?;

    let structured = result.structured_content.expect("structured content");
    let results = structured
        .get("results")
        .and_then(|v| v.as_array())
        .expect("results array");

    assert_eq!(results.len(), 1);
    assert_eq!(
        results[0].get("collection").and_then(|v| v.as_str()),
        Some("notes")
    );

    let did = DocumentId::new("notes", "hello.md");

    for reference in [did.to_string(), did.short.clone()] {
        let get_args = json!({
            "reference": reference,
            "lineNumbers": true,
            "endLine": 1
        });
        let get_result = client
            .peer()
            .call_tool(
                CallToolRequestParams::new("get")
                    .with_arguments(get_args.as_object().unwrap().clone()),
            )
            .await?;
        let get_resource = get_result
            .content
            .iter()
            .find_map(|c| c.as_resource())
            .expect("get resource");
        match &get_resource.resource {
            ResourceContents::TextResourceContents { text, .. } => {
                assert!(text.contains("<!-- Context: Test notes -->"));
                assert!(text.contains("1: Hello world"));
            }
            _ => panic!("expected text resource"),
        }
    }

    let resource_result = client
        .peer()
        .read_resource(ReadResourceRequestParams::new("bert://notes/hello.md"))
        .await?;
    let resource = resource_result.contents.first().expect("resource content");
    match resource {
        ResourceContents::TextResourceContents { text, .. } => {
            assert!(text.contains("<!-- Context: Test notes -->"));
            assert!(text.contains("1: Hello world"));
        }
        _ => panic!("expected text resource"),
    }

    client.cancel().await?;
    Ok(())
}

#[tokio::test]
#[ignore = "set DOCBERT_MODEL to a local GTE-ModernColBERT-v1 snapshot"]
async fn semantic_mcp_search_uses_refreshed_embeddings()
-> Result<(), Box<dyn std::error::Error>> {
    let model = PathBuf::from(
        std::env::var_os("DOCBERT_MODEL").expect("local model directory"),
    );
    assert!(model.is_dir());
    let tempdir = tempfile::tempdir()?;
    let notes = tempdir.path().join("notes");
    std::fs::create_dir(&notes)?;
    let documents = [
        (
            "bread.md",
            "Mix sourdough starter with water, flour and salt. Let the dough rise before baking the bread.",
        ),
        (
            "ocean.md",
            "Marine biologists study fish populations and coral reefs along the coast.",
        ),
        (
            "astronomy.md",
            "Jupiter is a gas giant with several moons that orbit the planet.",
        ),
        (
            "storage.md",
            "The database stores records on disk and maintains an index of keys for fast queries.",
        ),
        (
            "music.md",
            "The orchestra played a symphony with strings, brass and woodwind instruments.",
        ),
    ];
    for (name, sentence) in documents {
        std::fs::write(notes.join(name), format!("{sentence}\n").repeat(5))?;
    }
    setup_config(&ConfigDb::open(&tempdir.path().join("config.db"))?, &notes)?;
    let sync = run_sync(tempdir.path())?;
    assert!(
        sync.status.success(),
        "sync failed\n{}",
        String::from_utf8_lossy(&sync.stderr)
    );
    // Simulate a cached vector from an older encoder revision. Rebuild
    // normally reuses the same chunk ID, even if the arithmetic changed.
    let cache = tempdir.path().join("embeddings.db");
    let (id, original) = {
        let db = EmbeddingDb::open(&cache)?;
        let id = db.list_ids()?[0];
        let row = db.load(id)?.unwrap();
        assert!(row.data.iter().any(|&v| v != 0.));
        db.store(id, row.num_tokens, row.dimension, &vec![0.; row.data.len()])?;
        (id, row)
    };
    for refresh in [false, true] {
        let mut command = std::process::Command::new(docbert_bin()?);
        command.arg("--data-dir").arg(tempdir.path()).arg("rebuild");
        if refresh {
            command.args(["--refresh-embeddings", "--embeddings-only"]);
        }
        let result = command.output()?;
        assert!(
            result.status.success(),
            "rebuild failed\n{}",
            String::from_utf8_lossy(&result.stderr)
        );
        let row = EmbeddingDb::open(&cache)?.load(id)?.unwrap();
        if refresh {
            assert_eq!(row.data, original.data);
        } else {
            assert!(row.data.iter().all(|&v| v == 0.));
        }
    }
    let transport = TokioChildProcess::new(
        tokio::process::Command::new(docbert_bin()?).configure(|cmd| {
            cmd.arg("mcp").env("DOCBERT_DATA_DIR", tempdir.path());
        }),
    )?;
    let client = ().serve(transport).await?;
    let status = client
        .peer()
        .call_tool(CallToolRequestParams::new("status"))
        .await?;
    assert_eq!(
        status.structured_content.unwrap()["documents"],
        documents.len()
    );
    let mut bread_results = None;
    for (query, path) in [
        ("How do I bake sourdough bread?", "bread.md"),
        ("What type of planet is Jupiter?", "astronomy.md"),
        ("How do I bake sourdough bread?", "bread.md"),
    ] {
        let args = json!({ "query": query, "limit": 3 });
        let result = client
            .peer()
            .call_tool(
                CallToolRequestParams::new("semantic_search")
                    .with_arguments(args.as_object().unwrap().clone()),
            )
            .await?;
        let content = result
            .structured_content
            .expect("structured search results");
        let hit = &content["results"][0];
        assert_eq!(hit["collection"], "notes", "{content}");
        assert_eq!(hit["path"], path, "{content}");
        assert!(
            hit["score"]
                .as_f64()
                .is_some_and(|score| score.is_finite() && score > 0.)
        );
        eprintln!("{query} -> {path} score={}", hit["score"]);
        if path == "bread.md" {
            assert_eq!(
                bread_results.get_or_insert_with(|| content.clone()),
                &content
            );
        }
    }
    client.cancel().await?;
    Ok(())
}

fn docbert_bin() -> Result<PathBuf, Box<dyn std::error::Error>> {
    if let Ok(bin) = std::env::var("CARGO_BIN_EXE_docbert") {
        return Ok(PathBuf::from(bin));
    }

    let mut path = std::env::current_exe()?;
    path.pop();
    if path.ends_with("deps") {
        path.pop();
    }
    path.push("docbert");

    if cfg!(windows) {
        path.set_extension("exe");
    }

    Ok(path)
}
