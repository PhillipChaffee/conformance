//! Conformance client adapter for sendspin-rs.
//!
//! Built on the library's public API only: `ProtocolClientBuilder` connects out
//! or accepts the server's connection, and the split `Connection` delivers the
//! messages and role sessions this adapter reads its evidence from. The library
//! owns the transport, so the adapter never sees a raw frame or a message the
//! client sent, and it reports that evidence as `null`.

use clap::Parser;
use sendspin::audio::decode::{Decoder, StreamDecoder};
use sendspin::audio::{OutputError, PlayerEvent, PlayerSession, StreamPlayerConfig};
use sendspin::protocol::messages::{
    ArtworkChannel, ArtworkSource, ArtworkV1Support, AudioFormatSpec, ControllerState, ImageFormat,
    Message, MetadataState, PlayerState, PlayerStateCommand, PlayerV1Support, RepeatMode,
    ServerState,
};
use sendspin::roles::{ArtworkEvent, ArtworkOutput, ArtworkSession};
use sendspin::{Controller, MemoryStore, ProtocolClient, ProtocolClientBuilder};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Duration, Instant};
use tokio::time::sleep;

// `PlayerState` has no `format` field, and the library's only format request is
// `stream/request-format`, which RC1 replaced with that field.
const FORMAT_PREFERENCE_NOT_SUPPORTED_REASON: &str =
    "sendspin-rs exposes no way to set the client/state player format, so the adapter cannot \
     send the format preference this scenario asks for";

#[derive(Parser, Debug, Clone)]
struct Args {
    #[arg(long)]
    client_name: String,
    // Accepted for CLI symmetry with the other adapters. sendspin-rs derives the
    // `client_id` it sends from an identity key it generates, and does not
    // expose it.
    #[arg(long)]
    client_id: String,
    #[arg(long)]
    summary: PathBuf,
    #[arg(long)]
    ready: PathBuf,
    #[arg(long)]
    registry: PathBuf,
    #[arg(long, default_value = "client-initiated-pcm")]
    scenario_id: String,
    #[arg(long, default_value = "client")]
    initiator_role: String,
    #[arg(long, default_value = "pcm")]
    preferred_codec: String,
    #[arg(long, default_value = "Sendspin Conformance Server")]
    server_name: String,
    #[arg(long, default_value = "conformance-server")]
    server_id: String,
    #[arg(long, default_value_t = 30.0)]
    timeout_seconds: f64,
    #[arg(long, default_value_t = 8928)]
    port: u16,
    #[arg(long, default_value = "/sendspin")]
    path: String,
    #[arg(long, default_value = "info")]
    log_level: String,
    // The metadata and controller values below are accepted for CLI symmetry
    // with the server. The client reports what it received, not these.
    #[arg(long, default_value = "Almost Silent")]
    metadata_title: String,
    #[arg(long, default_value = "Sendspin Conformance")]
    metadata_artist: String,
    #[arg(long, default_value = "Sendspin")]
    metadata_album_artist: String,
    #[arg(long, default_value = "Protocol Fixtures")]
    metadata_album: String,
    #[arg(long, default_value = "https://example.invalid/almost-silent.jpg")]
    metadata_artwork_url: String,
    #[arg(long, default_value_t = 2026)]
    metadata_year: i32,
    #[arg(long, default_value_t = 1)]
    metadata_track: i32,
    #[arg(long, default_value_t = 12_000)]
    metadata_track_progress: i64,
    #[arg(long, default_value_t = 180_000)]
    metadata_track_duration: i64,
    #[arg(long, default_value_t = 1_000)]
    metadata_playback_speed: i32,
    #[arg(long, default_value = "next")]
    controller_command: String,
    #[arg(long, default_value = "all")]
    controller_repeat: String,
    #[arg(long, default_value = "false")]
    controller_shuffle: String,
    #[arg(long, default_value = "jpeg")]
    artwork_format: String,
    #[arg(long, default_value_t = 256)]
    artwork_width: u32,
    #[arg(long, default_value_t = 256)]
    artwork_height: u32,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum RoleFamily {
    Player,
    Metadata,
    Controller,
    Artwork,
}

fn role_family(scenario_id: &str) -> Option<RoleFamily> {
    match scenario_id {
        "client-initiated-pcm"
        | "server-initiated-pcm"
        | "server-initiated-pcm-24bit"
        | "server-initiated-flac"
        | "server-initiated-protocol-baseline-v1"
        | "server-initiated-audio-chunk-framing"
        | "client-initiated-state-format-pcm"
        | "client-initiated-state-format-flac" => Some(RoleFamily::Player),
        "client-initiated-metadata" | "server-initiated-metadata" => Some(RoleFamily::Metadata),
        "client-initiated-controller" | "server-initiated-controller" => {
            Some(RoleFamily::Controller)
        }
        "client-initiated-artwork" | "server-initiated-artwork" => Some(RoleFamily::Artwork),
        _ => None,
    }
}

fn is_state_format_scenario(scenario_id: &str) -> bool {
    matches!(
        scenario_id,
        "client-initiated-state-format-pcm" | "client-initiated-state-format-flac"
    )
}

fn hex_lower(bytes: &[u8]) -> String {
    let mut output = String::with_capacity(bytes.len() * 2);
    for byte in bytes {
        output.push_str(&format!("{byte:02x}"));
    }
    output
}

fn write_json(path: &Path, value: &Value) -> Result<(), String> {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent).map_err(|err| err.to_string())?;
    }
    let content = serde_json::to_string_pretty(value).map_err(|err| err.to_string())?;
    fs::write(path, format!("{content}\n")).map_err(|err| err.to_string())
}

fn register_endpoint(registry_path: &Path, client_name: &str, url: &str) -> Result<(), String> {
    let mut payload = if registry_path.exists() {
        serde_json::from_str::<Value>(
            &fs::read_to_string(registry_path).map_err(|err| err.to_string())?,
        )
        .unwrap_or_else(|_| json!({}))
    } else {
        json!({})
    };
    payload[client_name] = json!({ "url": url });
    write_json(registry_path, &payload)
}

async fn wait_for_server_url(
    registry_path: &Path,
    server_name: &str,
    timeout_s: f64,
) -> Result<String, String> {
    let deadline = Instant::now() + Duration::from_secs_f64(timeout_s);
    while Instant::now() < deadline {
        if let Ok(content) = fs::read_to_string(registry_path) {
            if let Ok(value) = serde_json::from_str::<Value>(&content) {
                if let Some(url) = value
                    .get(server_name)
                    .and_then(|entry| entry.get("url"))
                    .and_then(|url| url.as_str())
                {
                    return Ok(url.to_string());
                }
            }
        }
        sleep(Duration::from_millis(100)).await;
    }
    Err(format!("Timed out waiting for server {server_name:?}"))
}

fn supported_formats(args: &Args) -> Vec<AudioFormatSpec> {
    // Every entry is at the fixture's native rate and channel count.
    let format = |codec: &str, bit_depth: u8| AudioFormatSpec {
        codec: codec.to_string(),
        channels: 1,
        sample_rate: 8000,
        bit_depth,
    };
    match args.scenario_id.as_str() {
        "server-initiated-pcm-24bit" => vec![format("pcm", 24)],
        // The server starts in the first entry; the scenario's preference
        // targets the second.
        "client-initiated-state-format-pcm" => vec![format("pcm", 24), format("pcm", 16)],
        "client-initiated-state-format-flac" => vec![format("pcm", 16), format("flac", 16)],
        _ if args.preferred_codec == "flac" => vec![format("flac", 16)],
        _ => vec![format("pcm", 16)],
    }
}

fn artwork_format(raw: &str) -> Result<ImageFormat, String> {
    match raw {
        "jpeg" => Ok(ImageFormat::Jpeg),
        "png" => Ok(ImageFormat::Png),
        "bmp" => Ok(ImageFormat::Bmp),
        other => Err(format!("Unsupported artwork format: {other}")),
    }
}

fn client_builder(args: &Args, family: RoleFamily) -> Result<ProtocolClientBuilder, String> {
    // A fresh identity each run. The library holds no long-term PSK and offers
    // no way to provision the one the harness derives, so every session is an
    // unpaired one, which the client admits only with unpaired access on.
    let base = ProtocolClientBuilder::builder()
        .persistence(Arc::new(MemoryStore::new()))
        .unpaired_access(true)
        .name(args.client_name.clone())
        .product_name(Some("sendspin-rs Conformance Client".to_string()))
        .manufacturer(Some("Sendspin Conformance".to_string()))
        .software_version(Some("0.1.0".to_string()));
    Ok(match family {
        RoleFamily::Player => base
            .player_v1_support(PlayerV1Support {
                supported_formats: supported_formats(args),
                buffer_capacity: 2_000_000,
                supported_commands: vec!["volume".to_string(), "mute".to_string()],
            })
            // Every field the library lets an application report. The adapter
            // plays nothing, so it needs no lead time and no buffer.
            .initial_player_state(PlayerState {
                volume: Some(100),
                muted: Some(false),
                static_delay_ms: Some(0),
                required_lead_time_ms: Some(0),
                min_buffer_ms: Some(0),
                supported_commands: Some(vec![PlayerStateCommand::SetStaticDelay]),
            })
            .build(),
        RoleFamily::Metadata => base.metadata().build(),
        RoleFamily::Controller => base.controller().build(),
        RoleFamily::Artwork => base
            .artwork_v1_support(ArtworkV1Support {
                channels: vec![ArtworkChannel {
                    source: ArtworkSource::Album,
                    format: artwork_format(&args.artwork_format)?,
                    media_width: args.artwork_width,
                    media_height: args.artwork_height,
                }],
            })
            .build(),
    })
}

/// The adapter hashes the encoded image it is handed and commits nothing.
struct DiscardArtwork;

impl ArtworkOutput for DiscardArtwork {
    type Prepared = ();

    fn commit(&self, _channel: u8, _prepared: Self::Prepared) -> Result<(), OutputError> {
        Ok(())
    }

    fn end(&self) -> Result<(), OutputError> {
        Ok(())
    }
}

fn stream_format(stream: &StreamPlayerConfig) -> Value {
    json!({
        "codec": stream.codec,
        "sample_rate": stream.sample_rate,
        "channels": stream.channels,
        "bit_depth": stream.bit_depth,
    })
}

fn normalize_metadata(metadata: &MetadataState) -> Value {
    json!({
        "title": metadata.title,
        "artist": metadata.artist,
        "album_artist": metadata.album_artist,
        "album": metadata.album,
        "artwork_url": metadata.artwork_url,
        "year": metadata.year,
        "track": metadata.track,
        "progress": metadata.progress.as_ref().map(|progress| json!({
            "track_progress": progress.track_progress,
            "track_duration": progress.track_duration,
            "playback_speed": progress.playback_speed,
        })),
    })
}

fn normalize_controller(controller: &ControllerState) -> Value {
    json!({
        "supported_commands": controller.supported_commands,
        "volume": controller.volume,
        "muted": controller.muted,
        "repeat": controller.repeat,
        "shuffle": controller.shuffle,
    })
}

async fn send_controller_command(controller: &Controller, command: &str) -> Result<(), String> {
    let sent = match command {
        "play" => controller.play().await,
        "pause" => controller.pause().await,
        "stop" => controller.stop().await,
        "next" => controller.next().await,
        "previous" => controller.previous().await,
        "repeat_off" => controller.repeat(RepeatMode::Off).await,
        "repeat_one" => controller.repeat(RepeatMode::One).await,
        "repeat_all" => controller.repeat(RepeatMode::All).await,
        "shuffle" => controller.shuffle(true).await,
        "unshuffle" => controller.shuffle(false).await,
        "switch" => controller.switch().await,
        other => {
            return Err(format!(
                "The adapter cannot send controller command {other:?}, which needs a value"
            ))
        }
    };
    sent.map_err(|err| format!("Failed to send controller command {command:?}: {err}"))
}

/// What one session observed, as the summary reports it.
#[derive(Default)]
struct Evidence {
    peer_hello: Option<Value>,
    server: Option<Value>,
    /// The first thing that went wrong. It fails the run once the session ends.
    failure: Option<String>,

    stream: Option<StreamPlayerConfig>,
    decoder: Option<StreamDecoder>,
    stream_format_count: usize,
    initial_format: Option<Value>,
    final_format: Option<Value>,
    audio_chunk_count: usize,
    encoded_hasher: Sha256,
    encoded_byte_count: usize,
    pcm_hasher: Sha256,
    pcm_sample_count: usize,
    pcm_incomplete: bool,

    server_state_count: usize,
    metadata_update_count: usize,
    received_metadata: Option<Value>,
    first_metadata_state: Option<Value>,

    received_controller_state: Option<Value>,
    sent_controller_command: Option<Value>,

    artwork_stream: Option<Value>,
    artwork_channel: Option<u8>,
    artwork_count: usize,
    artwork_byte_count: usize,
    artwork_hasher: Sha256,
}

impl Evidence {
    fn fail(&mut self, reason: String) {
        if self.failure.is_none() {
            self.failure = Some(reason);
        }
    }

    fn on_player_event(&mut self, event: PlayerEvent) {
        match event {
            PlayerEvent::Start(config) => {
                let format = stream_format(&config);
                let current = self.final_format.as_ref().or(self.initial_format.as_ref());
                if current != Some(&format) {
                    self.stream_format_count += 1;
                    if current.is_some() {
                        self.final_format = Some(format);
                    } else {
                        self.initial_format = Some(format);
                    }
                }
                self.decoder = match StreamDecoder::new(&config) {
                    Ok(decoder) => Some(decoder),
                    Err(err) => {
                        self.pcm_incomplete = true;
                        self.fail(format!(
                            "sendspin-rs cannot decode the stream/start player format: {err}"
                        ));
                        None
                    }
                };
                self.stream = Some(config);
            }
            PlayerEvent::Audio(work) => {
                // The payload as the library split it off the chunk.
                let data = work.data();
                self.audio_chunk_count += 1;
                self.encoded_byte_count += data.len();
                self.encoded_hasher.update(data);
                if self.stream.is_none() {
                    self.pcm_incomplete = true;
                    self.fail("Received audio before stream/start".to_string());
                }
                let Some(decoder) = self.decoder.as_ref() else {
                    return;
                };
                match decoder.decode(data) {
                    Ok(samples) => {
                        // The decoder widens every depth to full-scale i32, so
                        // this is the canonical float sample, exact for 16 and
                        // 24 bits.
                        for sample in samples.iter() {
                            let canonical = *sample as f32 / 2_147_483_648.0;
                            self.pcm_hasher.update(canonical.to_le_bytes());
                        }
                        self.pcm_sample_count += samples.len();
                    }
                    Err(err) => {
                        // A hash over part of the stream would read as a
                        // decode of all of it.
                        self.pcm_incomplete = true;
                        self.decoder = None;
                        self.fail(format!(
                            "sendspin-rs could not decode audio chunk {} ({} bytes): {err}",
                            self.audio_chunk_count,
                            data.len()
                        ));
                    }
                }
            }
            PlayerEvent::Clear | PlayerEvent::End | PlayerEvent::OutputLost(_) => {}
        }
    }

    fn on_artwork_event(&mut self, event: ArtworkEvent<()>) {
        match event {
            ArtworkEvent::Start(config) => {
                self.artwork_stream = serde_json::to_value(&config).ok();
            }
            // An empty frame clears the channel and carries no image.
            ArtworkEvent::Data(work) if !work.is_clear() => {
                self.artwork_channel = Some(work.channel());
                self.artwork_count += 1;
                self.artwork_byte_count += work.data().len();
                self.artwork_hasher.update(work.data());
            }
            ArtworkEvent::Data(_) | ArtworkEvent::End => {}
        }
    }

    async fn on_server_state(&mut self, args: &Args, controller: &Controller, state: ServerState) {
        self.server_state_count += 1;
        if let Some(metadata) = state.metadata.as_ref() {
            self.metadata_update_count += 1;
            self.received_metadata = Some(normalize_metadata(metadata));
            if self.first_metadata_state.is_none() {
                self.first_metadata_state = Some(json!({
                    "update_index": self.server_state_count,
                    "timestamp_us": metadata.timestamp,
                }));
            }
        }
        if let Some(state) = state.controller.as_ref() {
            self.received_controller_state = Some(normalize_controller(state));
            if role_family(&args.scenario_id) == Some(RoleFamily::Controller)
                && self.sent_controller_command.is_none()
                && self.failure.is_none()
                && state.supported_commands.contains(&args.controller_command)
            {
                match send_controller_command(controller, &args.controller_command).await {
                    Ok(()) => {
                        self.sent_controller_command =
                            Some(json!({ "command": args.controller_command }));
                    }
                    Err(reason) => self.fail(reason),
                }
            }
        }
    }

    fn summary(&self, args: &Args, status: &str, reason: Option<&str>) -> Value {
        let mut summary = json!({
            "status": status,
            "reason": reason,
            "implementation": "sendspin-rs",
            "role": "client",
            "scenario_id": args.scenario_id,
            "initiator_role": args.initiator_role,
            "preferred_codec": args.preferred_codec,
            "client_name": args.client_name,
            // The library does not expose the `client_id` it derived and sent.
            "client_id": null,
            "peer_hello": self.peer_hello,
            "server": self.server,
        });

        match role_family(&args.scenario_id) {
            Some(RoleFamily::Metadata) => {
                summary["metadata"] = json!({
                    "update_count": self.metadata_update_count,
                    "received": self.received_metadata,
                    "first_object_state": self.first_metadata_state,
                });
            }
            Some(RoleFamily::Controller) => {
                summary["controller"] = json!({
                    "received_state": self.received_controller_state,
                    "sent_command": self.sent_controller_command,
                });
            }
            Some(RoleFamily::Artwork) => {
                summary["stream"] = self.artwork_stream.clone().unwrap_or(Value::Null);
                summary["artwork"] = json!({
                    "channel": self.artwork_channel,
                    "received_count": self.artwork_count,
                    "received_sha256": (self.artwork_count > 0)
                        .then(|| hex_lower(&self.artwork_hasher.clone().finalize())),
                    "byte_count": self.artwork_byte_count,
                });
            }
            Some(RoleFamily::Player) | None => {
                summary["stream"] = self
                    .stream
                    .as_ref()
                    .map(|stream| {
                        let mut value = stream_format(stream);
                        value["codec_header"] = json!(stream.codec_header);
                        value
                    })
                    .unwrap_or(Value::Null);
                summary["audio"] = json!({
                    "audio_chunk_count": self.audio_chunk_count,
                    "received_encoded_sha256": (self.audio_chunk_count > 0)
                        .then(|| hex_lower(&self.encoded_hasher.clone().finalize())),
                    "received_pcm_sha256": (self.pcm_sample_count > 0 && !self.pcm_incomplete)
                        .then(|| hex_lower(&self.pcm_hasher.clone().finalize())),
                    "received_sample_count": self.pcm_sample_count,
                });
            }
        }

        match args.scenario_id.as_str() {
            "server-initiated-audio-chunk-framing" => {
                summary["audio"]["received_encoded_byte_count"] = json!(self.encoded_byte_count);
                // The library hands over chunks it has already parsed, so no
                // frame is observable.
                summary["audio"]["received_chunk_frames"] = Value::Null;
            }
            "server-initiated-protocol-baseline-v1" => {
                // The library exposes neither the messages the client sent nor
                // an ordered trace of what it received.
                summary["protocol"] = Value::Null;
            }
            scenario_id if is_state_format_scenario(scenario_id) => {
                summary["renegotiation"] = json!({
                    "requested": null,
                    "initial_format": self.initial_format,
                    "final_format": self.final_format,
                    "stream_start_count": self.stream_format_count,
                });
            }
            _ => {}
        }

        summary
    }
}

fn error_summary(args: &Args, reason: &str) -> Value {
    Evidence::default().summary(args, "error", Some(reason))
}

async fn next_player_event(session: &mut Option<PlayerSession>) -> Option<PlayerEvent> {
    match session {
        Some(session) => session.recv().await,
        None => std::future::pending().await,
    }
}

async fn next_artwork_event(
    session: &mut Option<ArtworkSession<DiscardArtwork>>,
) -> Option<ArtworkEvent<()>> {
    match session {
        Some(session) => session.recv().await,
        None => std::future::pending().await,
    }
}

async fn run_session(args: &Args, family: RoleFamily, client: ProtocolClient) -> Value {
    let conn = client.split();
    let mut evidence = Evidence {
        // Rebuilt from the library's parsed `server/hello`, so a field the
        // library does not model is not shown.
        peer_hello: serde_json::to_value(Message::ServerHello(conn.server_hello.clone())).ok(),
        server: Some(json!({
            "server_id": conn.server_id,
            "name": conn.server_hello.name,
            "activation": conn.activation,
        })),
        ..Evidence::default()
    };

    // A dropped receiver tells the library not to buffer that role's data. No
    // output is attached to the player: the adapter reads the encoded audio
    // off each work item and never commits it.
    let mut player: Option<PlayerSession> =
        (family == RoleFamily::Player).then(|| conn.player.attach_empty());
    let mut artwork = (family == RoleFamily::Artwork).then(|| conn.artwork.attach(DiscardArtwork));
    drop(conn.visualizer);
    let mut messages = conn.messages;
    let controller = conn.controller;
    let _guard = conn.guard;

    // The server ends every scenario by disconnecting. A role session reports
    // nothing it still has queued once the connection has closed, so the
    // sessions are read first.
    let deadline = sleep(Duration::from_secs_f64(args.timeout_seconds));
    tokio::pin!(deadline);
    let timed_out = loop {
        tokio::select! {
            biased;
            event = next_player_event(&mut player) => match event {
                Some(event) => evidence.on_player_event(event),
                None => player = None,
            },
            event = next_artwork_event(&mut artwork) => match event {
                Some(event) => evidence.on_artwork_event(event),
                None => artwork = None,
            },
            message = messages.recv() => match message {
                Some(Message::ServerState(state)) => {
                    evidence.on_server_state(args, &controller, state).await;
                }
                Some(_) => {}
                None => break false,
            },
            () = &mut deadline => break true,
        }
    };

    if timed_out {
        evidence.fail("Timed out waiting for server disconnect".to_string());
    } else if is_state_format_scenario(&args.scenario_id) {
        evidence.fail(FORMAT_PREFERENCE_NOT_SUPPORTED_REASON.to_string());
    }
    match evidence.failure.clone() {
        Some(reason) => evidence.summary(args, "error", Some(&reason)),
        None => evidence.summary(args, "ok", None),
    }
}

async fn run_client_initiated(args: &Args, family: RoleFamily) -> Result<Value, String> {
    write_json(&args.ready, &ready(args, None))?;
    let builder = match client_builder(args, family) {
        Ok(builder) => builder,
        Err(reason) => return Ok(error_summary(args, &reason)),
    };
    let server_url =
        match wait_for_server_url(&args.registry, &args.server_name, args.timeout_seconds).await {
            Ok(server_url) => server_url,
            Err(reason) => return Ok(error_summary(args, &reason)),
        };
    let timeout = Duration::from_secs_f64(args.timeout_seconds);
    Ok(
        match tokio::time::timeout(timeout, builder.connect(server_url.as_str())).await {
            Err(_) => error_summary(args, &format!("Timed out connecting to {server_url}")),
            Ok(Err(err)) => {
                error_summary(args, &format!("Failed to connect to {server_url}: {err}"))
            }
            Ok(Ok(client)) => run_session(args, family, client).await,
        },
    )
}

async fn run_server_initiated(args: &Args, family: RoleFamily) -> Result<Value, String> {
    let listener = match client_builder(args, family) {
        Ok(builder) => builder.listen(("127.0.0.1", args.port)).await,
        Err(reason) => {
            write_json(&args.ready, &json!({ "status": "error" }))?;
            return Ok(error_summary(args, &reason));
        }
    };
    let listener = match listener {
        Ok(listener) => listener.path(args.path.clone()),
        Err(err) => {
            write_json(&args.ready, &json!({ "status": "error" }))?;
            return Ok(error_summary(args, &err.to_string()));
        }
    };
    let url = format!("ws://127.0.0.1:{}{}", args.port, args.path);
    register_endpoint(&args.registry, &args.client_name, &url)?;
    write_json(&args.ready, &ready(args, Some(&url)))?;

    // `accept` returns once the handshake has run through the first
    // `server/activate` and the initial `client/state`.
    let timeout = Duration::from_secs_f64(args.timeout_seconds);
    Ok(
        match tokio::time::timeout(timeout, listener.accept()).await {
            Err(_) => error_summary(args, "Timed out waiting for server connection"),
            Ok(Err(err)) => error_summary(args, &format!("Server connection failed: {err}")),
            Ok(Ok((client, _))) => run_session(args, family, client).await,
        },
    )
}

fn ready(args: &Args, url: Option<&str>) -> Value {
    let mut value = json!({
        "status": "ready",
        "scenario_id": args.scenario_id,
        "initiator_role": args.initiator_role,
    });
    if let Some(url) = url {
        value["url"] = Value::String(url.to_string());
    }
    value
}

async fn run(args: Args) -> Result<(), String> {
    let summary = match role_family(&args.scenario_id) {
        None => {
            write_json(&args.ready, &json!({ "status": "error" }))?;
            error_summary(
                &args,
                &format!(
                    "Harness gap, not a protocol result: the sendspin-rs client adapter does \
                     not handle scenario {}",
                    args.scenario_id
                ),
            )
        }
        Some(family) if args.initiator_role == "client" => {
            run_client_initiated(&args, family).await?
        }
        Some(family) => run_server_initiated(&args, family).await?,
    };

    write_json(&args.summary, &summary)?;
    print!("{summary}");

    if summary.get("status").and_then(|value| value.as_str()) == Some("ok") {
        Ok(())
    } else {
        Err(summary
            .get("reason")
            .and_then(|value| value.as_str())
            .unwrap_or("adapter failed")
            .to_string())
    }
}

#[tokio::main]
async fn main() {
    let args = Args::parse();
    // The library reports what it rejects or cannot parse through `log` only.
    env_logger::Builder::new()
        .parse_filters(&args.log_level)
        .init();
    if let Err(reason) = run(args).await {
        eprintln!("{reason}");
        std::process::exit(1);
    }
}
