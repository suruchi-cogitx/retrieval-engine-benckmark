//! Resource measurement (step 4a, decisions 66, 69 and 70): where a stage runs
//! (GPU or CPU), how much CPU and memory it uses, and whether the testers'
//! llama-server was busy at the same time.
//!
//! Everything comes from tools macOS already has (`ioreg`, `ps`, `footprint`,
//! `lsof`, `sysctl`) and from llama-server's own log, so no library is added.
//! The parsers are tested on output saved from this Mac (`tests/fixtures`).
//!
//! What the readings can and cannot see:
//! - GPU use and GPU memory exist only for the whole machine (the display uses
//!   the GPU too), so every stage is compared with an idle baseline taken just
//!   before it.
//! - `ps` and `footprint` do not count llama-server's memory-mapped model file
//!   or its Metal buffers. Its memory is therefore reported three ways that are
//!   never added together: its footprint, the change in whole-machine GPU
//!   memory, and the buffer sizes its log planned.
//! - CPU use comes from total CPU time at the start and end of a stage, not
//!   from `ps`'s `%cpu`, which on macOS is a decaying average.

use std::collections::BTreeMap;
use std::fs::File;
use std::io::{BufRead, BufReader};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use anyhow::{Context, Result, anyhow, bail, ensure};
use clap::Args;
use serde::Serialize;

pub const SAMPLE_INTERVAL: Duration = Duration::from_millis(500);
/// `footprint` is read on every 4th sample: every 2 s.
const FOOTPRINT_EVERY: u64 = 4;
/// Idle time measured before each stage.
pub const BASELINE: Duration = Duration::from_secs(5);

// Provisional thresholds (decision 69), to be checked against real results.
/// GPU verdict: mean GPU use at least this many points above the baseline.
pub const GPU_POINTS_FOR_GPU: f64 = 10.0;
/// CPU verdict: GPU use less than this many points above the baseline...
pub const GPU_POINTS_FOR_CPU: f64 = 5.0;
/// ...while the bench and its llama-server use at least this many cores.
pub const CORES_FOR_CPU: f64 = 0.5;
/// Disturbed (decision 70): the testers' llama-server gained more CPU time
/// than this within any window of DISTURBED_WINDOW (or the whole stage, if
/// shorter). At idle it gains about 0.007 s in 5 s; `ps` counts in 0.01 s steps.
pub const DISTURBED_CPU_SECONDS: f64 = 0.03;
pub const DISTURBED_WINDOW: Duration = Duration::from_secs(5);
/// A baseline is "not steady" when its GPU use or GPU memory varies by at
/// least this much (maximum minus minimum). The verdict is still given.
pub const STEADY_GPU_POINTS: f64 = 10.0;
pub const STEADY_GPU_MEMORY_MIB: f64 = 100.0;
/// A stage with fewer samples gets no GPU/CPU verdict.
pub const MIN_STAGE_SAMPLES: usize = 4;

/// Debug builds run the bench's own code many times slower (the index
/// search took 10.6 ms against 0.15 ms), so every report records the build.
pub const BUILD: &str = if cfg!(debug_assertions) { "debug" } else { "release" };

const MIB: f64 = 1024.0 * 1024.0;

/// Memory is kept in bytes and only shown in MiB.
pub fn mib(bytes: u64) -> f64 {
    bytes as f64 / MIB
}

/// Options shared by `resources` and by `--resources` on other commands.
#[derive(Args, Debug, Clone)]
pub struct ResourceOptions {
    /// Port of the testers' llama-server. Only its CPU time is read, to mark a stage as disturbed
    #[arg(long, default_value_t = 8099)]
    pub testers_port: u16,
    /// Process ID of the bench llama-server, instead of finding it by its port
    #[arg(long)]
    pub bench_pid: Option<u32>,
    /// Process ID of the testers' llama-server, instead of finding it by its port
    #[arg(long)]
    pub testers_pid: Option<u32>,
    /// The bench llama-server's log, for its device and buffer lines
    #[arg(long, default_value = "artifacts/logs/llama-8100.log")]
    pub llama_log: PathBuf,
}

// ---------------------------------------------------------------- parsers

/// Whole-machine GPU statistics from `ioreg`.
#[derive(Debug, Clone, Copy, PartialEq, Serialize)]
pub struct Gpu {
    pub device_percent: u64,
    pub renderer_percent: u64,
    pub tiler_percent: u64,
    pub in_use_bytes: u64,
    pub allocated_bytes: u64,
}

/// Reads the `"PerformanceStatistics" = {...}` line of
/// `ioreg -r -d 1 -c IOAccelerator`. Keys are matched exactly, so
/// `In use system memory (driver)` is never taken for `In use system memory`.
pub fn parse_ioreg(text: &str) -> Result<Gpu> {
    const START: &str = "\"PerformanceStatistics\" = {";
    let start = text
        .find(START)
        .context("ioreg printed no PerformanceStatistics")?
        + START.len();
    let end = start
        + text[start..]
            .find('}')
            .context("PerformanceStatistics is not closed")?;
    let mut values = BTreeMap::new();
    for pair in text[start..end].split(',') {
        if let Some((key, value)) = pair.split_once('=')
            && let Ok(value) = value.trim().parse::<u64>()
        {
            values.insert(key.trim().trim_matches('"'), value);
        }
    }
    let get = |key: &str| {
        values
            .get(key)
            .copied()
            .with_context(|| format!("PerformanceStatistics has no \"{key}\""))
    };
    Ok(Gpu {
        device_percent: get("Device Utilization %")?,
        renderer_percent: get("Renderer Utilization %")?,
        tiler_percent: get("Tiler Utilization %")?,
        in_use_bytes: get("In use system memory")?,
        allocated_bytes: get("Alloc system memory")?,
    })
}

/// One process, from `ps`.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct ProcessReading {
    pub pid: u32,
    pub rss_bytes: u64,
    /// Total CPU time since the process started.
    pub cpu_seconds: f64,
    pub command: String,
}

/// Reads `ps -o pid=,rss=,vsz=,%cpu=,time=,comm=`: the columns run by hand
/// when the fixtures were saved. `vsz` and `%cpu` are skipped.
pub fn parse_ps(text: &str) -> Result<Vec<ProcessReading>> {
    let mut processes = Vec::new();
    for line in text.lines().filter(|line| !line.trim().is_empty()) {
        let mut fields = line.split_whitespace();
        let mut next = |name: &str| {
            fields
                .next()
                .with_context(|| format!("ps line without {name}: {line}"))
        };
        let pid = next("pid")?.parse().with_context(|| format!("ps pid in: {line}"))?;
        let rss_kib: u64 = next("rss")?.parse().with_context(|| format!("ps rss in: {line}"))?;
        next("vsz")?;
        next("%cpu")?;
        let cpu_seconds = parse_cpu_time(next("time")?)?;
        // The command may contain spaces, so it is the rest of the line.
        let command = fields.collect::<Vec<_>>().join(" ");
        processes.push(ProcessReading {
            pid,
            rss_bytes: rss_kib * 1024,
            cpu_seconds,
            command,
        });
    }
    Ok(processes)
}

/// `ps` CPU time, such as `1:14.50` (minutes:seconds), `1:02:03.45` or
/// `2-01:02:03`, in seconds.
pub fn parse_cpu_time(text: &str) -> Result<f64> {
    let (days, rest) = match text.split_once('-') {
        Some((days, rest)) => (days.parse::<f64>().with_context(|| format!("CPU time {text}"))?, rest),
        None => (0.0, text),
    };
    let parts: Vec<&str> = rest.split(':').collect();
    ensure!(parts.len() <= 3, "CPU time {text} has too many parts");
    let mut seconds = 0.0;
    for part in parts {
        seconds = seconds * 60.0
            + part
                .parse::<f64>()
                .with_context(|| format!("CPU time {text}"))?;
    }
    Ok(days * 86_400.0 + seconds)
}

/// Reads the table of `lsof -nP -iTCP:<port> -sTCP:LISTEN`: command and
/// process ID of each row. No output means nothing listens.
pub fn parse_lsof(text: &str) -> Result<Vec<(String, u32)>> {
    let mut rows = Vec::new();
    for line in text
        .lines()
        .skip_while(|line| !line.starts_with("COMMAND"))
        .skip(1)
    {
        let mut fields = line.split_whitespace();
        let (Some(command), Some(pid)) = (fields.next(), fields.next()) else {
            continue;
        };
        let pid = pid.parse().with_context(|| format!("lsof pid in: {line}"))?;
        rows.push((command.to_string(), pid));
    }
    Ok(rows)
}

/// llama-server's memory as `footprint` counts it.
#[derive(Debug, Clone, Copy, PartialEq, Serialize)]
pub struct Footprint {
    pub bytes: u64,
    pub peak_bytes: u64,
}

/// Reads `phys_footprint` and `phys_footprint_peak` from `footprint`, in
/// exact bytes (`-f bytes`) or rounded (`154 MB`, which is MiB: checked on
/// this Mac, 161,727,856 B was printed as 154 MB).
pub fn parse_footprint(text: &str) -> Result<Footprint> {
    let value = |key: &str| -> Result<u64> {
        let prefix = format!("{key}:");
        let line = text
            .lines()
            .map(str::trim)
            .find(|line| line.starts_with(&prefix))
            .with_context(|| format!("footprint printed no {key}"))?;
        parse_size(line[prefix.len()..].trim())
    };
    Ok(Footprint {
        bytes: value("phys_footprint")?,
        peak_bytes: value("phys_footprint_peak")?,
    })
}

/// `161727856 B`, `4768 KB`, `154 MB` or `1.2 GB`, with binary units.
fn parse_size(text: &str) -> Result<u64> {
    let (number, unit) = text
        .split_once(' ')
        .with_context(|| format!("size without a unit: {text}"))?;
    let number: f64 = number.parse().with_context(|| format!("size {text}"))?;
    let factor = match unit.trim() {
        "B" => 1.0,
        "KB" => 1024.0,
        "MB" => MIB,
        "GB" => MIB * 1024.0,
        other => bail!("unknown unit {other} in {text}"),
    };
    Ok((number * factor).round() as u64)
}

/// The machine, from `sysctl`.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct Machine {
    pub model: String,
    pub chip: String,
    pub memory_bytes: u64,
    pub cores: u64,
    pub performance_cores: u64,
    pub efficiency_cores: u64,
}

pub const SYSCTL_KEYS: [&str; 6] = [
    "hw.model",
    "hw.memsize",
    "hw.ncpu",
    "hw.perflevel0.physicalcpu",
    "hw.perflevel1.physicalcpu",
    "machdep.cpu.brand_string",
];

/// Reads `sysctl <keys>`: one `key: value` line per key.
pub fn parse_sysctl(text: &str) -> Result<Machine> {
    let values: BTreeMap<&str, &str> = text
        .lines()
        .filter_map(|line| line.split_once(": "))
        .map(|(key, value)| (key.trim(), value.trim()))
        .collect();
    let get = |key: &str| {
        values
            .get(key)
            .copied()
            .with_context(|| format!("sysctl printed no {key}"))
    };
    let number = |key: &str| -> Result<u64> {
        get(key)?
            .parse()
            .with_context(|| format!("sysctl {key} is not a number"))
    };
    Ok(Machine {
        model: get("hw.model")?.to_string(),
        chip: get("machdep.cpu.brand_string")?.to_string(),
        memory_bytes: number("hw.memsize")?,
        cores: number("hw.ncpu")?,
        performance_cores: number("hw.perflevel0.physicalcpu")?,
        efficiency_cores: number("hw.perflevel1.physicalcpu")?,
    })
}

/// What llama-server's log says about devices and buffers at its last startup.
#[derive(Debug, Clone, Default, Serialize)]
pub struct LlamaLog {
    /// Lines naming the device, offloading, memory planning and slots.
    pub device_lines: Vec<String>,
    /// Planned buffers in MiB, such as "MTL0 compute". Buffers the log lists
    /// several times (one per layer) are added up.
    pub planned_mib: BTreeMap<String, f64>,
}

const STARTUP: &str = "llama_server: initializing";
/// After this line llama-server logs requests, which are not read.
const STARTED: &str = "listening on http";
const DEVICE_PATTERNS: [&str; 9] = [
    "- MTL0",
    "- Host",
    "memory breakdown",
    "system_info: ",
    "projected to use ",
    "using device ",
    "load_mode = ",
    "offloaded ",
    "n_slots = ",
];

pub fn read_llama_log(path: &Path) -> Result<LlamaLog> {
    let file = File::open(path).with_context(|| format!("cannot open {}", path.display()))?;
    parse_llama_log(BufReader::new(file)).with_context(|| format!("problem in {}", path.display()))
}

/// Reads the log line by line, so a long log of requests is never held in memory.
pub fn parse_llama_log(mut reader: impl BufRead) -> Result<LlamaLog> {
    let mut log: Option<LlamaLog> = None;
    let mut collecting = false;
    let mut bytes = Vec::new();
    while reader.read_until(b'\n', &mut bytes)? > 0 {
        // Lossy: a model's token list may hold bytes that are not UTF-8.
        let line = strip_colours(&String::from_utf8_lossy(&bytes));
        bytes.clear();
        let line = line.trim();
        if line.contains(STARTUP) {
            log = Some(LlamaLog::default());
            collecting = true;
            continue;
        }
        let Some(log) = log.as_mut().filter(|_| collecting) else {
            continue;
        };
        if line.contains(STARTED) {
            collecting = false;
        } else if let Some((name, size)) = planned_buffer(line) {
            *log.planned_mib.entry(name).or_insert(0.0) += size;
        } else if DEVICE_PATTERNS.iter().any(|pattern| line.contains(pattern)) {
            log.device_lines.push(line.to_string());
        }
    }
    log.context("the log has no llama-server startup")
}

/// `... load_tensors:   CPU_Mapped model buffer size =   256.00 MiB`
/// gives ("CPU_Mapped model", 256.0).
fn planned_buffer(line: &str) -> Option<(String, f64)> {
    let (left, right) = line.split_once(" buffer size =")?;
    let size = right.trim().strip_suffix("MiB")?.trim().parse().ok()?;
    let name = left
        .rsplit_once(':')?
        .1
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ");
    Some((name, size))
}

/// Removes terminal colour codes such as `ESC[34m`.
fn strip_colours(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let mut chars = text.chars();
    while let Some(c) = chars.next() {
        if c == '\u{1b}' {
            for c in chars.by_ref() {
                if c == 'm' {
                    break;
                }
            }
        } else {
            out.push(c);
        }
    }
    out
}

/// The port of a URL such as `http://127.0.0.1:8100`.
pub fn port_of(url: &str) -> Result<u16> {
    let rest = url.split_once("://").map_or(url, |(_, rest)| rest);
    let host = rest.split('/').next().unwrap_or(rest);
    let (_, port) = host
        .rsplit_once(':')
        .with_context(|| format!("{url} has no port"))?;
    port.parse()
        .with_context(|| format!("{url} has no valid port"))
}

// ---------------------------------------------------------------- readings

fn run_checked(program: &str, args: &[&str]) -> Result<String> {
    let output = Command::new(program)
        .args(args)
        .output()
        .with_context(|| format!("cannot run {program}"))?;
    ensure!(
        output.status.success(),
        "{program} failed ({}): {}",
        output.status,
        String::from_utf8_lossy(&output.stderr).trim()
    );
    Ok(String::from_utf8_lossy(&output.stdout).into_owned())
}

/// For `ps` and `lsof`, which exit with 1 when a process or port is not found.
fn run_unchecked(program: &str, args: &[&str]) -> Result<String> {
    let output = Command::new(program)
        .args(args)
        .output()
        .with_context(|| format!("cannot run {program}"))?;
    Ok(String::from_utf8_lossy(&output.stdout).into_owned())
}

pub fn read_processes(pids: &[u32]) -> Result<Vec<ProcessReading>> {
    let list = pids.iter().map(u32::to_string).collect::<Vec<_>>().join(",");
    parse_ps(&run_unchecked(
        "ps",
        &["-o", "pid=,rss=,vsz=,%cpu=,time=,comm=", "-p", &list],
    )?)
}

/// The one process listening on a port, if any.
fn listener(port: u16) -> Result<Option<u32>> {
    let text = run_unchecked("lsof", &["-nP", &format!("-iTCP:{port}"), "-sTCP:LISTEN"])?;
    // A process listening on IPv4 and IPv6 has two rows.
    let mut pids: Vec<u32> = parse_lsof(&text)?.into_iter().map(|(_, pid)| pid).collect();
    pids.sort_unstable();
    pids.dedup();
    match pids.as_slice() {
        [] => Ok(None),
        [pid] => Ok(Some(*pid)),
        many => bail!("several processes listen on port {port}: {many:?}"),
    }
}

/// The processes and machine being measured, found once at the start.
#[derive(Debug, Clone, Serialize)]
pub struct Probe {
    pub machine: Machine,
    /// This bench process.
    pub bench_pid: u32,
    pub llama_pid: u32,
    pub bench_port: u16,
    pub testers_pid: Option<u32>,
    pub testers_note: String,
    pub llama_log_path: PathBuf,
    pub llama_log: Option<LlamaLog>,
    pub llama_log_error: Option<String>,
}

impl Probe {
    pub fn new(options: &ResourceOptions, bench_port: u16) -> Result<Probe> {
        let machine = parse_sysctl(&run_checked("sysctl", &SYSCTL_KEYS)?)?;
        let llama_pid = match options.bench_pid {
            Some(pid) => pid,
            None => listener(bench_port)?.with_context(|| {
                format!(
                    "nothing listens on port {bench_port}: start the bench llama-server, or give --bench-pid"
                )
            })?,
        };
        let port = options.testers_port;
        let (testers_pid, testers_note) = match options.testers_pid {
            Some(pid) => (Some(pid), format!("process {pid}, given with --testers-pid")),
            None => match listener(port)? {
                Some(pid) => (Some(pid), format!("process {pid}, port {port}")),
                None => (
                    None,
                    format!("nothing listens on port {port}, so disturbance is not checked"),
                ),
            },
        };
        ensure!(
            testers_pid != Some(llama_pid),
            "the bench and the testers' llama-server are the same process ({llama_pid})"
        );

        let mut pids = vec![llama_pid];
        pids.extend(testers_pid);
        let running = read_processes(&pids)?;
        for pid in &pids {
            let process = running
                .iter()
                .find(|p| p.pid == *pid)
                .with_context(|| format!("process {pid} is not running"))?;
            ensure!(
                process.command.ends_with("llama-server"),
                "process {pid} is {}, not llama-server",
                process.command
            );
        }

        let (llama_log, llama_log_error) = match read_llama_log(&options.llama_log) {
            Ok(log) => (Some(log), None),
            Err(error) => (None, Some(format!("{error:#}"))),
        };
        Ok(Probe {
            machine,
            bench_pid: std::process::id(),
            llama_pid,
            bench_port,
            testers_pid,
            testers_note,
            llama_log_path: options.llama_log.clone(),
            llama_log,
            llama_log_error,
        })
    }

    fn pids(&self) -> Vec<u32> {
        let mut pids = vec![self.bench_pid, self.llama_pid];
        pids.extend(self.testers_pid);
        pids
    }

    fn roles(&self) -> Vec<(&'static str, u32)> {
        let mut roles = vec![
            ("bench (this process)", self.bench_pid),
            ("bench llama-server", self.llama_pid),
        ];
        if let Some(pid) = self.testers_pid {
            roles.push(("testers' llama-server", pid));
        }
        roles
    }

    /// One reading. A tool that fails is noted in `errors`, not fatal, so a
    /// long run is not lost to one bad reading.
    pub fn read(&self, start: Instant, with_footprint: bool, stage: String) -> Sample {
        let mut sample = Sample {
            stage,
            seconds: start.elapsed().as_secs_f64(),
            gpu: None,
            processes: Vec::new(),
            llama_footprint: None,
            tool_ms: BTreeMap::new(),
            errors: Vec::new(),
        };
        let gpu = timed(&mut sample, "ioreg", || {
            parse_ioreg(&run_checked("ioreg", &["-r", "-d", "1", "-c", "IOAccelerator"])?)
        });
        sample.gpu = gpu;
        let pids = self.pids();
        let processes = timed(&mut sample, "ps", || read_processes(&pids));
        sample.processes = processes.unwrap_or_default();
        if with_footprint {
            let pid = self.llama_pid.to_string();
            let footprint = timed(&mut sample, "footprint", || {
                parse_footprint(&run_checked("footprint", &["-f", "bytes", &pid])?)
            });
            sample.llama_footprint = footprint;
        }
        sample
    }

    fn boundary(&self, start: Instant) -> Result<Boundary> {
        let seconds = start.elapsed().as_secs_f64();
        Ok(Boundary {
            seconds,
            processes: read_processes(&self.pids())?,
        })
    }
}

fn timed<T>(sample: &mut Sample, tool: &'static str, read: impl FnOnce() -> Result<T>) -> Option<T> {
    let timer = Instant::now();
    let outcome = read();
    sample
        .tool_ms
        .insert(tool, timer.elapsed().as_secs_f64() * 1000.0);
    match outcome {
        Ok(value) => Some(value),
        Err(error) => {
            sample.errors.push(format!("{tool}: {error:#}"));
            None
        }
    }
}

/// One reading, tagged with the stage it was taken in.
#[derive(Debug, Clone, Serialize)]
pub struct Sample {
    pub stage: String,
    /// Since the measurement started.
    pub seconds: f64,
    pub gpu: Option<Gpu>,
    pub processes: Vec<ProcessReading>,
    /// Every 2 s only.
    pub llama_footprint: Option<Footprint>,
    /// How long each tool took, since the readings cost time too.
    pub tool_ms: BTreeMap<&'static str, f64>,
    pub errors: Vec<String>,
}

/// CPU times at the start or end of a baseline or stage, read at that moment,
/// so even a stage shorter than one sample has exact CPU time.
#[derive(Debug, Clone, Serialize)]
pub struct Boundary {
    pub seconds: f64,
    pub processes: Vec<ProcessReading>,
}

impl Boundary {
    fn cpu(&self, pid: u32) -> Option<f64> {
        self.processes
            .iter()
            .find(|p| p.pid == pid)
            .map(|p| p.cpu_seconds)
    }
}

// ---------------------------------------------------------------- sampler

struct Shared {
    stage: Mutex<String>,
    samples: Mutex<Vec<Sample>>,
    stop: AtomicBool,
}

#[derive(Debug, Clone, Serialize)]
pub struct StageMarks {
    pub name: String,
    pub baseline: Option<Boundary>,
    /// Not always the stage start: `evaluate` makes its warm-up search in between.
    pub baseline_end: Option<Boundary>,
    pub start: Boundary,
    pub end: Option<Boundary>,
}

/// A baseline taken for a stage that has not started yet.
struct PendingBaseline {
    stage: String,
    start: Boundary,
    end: Boundary,
}

/// Samples on its own thread, twice a second, until `finish`.
pub struct Monitor {
    probe: Arc<Probe>,
    shared: Arc<Shared>,
    thread: Option<JoinHandle<()>>,
    start: Instant,
    pending: Option<PendingBaseline>,
    stages: Vec<StageMarks>,
}

fn baseline_label(stage: &str) -> String {
    format!("{stage}/baseline")
}

impl Monitor {
    pub fn start(probe: Probe) -> Monitor {
        let probe = Arc::new(probe);
        let shared = Arc::new(Shared {
            stage: Mutex::new("start".into()),
            samples: Mutex::new(Vec::new()),
            stop: AtomicBool::new(false),
        });
        let start = Instant::now();
        let thread = {
            let (probe, shared) = (probe.clone(), shared.clone());
            std::thread::spawn(move || sample_until_stopped(&probe, &shared, start))
        };
        Monitor {
            probe,
            shared,
            thread: Some(thread),
            start,
            pending: None,
            stages: Vec::new(),
        }
    }

    /// Measures BASELINE of idle time for `stage`, which `open_stage` then
    /// starts. Nothing should run in the bench during the baseline. Samples
    /// taken after it and before the stage (a warm-up) belong to neither.
    pub async fn baseline(&mut self, stage: &str) -> Result<()> {
        self.check_new(stage)?;
        ensure!(self.pending.is_none(), "a baseline is already waiting for its stage");
        let start = self.probe.boundary(self.start)?;
        self.set_label(baseline_label(stage));
        tokio::time::sleep(BASELINE).await;
        let end = self.probe.boundary(self.start)?;
        self.set_label("between".into());
        self.pending = Some(PendingBaseline {
            stage: stage.to_string(),
            start,
            end,
        });
        Ok(())
    }

    /// Starts a stage, after its `baseline` if one was taken. Without one
    /// (`resources --seconds`, which measures idle itself) the stage has no
    /// baseline to compare with.
    pub fn open_stage(&mut self, stage: &str) -> Result<()> {
        self.check_new(stage)?;
        let (baseline, baseline_end) = match self.pending.take() {
            Some(pending) => {
                ensure!(
                    pending.stage == stage,
                    "the baseline was taken for {}, not {stage}",
                    pending.stage
                );
                (Some(pending.start), Some(pending.end))
            }
            None => (None, None),
        };
        let start = self.probe.boundary(self.start)?;
        self.set_label(stage.to_string());
        self.stages.push(StageMarks {
            name: stage.to_string(),
            baseline,
            baseline_end,
            start,
            end: None,
        });
        Ok(())
    }

    pub fn end(&mut self) -> Result<()> {
        let end = self.probe.boundary(self.start)?;
        self.set_label("between".into());
        let last = self.stages.last_mut().context("no stage has begun")?;
        ensure!(last.end.is_none(), "stage {} has already ended", last.name);
        last.end = Some(end);
        Ok(())
    }

    /// Stops the sampler and summarises every stage.
    pub fn finish(mut self) -> Result<Report> {
        if self.stages.last().is_some_and(|s| s.end.is_none()) {
            self.end()?;
        }
        self.shared.stop.store(true, Ordering::Relaxed);
        if let Some(thread) = self.thread.take() {
            thread
                .join()
                .map_err(|_| anyhow!("the resource sampler stopped"))?;
        }
        let samples = std::mem::take(&mut *self.shared.samples.lock().unwrap());
        let stages = self
            .stages
            .iter()
            .map(|marks| stage_report(marks, &samples, &self.probe))
            .collect();
        Ok(Report {
            build: BUILD,
            probe: (*self.probe).clone(),
            thresholds: Thresholds::current(),
            sample_interval_ms: SAMPLE_INTERVAL.as_millis() as u64,
            footprint_interval_ms: (SAMPLE_INTERVAL * FOOTPRINT_EVERY as u32).as_millis() as u64,
            stage_marks: std::mem::take(&mut self.stages),
            stages,
            samples,
        })
    }

    fn check_new(&self, stage: &str) -> Result<()> {
        if let Some(last) = self.stages.last()
            && last.end.is_none()
        {
            bail!("stage {} has not ended", last.name);
        }
        ensure!(
            !self.stages.iter().any(|s| s.name == stage),
            "stage {stage} was already measured"
        );
        Ok(())
    }

    fn set_label(&self, label: String) {
        *self.shared.stage.lock().unwrap() = label;
    }
}

impl Drop for Monitor {
    /// Stops the sampler if a run fails before `finish`.
    fn drop(&mut self) {
        self.shared.stop.store(true, Ordering::Relaxed);
    }
}

fn sample_until_stopped(probe: &Probe, shared: &Shared, start: Instant) {
    let mut tick: u64 = 0;
    let mut next = Instant::now();
    while !shared.stop.load(Ordering::Relaxed) {
        // A sample belongs to the stage that was current when it started.
        let stage = shared.stage.lock().unwrap().clone();
        let sample = probe.read(start, tick % FOOTPRINT_EVERY == 0, stage);
        shared.samples.lock().unwrap().push(sample);
        tick += 1;
        next += SAMPLE_INTERVAL;
        match next.checked_duration_since(Instant::now()) {
            Some(wait) => std::thread::sleep(wait),
            // The readings took longer than the interval: carry on from now.
            None => next = Instant::now(),
        }
    }
}

// ---------------------------------------------------------------- summary

#[derive(Debug, Clone, Copy, PartialEq, Serialize)]
pub struct Stats {
    pub count: usize,
    pub mean: f64,
    pub min: f64,
    pub max: f64,
}

pub fn stats(values: &[f64]) -> Option<Stats> {
    if values.is_empty() {
        return None;
    }
    Some(Stats {
        count: values.len(),
        mean: values.iter().sum::<f64>() / values.len() as f64,
        min: values.iter().copied().fold(f64::INFINITY, f64::min),
        max: values.iter().copied().fold(f64::NEG_INFINITY, f64::max),
    })
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize)]
#[serde(rename_all = "kebab-case")]
pub enum Verdict {
    Gpu,
    Cpu,
    Unclear,
    TooShort,
}

impl Verdict {
    fn label(self) -> &'static str {
        match self {
            Verdict::Gpu => "GPU",
            Verdict::Cpu => "CPU",
            Verdict::Unclear => "unclear",
            Verdict::TooShort => "too short to sample",
        }
    }
}

/// The provisional rules of decision 69. `cores` is bench plus bench llama-server.
pub fn verdict(samples: usize, gpu_points: Option<f64>, cores: Option<f64>) -> (Verdict, String) {
    if samples < MIN_STAGE_SAMPLES {
        return (
            Verdict::TooShort,
            format!("{samples} samples, fewer than {MIN_STAGE_SAMPLES}; see the CPU time instead"),
        );
    }
    let Some(points) = gpu_points else {
        return (Verdict::Unclear, "no GPU baseline to compare with".into());
    };
    if points >= GPU_POINTS_FOR_GPU {
        return (
            Verdict::Gpu,
            format!("GPU use {points:+.1} points against the baseline (GPU at {GPU_POINTS_FOR_GPU} or more)"),
        );
    }
    let Some(cores) = cores else {
        return (Verdict::Unclear, format!("GPU use {points:+.1} points; CPU time missing"));
    };
    if points < GPU_POINTS_FOR_CPU && cores >= CORES_FOR_CPU {
        return (
            Verdict::Cpu,
            format!(
                "GPU use {points:+.1} points (under {GPU_POINTS_FOR_CPU}) with {cores:.2} cores (CPU at {CORES_FOR_CPU} or more)"
            ),
        );
    }
    (
        Verdict::Unclear,
        format!("GPU use {points:+.1} points with {cores:.2} cores: neither rule applies"),
    )
}

/// The largest CPU time gained between two readings at most `window` seconds
/// apart. `points` are (seconds, total CPU time), in time order. Two
/// neighbouring readings further apart than `window` (a missed sample) are
/// still compared, so activity in the gap is never hidden. A stage shorter
/// than `window` is thereby measured as a whole.
pub fn max_window_gain(points: &[(f64, f64)], window: f64) -> f64 {
    let mut largest: f64 = 0.0;
    for (i, &(time, cpu)) in points.iter().enumerate() {
        for (j, &(later_time, later_cpu)) in points.iter().enumerate().skip(i + 1) {
            if j > i + 1 && later_time - time > window {
                break;
            }
            largest = largest.max(later_cpu - cpu);
        }
    }
    largest
}

/// Reasons a baseline is not steady (decision 70); empty when it is.
pub fn baseline_flags(gpu_percent: Option<Stats>, gpu_memory_mib: Option<Stats>) -> Vec<String> {
    let mut flags = Vec::new();
    if let Some(gpu) = gpu_percent
        && gpu.max - gpu.min >= STEADY_GPU_POINTS
    {
        flags.push(format!(
            "GPU use varied by {:.0} points (limit {STEADY_GPU_POINTS})",
            gpu.max - gpu.min
        ));
    }
    if let Some(memory) = gpu_memory_mib
        && memory.max - memory.min >= STEADY_GPU_MEMORY_MIB
    {
        flags.push(format!(
            "GPU memory varied by {:.1} MiB (limit {STEADY_GPU_MEMORY_MIB})",
            memory.max - memory.min
        ));
    }
    flags
}

#[derive(Debug, Clone, Serialize)]
pub struct TestersCheck {
    /// The largest gain within any window, the figure the rule compares.
    pub max_window_cpu_seconds: f64,
    /// DISTURBED_WINDOW, or the stage length if shorter.
    pub window_seconds: f64,
    pub stage_cpu_seconds: f64,
    pub stage_seconds: f64,
    pub disturbed: bool,
}

/// One stage, summarised. Raw figures are kept beside the verdict so the
/// provisional thresholds can be checked later.
#[derive(Debug, Clone, Serialize)]
pub struct StageReport {
    pub stage: String,
    pub baseline_seconds: Option<f64>,
    pub seconds: f64,
    pub baseline_samples: usize,
    pub samples: usize,
    /// None without a baseline.
    pub baseline_steady: Option<bool>,
    pub baseline_flags: Vec<String>,
    pub gpu_percent_baseline: Option<Stats>,
    pub gpu_percent: Option<Stats>,
    pub gpu_points_above_baseline: Option<f64>,
    pub bench_cpu_seconds: Option<f64>,
    pub llama_cpu_seconds: Option<f64>,
    pub bench_cores: Option<f64>,
    pub llama_cores: Option<f64>,
    pub bench_rss_max_mib: Option<f64>,
    pub llama_rss_max_mib: Option<f64>,
    /// Actual footprint: misses the mapped model file and Metal buffers.
    pub llama_footprint_max_mib: Option<f64>,
    pub llama_footprint_peak_mib: Option<f64>,
    /// Whole machine, every process.
    pub gpu_memory_baseline_mib: Option<Stats>,
    pub gpu_memory_mib: Option<Stats>,
    /// Stage maximum minus baseline mean.
    pub gpu_memory_change_mib: Option<f64>,
    pub testers: Option<TestersCheck>,
    pub verdict: Verdict,
    pub verdict_reason: String,
}

fn stage_report(marks: &StageMarks, samples: &[Sample], probe: &Probe) -> StageReport {
    let in_stage: Vec<&Sample> = samples.iter().filter(|s| s.stage == marks.name).collect();
    let label = baseline_label(&marks.name);
    let in_baseline: Vec<&Sample> = samples.iter().filter(|s| s.stage == label).collect();
    let end = marks.end.as_ref().expect("finish ends every stage");
    let seconds = end.seconds - marks.start.seconds;

    let gpu_percent = |group: &[&Sample]| {
        stats(
            &group
                .iter()
                .filter_map(|s| s.gpu)
                .map(|g| g.device_percent as f64)
                .collect::<Vec<_>>(),
        )
    };
    let gpu_memory = |group: &[&Sample]| {
        stats(
            &group
                .iter()
                .filter_map(|s| s.gpu)
                .map(|g| mib(g.in_use_bytes))
                .collect::<Vec<_>>(),
        )
    };
    let (gpu_percent_baseline, gpu_percent_stage) = (gpu_percent(&in_baseline), gpu_percent(&in_stage));
    let gpu_points = match (gpu_percent_baseline, gpu_percent_stage) {
        (Some(baseline), Some(stage)) => Some(stage.mean - baseline.mean),
        _ => None,
    };
    let (memory_baseline, memory_stage) = (gpu_memory(&in_baseline), gpu_memory(&in_stage));
    let memory_change = match (memory_baseline, memory_stage) {
        (Some(baseline), Some(stage)) => Some(stage.max - baseline.mean),
        _ => None,
    };

    let cpu = |pid: u32| Some(end.cpu(pid)? - marks.start.cpu(pid)?);
    let cores = |cpu: Option<f64>| cpu.filter(|_| seconds > 0.0).map(|cpu| cpu / seconds);
    let (bench_cpu, llama_cpu) = (cpu(probe.bench_pid), cpu(probe.llama_pid));
    let (bench_cores, llama_cores) = (cores(bench_cpu), cores(llama_cpu));
    let rss_max = |pid: u32| {
        in_stage
            .iter()
            .flat_map(|s| s.processes.iter())
            .filter(|p| p.pid == pid)
            .map(|p| p.rss_bytes)
            .max()
            .map(mib)
    };
    let footprints = || in_stage.iter().filter_map(|s| s.llama_footprint);

    let testers = probe.testers_pid.and_then(|pid| {
        let stage_cpu = cpu(pid)?;
        // The stage's start, every sample in it, and its end.
        let mut points = vec![(marks.start.seconds, marks.start.cpu(pid)?)];
        for sample in &in_stage {
            if let Some(p) = sample.processes.iter().find(|p| p.pid == pid) {
                points.push((sample.seconds, p.cpu_seconds));
            }
        }
        points.push((end.seconds, end.cpu(pid)?));
        let window = DISTURBED_WINDOW.as_secs_f64();
        let gain = max_window_gain(&points, window);
        Some(TestersCheck {
            max_window_cpu_seconds: gain,
            window_seconds: window.min(seconds),
            stage_cpu_seconds: stage_cpu,
            stage_seconds: seconds,
            disturbed: gain > DISTURBED_CPU_SECONDS,
        })
    });
    let flags = baseline_flags(gpu_percent_baseline, memory_baseline);

    let total_cores = bench_cores.zip(llama_cores).map(|(a, b)| a + b);
    let (verdict, verdict_reason) = verdict(in_stage.len(), gpu_points, total_cores);
    StageReport {
        stage: marks.name.clone(),
        baseline_seconds: marks
            .baseline
            .as_ref()
            .zip(marks.baseline_end.as_ref())
            .map(|(start, end)| end.seconds - start.seconds),
        seconds,
        baseline_samples: in_baseline.len(),
        samples: in_stage.len(),
        baseline_steady: marks.baseline.as_ref().map(|_| flags.is_empty()),
        baseline_flags: flags,
        gpu_percent_baseline,
        gpu_percent: gpu_percent_stage,
        gpu_points_above_baseline: gpu_points,
        bench_cpu_seconds: bench_cpu,
        llama_cpu_seconds: llama_cpu,
        bench_cores,
        llama_cores,
        bench_rss_max_mib: rss_max(probe.bench_pid),
        llama_rss_max_mib: rss_max(probe.llama_pid),
        llama_footprint_max_mib: footprints().map(|f| f.bytes).max().map(mib),
        llama_footprint_peak_mib: footprints().map(|f| f.peak_bytes).max().map(mib),
        gpu_memory_baseline_mib: memory_baseline,
        gpu_memory_mib: memory_stage,
        gpu_memory_change_mib: memory_change,
        testers,
        verdict,
        verdict_reason,
    }
}

#[derive(Debug, Serialize)]
pub struct Thresholds {
    pub provisional: bool,
    pub gpu_points_for_gpu: f64,
    pub gpu_points_below_for_cpu: f64,
    pub cores_for_cpu: f64,
    pub disturbed_window_cpu_seconds: f64,
    pub disturbed_window_seconds: f64,
    pub steady_gpu_points: f64,
    pub steady_gpu_memory_mib: f64,
    pub min_stage_samples: usize,
}

impl Thresholds {
    fn current() -> Self {
        Thresholds {
            provisional: true,
            gpu_points_for_gpu: GPU_POINTS_FOR_GPU,
            gpu_points_below_for_cpu: GPU_POINTS_FOR_CPU,
            cores_for_cpu: CORES_FOR_CPU,
            disturbed_window_cpu_seconds: DISTURBED_CPU_SECONDS,
            disturbed_window_seconds: DISTURBED_WINDOW.as_secs_f64(),
            steady_gpu_points: STEADY_GPU_POINTS,
            steady_gpu_memory_mib: STEADY_GPU_MEMORY_MIB,
            min_stage_samples: MIN_STAGE_SAMPLES,
        }
    }
}

/// Everything saved to `artifacts/<pipeline>/resources/`.
#[derive(Debug, Serialize)]
pub struct Report {
    /// "debug" or "release".
    pub build: &'static str,
    #[serde(flatten)]
    pub probe: Probe,
    pub thresholds: Thresholds,
    pub sample_interval_ms: u64,
    pub footprint_interval_ms: u64,
    pub stages: Vec<StageReport>,
    pub stage_marks: Vec<StageMarks>,
    pub samples: Vec<Sample>,
}

// ---------------------------------------------------------------- printing

pub fn print_probe(probe: &Probe) {
    let m = &probe.machine;
    println!(
        "Machine: {} ({}), {} cores ({} performance, {} efficiency), {:.0} MiB memory",
        m.model,
        m.chip,
        m.cores,
        m.performance_cores,
        m.efficiency_cores,
        mib(m.memory_bytes)
    );
    println!(
        "Bench llama-server: process {}, port {}. Testers' llama-server: {}.",
        probe.llama_pid, probe.bench_port, probe.testers_note
    );
    match (&probe.llama_log, &probe.llama_log_error) {
        (Some(log), _) => {
            println!("\nFrom {}, last startup:", probe.llama_log_path.display());
            for line in &log.device_lines {
                println!("  {line}");
            }
            let planned: Vec<String> = log
                .planned_mib
                .iter()
                .map(|(name, size)| format!("{name} {size:.2}"))
                .collect();
            println!("  Planned buffers (MiB): {}", planned.join(", "));
        }
        (None, Some(error)) => println!("\nllama-server log not read: {error}"),
        (None, None) => {}
    }
}

pub fn print_snapshot(probe: &Probe, sample: &Sample) {
    print_probe(probe);
    match &sample.gpu {
        Some(g) => println!(
            "\nGPU, whole machine: device {}%, renderer {}%, tiler {}%; memory in use {:.1} MiB, allocated {:.1} MiB",
            g.device_percent,
            g.renderer_percent,
            g.tiler_percent,
            mib(g.in_use_bytes),
            mib(g.allocated_bytes)
        ),
        None => println!("\nGPU: no reading"),
    }
    println!("\n{:<24} {:>10} {:>12}", "process", "RSS MiB", "CPU time s");
    for (label, pid) in probe.roles() {
        match sample.processes.iter().find(|p| p.pid == pid) {
            Some(p) => println!(
                "{label:<24} {:>10.1} {:>12.2}",
                mib(p.rss_bytes),
                p.cpu_seconds
            ),
            None => println!("{label:<24} (not running)"),
        }
    }
    if let Some(f) = sample.llama_footprint {
        println!(
            "\nBench llama-server footprint: {:.1} MiB, peak {:.1} MiB (without its mapped model file and Metal buffers)",
            mib(f.bytes),
            mib(f.peak_bytes)
        );
    }
    let tools: Vec<String> = sample
        .tool_ms
        .iter()
        .map(|(tool, ms)| format!("{tool} {ms:.0} ms"))
        .collect();
    println!("\nReadings took: {}", tools.join(", "));
    for error in &sample.errors {
        println!("Error: {error}");
    }
}

fn show(value: Option<f64>, decimals: usize) -> String {
    value.map_or("-".into(), |v| format!("{v:.decimals$}"))
}

fn show_stats(value: Option<Stats>) -> String {
    value.map_or("-".into(), |s| {
        format!("mean {:.1} (min {:.1}, max {:.1}, n {})", s.mean, s.min, s.max, s.count)
    })
}

pub fn print_stages(report: &Report) {
    println!(
        "\nResources, {} build (thresholds are provisional):",
        report.build
    );
    for s in &report.stages {
        let baseline = s
            .baseline_seconds
            .map_or("no baseline".to_string(), |b| format!("after a {b:.1} s idle baseline"));
        println!(
            "\nStage {}: {:.1} s {baseline}; {} samples, {} in the baseline",
            s.stage, s.seconds, s.samples, s.baseline_samples
        );
        println!(
            "  GPU use %          baseline {}\n                     stage    {}\n                     change   {}",
            show_stats(s.gpu_percent_baseline),
            show_stats(s.gpu_percent),
            s.gpu_points_above_baseline
                .map_or("-".into(), |p| format!("{p:+.1} points"))
        );
        println!(
            "  CPU cores          bench {}, bench llama-server {} (CPU time {} s and {} s)",
            show(s.bench_cores, 2),
            show(s.llama_cores, 2),
            show(s.bench_cpu_seconds, 2),
            show(s.llama_cpu_seconds, 2)
        );
        println!(
            "  Memory MiB         bench RSS max {}; bench llama-server RSS max {}, footprint max {} (peak {})",
            show(s.bench_rss_max_mib, 1),
            show(s.llama_rss_max_mib, 1),
            show(s.llama_footprint_max_mib, 1),
            show(s.llama_footprint_peak_mib, 1)
        );
        println!(
            "  GPU memory MiB     baseline {}\n  (whole machine)    stage    {}\n                     change   {} (stage max minus baseline mean)",
            show_stats(s.gpu_memory_baseline_mib),
            show_stats(s.gpu_memory_mib),
            show(s.gpu_memory_change_mib, 1)
        );
        match &s.testers {
            Some(t) => println!(
                "  Testers' server    at most {:.2} s CPU in any {:.1} s window ({:.2} s in all {:.1} s): {}",
                t.max_window_cpu_seconds,
                t.window_seconds,
                t.stage_cpu_seconds,
                t.stage_seconds,
                if t.disturbed { "DISTURBED" } else { "not disturbed" }
            ),
            None => println!("  Testers' server    not checked"),
        }
        match s.baseline_steady {
            Some(true) => println!("  Baseline           steady"),
            Some(false) => println!("  Baseline           NOT STEADY: {}", s.baseline_flags.join("; ")),
            None => {}
        }
        let caution = if s.baseline_steady == Some(false) {
            " (baseline not steady)"
        } else {
            ""
        };
        println!(
            "  Verdict            {}: {}{caution}",
            s.verdict.label(),
            s.verdict_reason
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const IOREG: &str = include_str!("../tests/fixtures/ioreg.txt");
    const PS: &str = include_str!("../tests/fixtures/ps.txt");
    const LSOF_8100: &str = include_str!("../tests/fixtures/lsof-8100.txt");
    const LSOF_8099: &str = include_str!("../tests/fixtures/lsof-8099.txt");
    const FOOTPRINT_MB: &str = include_str!("../tests/fixtures/footprint-mb.txt");
    const FOOTPRINT_BYTES: &str = include_str!("../tests/fixtures/footprint-bytes.txt");
    const SYSCTL: &str = include_str!("../tests/fixtures/sysctl.txt");
    const LLAMA_LOG: &str = include_str!("../tests/fixtures/llama-8100-startup.log");

    fn close(a: f64, b: f64) -> bool {
        (a - b).abs() < 1e-6
    }

    #[test]
    fn ioreg_reads_performance_statistics() {
        let gpu = parse_ioreg(IOREG).unwrap();
        assert_eq!(
            gpu,
            Gpu {
                device_percent: 26,
                renderer_percent: 25,
                tiler_percent: 12,
                // Not 0, which belongs to "In use system memory (driver)".
                in_use_bytes: 603_717_632,
                allocated_bytes: 4_113_645_568,
            }
        );
    }

    #[test]
    fn ioreg_legend_alone_is_not_read() {
        let legend: String = IOREG.lines().filter(|l| l.contains("IOReportLegend")).collect();
        assert!(legend.contains("In use system memory"));
        assert!(parse_ioreg(&legend).is_err());
    }

    #[test]
    fn ps_reads_rss_and_cpu_time() {
        let processes = parse_ps(PS).unwrap();
        assert_eq!(processes.len(), 2);
        assert_eq!(processes[0].pid, 43833);
        assert_eq!(processes[0].rss_bytes, 8736 * 1024);
        assert!(close(processes[0].cpu_seconds, 74.5));
        assert_eq!(processes[1].pid, 71098);
        assert!(close(processes[1].cpu_seconds, 28.74));
        assert_eq!(processes[1].command, "llama/llama-b13368/llama-server");
    }

    #[test]
    fn cpu_time_forms() {
        assert!(close(parse_cpu_time("1:14.50").unwrap(), 74.5));
        assert!(close(parse_cpu_time("1:02:03.45").unwrap(), 3723.45));
        assert!(close(parse_cpu_time("2-01:00:00").unwrap(), 2.0 * 86_400.0 + 3600.0));
        assert!(parse_cpu_time("soon").is_err());
        assert!(parse_cpu_time("1:2:3:4").is_err());
    }

    #[test]
    fn lsof_reads_command_and_pid() {
        assert_eq!(parse_lsof(LSOF_8100).unwrap(), [("llama-ser".to_string(), 71098)]);
        assert_eq!(parse_lsof(LSOF_8099).unwrap(), [("llama-ser".to_string(), 43833)]);
        // Nothing listening: lsof prints nothing.
        assert!(parse_lsof("").unwrap().is_empty());
    }

    #[test]
    fn footprint_in_bytes_and_in_mb() {
        let exact = parse_footprint(FOOTPRINT_BYTES).unwrap();
        assert_eq!(exact.bytes, 161_727_856);
        assert_eq!(exact.peak_bytes, 223_544_664);
        let rounded = parse_footprint(FOOTPRINT_MB).unwrap();
        assert_eq!(rounded.bytes, 154 * 1024 * 1024);
        assert_eq!(rounded.peak_bytes, 213 * 1024 * 1024);
        // The two readings agree once rounded to whole MiB.
        assert_eq!(mib(exact.bytes).round(), 154.0);
        assert_eq!(mib(exact.peak_bytes).round(), 213.0);
    }

    #[test]
    fn sysctl_reads_the_machine() {
        let machine = parse_sysctl(SYSCTL).unwrap();
        assert_eq!(machine.model, "Mac17,2");
        assert_eq!(machine.chip, "Apple M5");
        assert_eq!(machine.memory_bytes, 17_179_869_184);
        assert_eq!(
            (machine.cores, machine.performance_cores, machine.efficiency_cores),
            (10, 4, 6)
        );
    }

    #[test]
    fn llama_log_gives_device_lines_and_planned_buffers() {
        let log = parse_llama_log(LLAMA_LOG.as_bytes()).unwrap();
        assert!(log.device_lines.iter().all(|line| !line.contains('\u{1b}')));
        assert!(log.device_lines.iter().any(|l| l.contains("offloaded 25/25 layers to GPU")));
        assert!(log.device_lines.iter().any(|l| l.contains("using device MTL0 (Apple M5)")));
        assert!(log.device_lines.iter().any(|l| l.contains("projected to use 782 MiB")));
        assert!(log.device_lines.iter().any(|l| l.contains("load_mode = mmap")));
        assert!(log.device_lines.iter().any(|l| l.contains("n_slots = 4")));
        let planned = &log.planned_mib;
        assert_eq!(planned.len(), 5, "{planned:?}");
        assert!(close(planned["CPU_Mapped model"], 256.0));
        // 25 per-layer lines, adding up to the 261 MiB of the memory breakdown.
        assert!((planned["MTL0_Mapped model"] - 260.99).abs() < 1e-3);
        assert!(close(planned["MTL0 compute"], 521.08));
        assert!(close(planned["CPU compute"], 97.11));
        assert!(close(planned["CPU output"], 4.01));
    }

    #[test]
    fn llama_log_uses_the_last_startup_only() {
        // Made up, in the format of the real log.
        let text = "\u{1b}[34m0.00.1\u{1b}[0m I srv  llama_server: initializing ...\n\
            0.00.2 I load_tensors: offloaded 10/25 layers to GPU\n\
            0.00.3 I sched_reserve:       MTL0 compute buffer size =   100.00 MiB\n\
            0.00.4 I srv  server_on_li: listening on http://127.0.0.1:8100\n\
            \u{1b}[34m1.00.1\u{1b}[0m I srv  llama_server: initializing ...\n\
            1.00.2 I load_tensors: offloaded 25/25 layers to GPU\n\
            1.00.3 I sched_reserve:       MTL0 compute buffer size =   521.08 MiB\n\
            1.00.4 I srv  server_on_li: listening on http://127.0.0.1:8100\n\
            1.00.5 I a request that mentions offloaded and n_slots = 9\n";
        let log = parse_llama_log(text.as_bytes()).unwrap();
        assert_eq!(log.device_lines, ["1.00.2 I load_tensors: offloaded 25/25 layers to GPU"]);
        assert_eq!(log.planned_mib.len(), 1);
        assert!(close(log.planned_mib["MTL0 compute"], 521.08));
        assert!(parse_llama_log("no startup here\n".as_bytes()).is_err());
    }

    #[test]
    fn port_comes_from_the_url() {
        assert_eq!(port_of("http://127.0.0.1:8100").unwrap(), 8100);
        assert_eq!(port_of("http://127.0.0.1:8100/").unwrap(), 8100);
        assert!(port_of("http://localhost").is_err());
    }

    #[test]
    fn verdict_rules() {
        assert_eq!(verdict(3, Some(50.0), Some(1.0)).0, Verdict::TooShort);
        assert_eq!(verdict(10, None, Some(1.0)).0, Verdict::Unclear);
        assert_eq!(verdict(10, Some(10.0), Some(0.1)).0, Verdict::Gpu);
        assert_eq!(verdict(10, Some(4.9), Some(0.5)).0, Verdict::Cpu);
        assert_eq!(verdict(10, Some(4.9), Some(0.4)).0, Verdict::Unclear);
        assert_eq!(verdict(10, Some(7.0), Some(3.0)).0, Verdict::Unclear);
    }

    #[test]
    fn idle_drift_is_not_disturbance_but_a_burst_is() {
        // Idle as measured: 0.01 s of CPU every 7.5 s (0.0013 cores), sampled
        // every 0.5 s for 250 s. The old rule could call this disturbed.
        let idle: Vec<(f64, f64)> = (0..=500)
            .map(|i| {
                let t = i as f64 * 0.5;
                (t, (t / 7.5).floor() * 0.01)
            })
            .collect();
        let gain = max_window_gain(&idle, 5.0);
        assert!(close(gain, 0.01), "{gain}");
        assert!(gain <= DISTURBED_CPU_SECONDS);

        // The same stage with 0.05 s of tester work at 101 s.
        let busy: Vec<(f64, f64)> = idle
            .iter()
            .map(|&(t, cpu)| (t, if t >= 101.0 { cpu + 0.05 } else { cpu }))
            .collect();
        assert!(max_window_gain(&busy, 5.0) > DISTURBED_CPU_SECONDS);
    }

    #[test]
    fn window_gain_handles_short_stages_and_gaps() {
        // A 3 s stage, start and end only: measured as a whole.
        assert!(close(max_window_gain(&[(0.0, 1.00), (3.0, 1.04)], 5.0), 0.04));
        // A missed sample leaves a 7 s gap between neighbours: still compared.
        assert!(close(max_window_gain(&[(0.0, 1.0), (0.5, 1.0), (7.5, 1.05)], 5.0), 0.05));
        // Readings 6 s apart with one in between are not compared directly.
        assert!(close(max_window_gain(&[(0.0, 0.0), (3.0, 0.02), (6.0, 0.04)], 5.0), 0.02));
        assert_eq!(max_window_gain(&[], 5.0), 0.0);
    }

    #[test]
    fn baseline_flags_at_the_limits() {
        let range = |min: f64, max: f64| {
            Some(Stats {
                count: 10,
                mean: (min + max) / 2.0,
                min,
                max,
            })
        };
        assert!(baseline_flags(range(0.0, 9.0), range(500.0, 599.9)).is_empty());
        let flags = baseline_flags(range(0.0, 10.0), range(500.0, 600.0));
        assert_eq!(flags.len(), 2, "{flags:?}");
        assert!(flags[0].starts_with("GPU use varied by 10 points"), "{flags:?}");
        assert!(flags[1].starts_with("GPU memory varied by 100.0 MiB"), "{flags:?}");
        assert!(baseline_flags(None, None).is_empty());
    }

    fn sample(stage: &str, gpu_percent: u64, gpu_mib: u64) -> Sample {
        Sample {
            stage: stage.into(),
            seconds: 0.0,
            gpu: Some(Gpu {
                device_percent: gpu_percent,
                renderer_percent: 0,
                tiler_percent: 0,
                in_use_bytes: gpu_mib * 1024 * 1024,
                allocated_bytes: 0,
            }),
            processes: Vec::new(),
            llama_footprint: None,
            tool_ms: BTreeMap::new(),
            errors: Vec::new(),
        }
    }

    fn boundary(seconds: f64, cpu: [f64; 3]) -> Boundary {
        Boundary {
            seconds,
            processes: (1..=3)
                .map(|pid| ProcessReading {
                    pid,
                    rss_bytes: 0,
                    cpu_seconds: cpu[pid as usize - 1],
                    command: "x".into(),
                })
                .collect(),
        }
    }

    /// Testers' llama-server (process 3) at `cpu` seconds of CPU time.
    fn with_testers(mut sample: Sample, seconds: f64, cpu: f64) -> Sample {
        sample.seconds = seconds;
        sample.processes.push(ProcessReading {
            pid: 3,
            rss_bytes: 0,
            cpu_seconds: cpu,
            command: "x".into(),
        });
        sample
    }

    fn probe() -> Probe {
        Probe {
            machine: parse_sysctl(SYSCTL).unwrap(),
            bench_pid: 1,
            llama_pid: 2,
            bench_port: 8100,
            testers_pid: Some(3),
            testers_note: String::new(),
            llama_log_path: PathBuf::new(),
            llama_log: None,
            llama_log_error: None,
        }
    }

    /// Baseline 0–4.8 s, a warm-up until 5 s, the stage 5–15 s.
    fn marks() -> StageMarks {
        StageMarks {
            name: "embed".into(),
            baseline: Some(boundary(0.0, [0.0, 0.0, 0.0])),
            baseline_end: Some(boundary(4.8, [0.0, 0.0, 0.0])),
            start: boundary(5.0, [0.1, 0.2, 0.01]),
            end: Some(boundary(15.0, [1.1, 10.2, 0.03])),
        }
    }

    #[test]
    fn stage_is_compared_with_its_own_baseline() {
        let mut samples: Vec<Sample> = (0..10).map(|_| sample("embed/baseline", 20, 500)).collect();
        samples.push(sample("between", 90, 9000)); // the warm-up: in neither
        samples.extend((0..20).map(|_| sample("embed", 60, 1500)));

        let report = stage_report(&marks(), &samples, &probe());
        assert_eq!((report.baseline_samples, report.samples), (10, 20));
        assert!(close(report.baseline_seconds.unwrap(), 4.8));
        assert_eq!(report.baseline_steady, Some(true));
        assert!(close(report.gpu_points_above_baseline.unwrap(), 40.0));
        assert!(close(report.bench_cores.unwrap(), 0.1));
        assert!(close(report.llama_cores.unwrap(), 1.0));
        assert!(close(report.gpu_memory_change_mib.unwrap(), 1000.0));
        assert_eq!(report.verdict, Verdict::Gpu);
        // 0.02 s over the whole 10 s stage: idle drift, not disturbed.
        let testers = report.testers.unwrap();
        assert!(close(testers.max_window_cpu_seconds, 0.02));
        assert!(close(testers.stage_cpu_seconds, 0.02));
        assert!(close(testers.window_seconds, 5.0));
        assert!(!testers.disturbed);
    }

    #[test]
    fn unsteady_baseline_is_flagged_and_a_burst_is_disturbed() {
        // One baseline sample at 51%, as in the debug run, and GPU memory
        // moving from 500 to 900 MiB.
        let mut samples: Vec<Sample> = (0..9).map(|_| sample("embed/baseline", 0, 500)).collect();
        samples.push(sample("embed/baseline", 51, 900));
        // Testers idle at 0.01 s until 9 s, then 0.05 s more within 1 s.
        for i in 0..20 {
            let t = 5.0 + i as f64 * 0.5;
            let cpu = if t < 9.0 { 0.01 } else { 0.06 };
            samples.push(with_testers(sample("embed", 60, 1500), t, cpu));
        }
        let mut marks = marks();
        marks.end = Some(boundary(15.0, [1.1, 10.2, 0.06]));

        let report = stage_report(&marks, &samples, &probe());
        assert_eq!(report.baseline_steady, Some(false));
        assert_eq!(report.baseline_flags.len(), 2, "{:?}", report.baseline_flags);
        // The raw figures are kept and the verdict is still given.
        assert_eq!(report.gpu_percent_baseline.unwrap().max, 51.0);
        assert_eq!(report.verdict, Verdict::Gpu);
        let testers = report.testers.unwrap();
        assert!(close(testers.max_window_cpu_seconds, 0.05));
        assert!(testers.disturbed);
    }

    #[test]
    fn stage_without_baseline_has_no_steadiness() {
        let mut marks = marks();
        marks.baseline = None;
        marks.baseline_end = None;
        let samples: Vec<Sample> = (0..20).map(|_| sample("embed", 0, 100)).collect();
        let report = stage_report(&marks, &samples, &probe());
        assert_eq!(report.baseline_steady, None);
        assert!(report.baseline_flags.is_empty());
        assert_eq!(report.verdict, Verdict::Unclear);
    }

    #[test]
    fn stats_keep_count_mean_min_and_max() {
        assert_eq!(stats(&[]), None);
        let s = stats(&[20.0, 30.0, 25.0]).unwrap();
        assert_eq!((s.count, s.min, s.max), (3, 20.0, 30.0));
        assert!(close(s.mean, 25.0));
    }
}
