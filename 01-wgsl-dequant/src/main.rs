//! Q4_0 / Q8_0 dequantization on the GPU (WGSL through wgpu/Vulkan).
//!
//!   wgsl-dequant check <out_dir> <n_blocks>   write random blocks + GPU output for the NumPy test
//!   wgsl-dequant bench [n_blocks] [iters] [reps]  print one JSON line per format with the measured throughput
//!
//! Block layouts follow GGML (ggml-common.h): 32 weights per block, one f16 scale first.
//!   Q4_0: f16 d, u8 qs[16]  (18 bytes)  x[j] = ((qs[j] & 15) - 8) * d, x[j+16] = ((qs[j] >> 4) - 8) * d
//!   Q8_0: f16 d, i8 qs[32]  (34 bytes)  x[j] = qs[j] * d
use std::time::Instant;

const SHADER: &str = r#"
@group(0) @binding(0) var<storage, read> src: array<u32>;
@group(0) @binding(1) var<storage, read_write> dst: array<f32>;
@group(0) @binding(2) var<uniform> p: vec4<u32>; // p.x = number of blocks

// Blocks are 18 or 34 bytes, so they are not u32-aligned: read bytes out of the u32 array.
fn byte(off: u32) -> u32 { return (src[off >> 2u] >> ((off & 3u) * 8u)) & 0xFFu; }
fn scale(base: u32) -> f32 { return unpack2x16float(byte(base) | (byte(base + 1u) << 8u)).x; }
// 2D dispatch: more than 65535 workgroups do not fit in x.
fn index(g: vec3<u32>, nw: vec3<u32>) -> u32 { return g.x + g.y * nw.x * 256u; }

@compute @workgroup_size(256)
fn q4_0(@builtin(global_invocation_id) g: vec3<u32>, @builtin(num_workgroups) nw: vec3<u32>) {
    let i = index(g, nw);            // one thread = one packed byte = two outputs
    let b = i / 16u;
    let j = i % 16u;
    if (b >= p.x) { return; }
    let base = b * 18u;
    let d = scale(base);
    let q = byte(base + 2u + j);
    dst[b * 32u + j] = f32(i32(q & 0xFu) - 8) * d;
    dst[b * 32u + j + 16u] = f32(i32(q >> 4u) - 8) * d;
}

@compute @workgroup_size(256)
fn q8_0(@builtin(global_invocation_id) g: vec3<u32>, @builtin(num_workgroups) nw: vec3<u32>) {
    let i = index(g, nw);            // one thread = one output
    let b = i / 32u;
    let j = i % 32u;
    if (b >= p.x) { return; }
    let base = b * 34u;
    let q = bitcast<i32>(byte(base + 2u + j) << 24u) >> 24u; // sign-extend i8
    dst[i] = f32(q) * scale(base);
}
"#;

#[derive(Clone, Copy)]
enum Fmt { Q4_0, Q8_0 }

impl Fmt {
    fn name(self) -> &'static str { match self { Fmt::Q4_0 => "q4_0", Fmt::Q8_0 => "q8_0" } }
    fn block_bytes(self) -> usize { match self { Fmt::Q4_0 => 18, Fmt::Q8_0 => 34 } }
    fn threads_per_block(self) -> u32 { match self { Fmt::Q4_0 => 16, Fmt::Q8_0 => 32 } }
}

struct Gpu { dev: wgpu::Device, queue: wgpu::Queue, name: String, q4: wgpu::ComputePipeline, q8: wgpu::ComputePipeline }

fn gpu() -> Gpu {
    let instance = wgpu::Instance::new(wgpu::InstanceDescriptor {
        backends: wgpu::Backends::VULKAN, ..wgpu::InstanceDescriptor::new_without_display_handle()
    });
    let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
        power_preference: wgpu::PowerPreference::HighPerformance, ..Default::default()
    })).expect("no Vulkan GPU found");
    let name = adapter.get_info().name;
    let (dev, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
        required_limits: adapter.limits(), ..Default::default()
    })).expect("could not open the GPU");
    let module = dev.create_shader_module(wgpu::ShaderModuleDescriptor { label: None, source: wgpu::ShaderSource::Wgsl(SHADER.into()) });
    let pipe = |entry: &str| dev.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: None, layout: None, module: &module, entry_point: Some(entry),
        compilation_options: Default::default(), cache: None,
    });
    let (q4, q8) = (pipe("q4_0"), pipe("q8_0"));
    Gpu { dev, queue, name, q4, q8 }
}

/// Deterministic blocks. Every 64th block gets an f16 subnormal scale to probe how the GPU unpacks it.
fn gen(fmt: Fmt, n_blocks: usize, mut s: u64) -> Vec<u8> {
    let mut rnd = move || { s ^= s << 13; s ^= s >> 7; s ^= s << 17; s };
    let mut out = Vec::with_capacity(n_blocks * fmt.block_bytes());
    for b in 0..n_blocks {
        let d = if b % 64 == 63 {
            half::f16::from_bits((rnd() as u16 & 0x03FF).max(1) | (rnd() as u16 & 0x8000))
        } else {
            half::f16::from_f32(((rnd() % 20001) as f32 / 10000.0 - 1.0) * 0.05)
        };
        out.extend_from_slice(&d.to_bits().to_le_bytes());
        for _ in 2..fmt.block_bytes() { out.push(rnd() as u8); }
    }
    out
}

struct Job { bind: wgpu::BindGroup, dst: wgpu::Buffer, n_out: usize, groups: (u32, u32), fmt: Fmt }

fn prepare(g: &Gpu, fmt: Fmt, raw: &[u8]) -> Job {
    use wgpu::util::DeviceExt;
    let n_blocks = raw.len() / fmt.block_bytes();
    let mut padded = raw.to_vec();
    padded.resize(raw.len().div_ceil(4) * 4, 0);
    let src = g.dev.create_buffer_init(&wgpu::util::BufferInitDescriptor { label: None, contents: &padded, usage: wgpu::BufferUsages::STORAGE });
    let n_out = n_blocks * 32;
    let dst = g.dev.create_buffer(&wgpu::BufferDescriptor {
        label: None, size: (n_out * 4) as u64, usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC, mapped_at_creation: false,
    });
    let p = g.dev.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: None, contents: bytemuck::cast_slice(&[n_blocks as u32, 0, 0, 0]), usage: wgpu::BufferUsages::UNIFORM,
    });
    let pipe = match fmt { Fmt::Q4_0 => &g.q4, Fmt::Q8_0 => &g.q8 };
    let bind = g.dev.create_bind_group(&wgpu::BindGroupDescriptor {
        label: None, layout: &pipe.get_bind_group_layout(0),
        entries: &[
            wgpu::BindGroupEntry { binding: 0, resource: src.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 1, resource: dst.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 2, resource: p.as_entire_binding() },
        ],
    });
    let total = (n_blocks as u32 * fmt.threads_per_block()).div_ceil(256);
    let x = total.min(65535);
    Job { bind, dst, n_out, groups: (x, total.div_ceil(x)), fmt }
}

/// `reps` dispatches in one submit, one wait: per-dispatch sync overhead is paid once.
fn dispatch(g: &Gpu, job: &Job, reps: usize) {
    let mut enc = g.dev.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
    {
        let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor { label: None, timestamp_writes: None });
        pass.set_pipeline(match job.fmt { Fmt::Q4_0 => &g.q4, Fmt::Q8_0 => &g.q8 });
        pass.set_bind_group(0, &job.bind, &[]);
        for _ in 0..reps { pass.dispatch_workgroups(job.groups.0, job.groups.1, 1); }
    }
    g.queue.submit([enc.finish()]);
    g.dev.poll(wgpu::PollType::wait_indefinitely()).expect("GPU wait failed");
}

fn read(g: &Gpu, job: &Job) -> Vec<f32> {
    let size = (job.n_out * 4) as u64;
    let staging = g.dev.create_buffer(&wgpu::BufferDescriptor {
        label: None, size, usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false,
    });
    let mut enc = g.dev.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
    enc.copy_buffer_to_buffer(&job.dst, 0, &staging, 0, size);
    g.queue.submit([enc.finish()]);
    let sl = staging.slice(..);
    sl.map_async(wgpu::MapMode::Read, |_| {});
    g.dev.poll(wgpu::PollType::wait_indefinitely()).expect("readback failed");
    let out = bytemuck::cast_slice(&sl.get_mapped_range()).to_vec();
    out
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let arg = |i: usize, d: usize| a.get(i).map(|s| s.parse().expect("expected a number")).unwrap_or(d);
    let g = gpu();
    match a.get(1).map(String::as_str) {
        Some("check") => {
            let dir = std::path::Path::new(a.get(2).expect("usage: check <out_dir> <n_blocks>"));
            let n = arg(3, 4096);
            for (fmt, seed) in [(Fmt::Q4_0, 0x9E3779B97F4A7C15u64), (Fmt::Q8_0, 0xD1B54A32D192ED03)] {
                let raw = gen(fmt, n, seed);
                let job = prepare(&g, fmt, &raw);
                dispatch(&g, &job, 1);
                let out = read(&g, &job);
                std::fs::write(dir.join(format!("{}.blocks", fmt.name())), &raw).unwrap();
                std::fs::write(dir.join(format!("{}.f32", fmt.name())), bytemuck::cast_slice(&out)).unwrap();
            }
            println!("{{\"gpu\":\"{}\",\"n_blocks\":{}}}", g.name, n);
        }
        Some("bench") => {
            let n = arg(2, 1 << 21);
            let iters = arg(3, 30);
            let reps = arg(4, 20);
            for fmt in [Fmt::Q4_0, Fmt::Q8_0] {
                let raw = gen(fmt, n, 1);
                let job = prepare(&g, fmt, &raw);
                for _ in 0..5 { dispatch(&g, &job, reps); } // warm-up
                let mut ms: Vec<f64> = (0..iters).map(|_| {
                    let t = Instant::now();
                    dispatch(&g, &job, reps);
                    t.elapsed().as_secs_f64() * 1e3 / reps as f64
                }).collect();
                ms.sort_by(|x, y| x.partial_cmp(y).unwrap());
                let med = ms[iters / 2];
                let bytes = (raw.len() + job.n_out * 4) as f64; // read + write
                println!(
                    "{{\"gpu\":\"{}\",\"fmt\":\"{}\",\"n_weights\":{},\"iters\":{},\"reps_per_submit\":{},\"median_ms\":{:.3},\"min_ms\":{:.3},\"max_ms\":{:.3},\"gweights_per_s\":{:.2},\"gb_per_s\":{:.1}}}",
                    g.name, fmt.name(), job.n_out, iters, reps, med, ms[0], ms[iters - 1],
                    job.n_out as f64 / med / 1e6, bytes / med / 1e6
                );
            }
        }
        _ => eprintln!("usage: wgsl-dequant check <out_dir> <n_blocks> | bench [n_blocks] [iters] [reps]"),
    }
}
