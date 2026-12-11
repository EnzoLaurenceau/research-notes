//! Q8_0 matrix-vector product y = W x on the GPU, one shader per workgroup size.
//!
//!   wg-sweep check <out_dir> <rows> <cols>              write W, x and y for every workgroup size (for the NumPy test)
//!   wg-sweep sweep <rows> <cols> <rounds> <iters> <reps>  print one JSON line per workgroup size, timed on the GPU
//!
//! Q8_0 block (GGML layout, ggml-common.h): f16 scale d, then 32 x i8. 34 bytes, so rows are read as bytes from a u32 array.
//! One workgroup computes one row: each thread sums 4 weights at a time with a stride of WG*4, then a tree reduction
//! in workgroup memory adds the WG partial sums.
use std::time::Instant;

const SIZES: [u32; 6] = [32, 64, 128, 256, 512, 1024];

fn shader(wg: u32) -> String {
    format!(r#"
@group(0) @binding(0) var<storage, read> w: array<u32>;
@group(0) @binding(1) var<storage, read> x: array<f32>;
@group(0) @binding(2) var<storage, read_write> y: array<f32>;
@group(0) @binding(3) var<uniform> p: vec4<u32>; // p.x = rows, p.y = cols

var<workgroup> part: array<f32, {wg}>;

fn byte(off: u32) -> u32 {{ return (w[off >> 2u] >> ((off & 3u) * 8u)) & 0xFFu; }}
fn qi8(off: u32) -> f32 {{ return f32(bitcast<i32>(byte(off) << 24u) >> 24u); }}

@compute @workgroup_size({wg})
fn main(@builtin(workgroup_id) g: vec3<u32>, @builtin(local_invocation_index) t: u32, @builtin(num_workgroups) nw: vec3<u32>) {{
    let row = g.x + g.y * nw.x;
    let cols = p.y;
    var s = 0.0;
    if (row < p.x) {{
        let row_base = row * (cols / 32u) * 34u;
        for (var c = t * 4u; c < cols; c += {wg}u * 4u) {{
            let base = row_base + (c / 32u) * 34u;
            let d = unpack2x16float(byte(base) | (byte(base + 1u) << 8u)).x;
            let q = base + 2u + (c % 32u);
            s += d * (qi8(q) * x[c] + qi8(q + 1u) * x[c + 1u] + qi8(q + 2u) * x[c + 2u] + qi8(q + 3u) * x[c + 3u]);
        }}
    }}
    part[t] = s;
    workgroupBarrier();
    for (var k = {wg}u / 2u; k > 0u; k = k / 2u) {{
        if (t < k) {{ part[t] += part[t + k]; }}
        workgroupBarrier();
    }}
    if (t == 0u && row < p.x) {{ y[row] = part[0]; }}
}}
"#)
}

struct Gpu { dev: wgpu::Device, queue: wgpu::Queue, name: String, driver: String, max_wg: u32, ts: bool, qs: Option<wgpu::QuerySet> }

fn gpu() -> Gpu {
    let instance = wgpu::Instance::new(wgpu::InstanceDescriptor {
        backends: wgpu::Backends::VULKAN, ..wgpu::InstanceDescriptor::new_without_display_handle()
    });
    let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
        power_preference: wgpu::PowerPreference::HighPerformance, ..Default::default()
    })).expect("no Vulkan GPU found");
    let info = adapter.get_info();
    let ts = adapter.features().contains(wgpu::Features::TIMESTAMP_QUERY);
    let limits = adapter.limits();
    let (dev, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
        required_features: if ts { wgpu::Features::TIMESTAMP_QUERY } else { wgpu::Features::empty() },
        required_limits: limits.clone(), ..Default::default()
    })).expect("could not open the GPU");
    let qs = ts.then(|| dev.create_query_set(&wgpu::QuerySetDescriptor { label: None, ty: wgpu::QueryType::Timestamp, count: 2 }));
    Gpu { dev, queue, name: info.name, driver: info.driver_info, max_wg: limits.max_compute_invocations_per_workgroup, ts, qs }
}

/// Deterministic Q8_0 rows (scales in [-0.05, 0.05]) and an x vector in [-1, 1].
fn gen(rows: usize, cols: usize, mut s: u64) -> (Vec<u8>, Vec<f32>) {
    let mut rnd = move || { s ^= s << 13; s ^= s >> 7; s ^= s << 17; s };
    let mut w = Vec::with_capacity(rows * cols / 32 * 34);
    for _ in 0..rows * cols / 32 {
        let d = half::f16::from_f32(((rnd() % 20001) as f32 / 10000.0 - 1.0) * 0.05);
        w.extend_from_slice(&d.to_bits().to_le_bytes());
        for _ in 0..32 { w.push(rnd() as u8); }
    }
    let x = (0..cols).map(|_| (rnd() % 20001) as f32 / 10000.0 - 1.0).collect();
    (w, x)
}

struct Job { pipe: wgpu::ComputePipeline, bind: wgpu::BindGroup, groups: (u32, u32) }

struct Bufs { w: wgpu::Buffer, x: wgpu::Buffer, y: wgpu::Buffer, p: wgpu::Buffer, rows: usize }

fn upload(g: &Gpu, w: &[u8], x: &[f32], rows: usize, cols: usize) -> Bufs {
    use wgpu::util::DeviceExt;
    let mut padded = w.to_vec();
    padded.resize(w.len().div_ceil(4) * 4, 0);
    let init = |c: &[u8], u| g.dev.create_buffer_init(&wgpu::util::BufferInitDescriptor { label: None, contents: c, usage: u });
    Bufs {
        w: init(&padded, wgpu::BufferUsages::STORAGE),
        x: init(bytemuck::cast_slice(x), wgpu::BufferUsages::STORAGE),
        y: g.dev.create_buffer(&wgpu::BufferDescriptor {
            label: None, size: (rows * 4) as u64, usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC, mapped_at_creation: false,
        }),
        p: init(bytemuck::cast_slice(&[rows as u32, cols as u32, 0, 0]), wgpu::BufferUsages::UNIFORM),
        rows,
    }
}

fn job(g: &Gpu, b: &Bufs, wg: u32) -> Job {
    let module = g.dev.create_shader_module(wgpu::ShaderModuleDescriptor { label: None, source: wgpu::ShaderSource::Wgsl(shader(wg).into()) });
    let pipe = g.dev.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: None, layout: None, module: &module, entry_point: Some("main"), compilation_options: Default::default(), cache: None,
    });
    let bind = g.dev.create_bind_group(&wgpu::BindGroupDescriptor {
        label: None, layout: &pipe.get_bind_group_layout(0),
        entries: &[
            wgpu::BindGroupEntry { binding: 0, resource: b.w.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 1, resource: b.x.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 2, resource: b.y.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 3, resource: b.p.as_entire_binding() },
        ],
    });
    let gx = (b.rows as u32).min(65535);
    Job { pipe, bind, groups: (gx, (b.rows as u32).div_ceil(gx)) }
}

/// `reps` dispatches inside one compute pass. Returns GPU ms per dispatch (timestamp queries) and wall ms per dispatch.
///
/// How the timestamps are read back is set by WG_TS (default `both`):
///   same   resolve in the same command buffer as the pass
///   second resolve in a new submit, after the pass has finished
///   both   do both, read the second copy
/// On the machine in the README, `same` and `second` often returned the previous call's duration; `both` never did.
/// I have not found why. WG_FRESH_QS=1 makes a new query set per call. WG_TRACE=1 prints every sample to stderr.
fn run(g: &Gpu, j: &Job, reps: usize) -> (Option<f64>, f64) {
    let mode = std::env::var("WG_TS").unwrap_or_else(|_| "both".into());
    assert!(["same", "second", "both"].contains(&mode.as_str()), "WG_TS must be same, second or both");
    let (same_submit, second_submit) = (mode != "second", mode != "same");
    let fresh = (g.ts && std::env::var_os("WG_FRESH_QS").is_some())
        .then(|| g.dev.create_query_set(&wgpu::QuerySetDescriptor { label: None, ty: wgpu::QueryType::Timestamp, count: 2 }));
    let qs = fresh.as_ref().or(g.qs.as_ref());
    let buf = |u| g.dev.create_buffer(&wgpu::BufferDescriptor { label: None, size: 16, usage: u, mapped_at_creation: false });
    let resolve = buf(wgpu::BufferUsages::QUERY_RESOLVE | wgpu::BufferUsages::COPY_SRC);
    let read = buf(wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST);
    let copy_ticks = |enc: &mut wgpu::CommandEncoder, q: &wgpu::QuerySet| {
        enc.resolve_query_set(q, 0..2, &resolve, 0);
        enc.copy_buffer_to_buffer(&resolve, 0, &read, 0, 16);
    };
    let wait = || { g.dev.poll(wgpu::PollType::wait_indefinitely()).expect("GPU wait failed"); };
    let mut enc = g.dev.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
    {
        let tw = qs.map(|q| wgpu::ComputePassTimestampWrites {
            query_set: q, beginning_of_pass_write_index: Some(0), end_of_pass_write_index: Some(1),
        });
        let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor { label: None, timestamp_writes: tw });
        pass.set_pipeline(&j.pipe);
        pass.set_bind_group(0, &j.bind, &[]);
        for _ in 0..reps { pass.dispatch_workgroups(j.groups.0, j.groups.1, 1); }
    }
    if let (Some(q), true) = (qs, same_submit) { copy_ticks(&mut enc, q); }
    let t = Instant::now();
    g.queue.submit([enc.finish()]);
    wait();
    let wall = t.elapsed().as_secs_f64() * 1e3 / reps as f64;
    let gpu_ms = qs.map(|q| {
        if second_submit {
            let mut e2 = g.dev.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
            copy_ticks(&mut e2, q);
            g.queue.submit([e2.finish()]);
            wait();
        }
        let sl = read.slice(..);
        sl.map_async(wgpu::MapMode::Read, |_| {});
        wait();
        let ticks: Vec<u64> = bytemuck::cast_slice(&sl.get_mapped_range()).to_vec();
        (ticks[1] - ticks[0]) as f64 * g.queue.get_timestamp_period() as f64 / 1e6 / reps as f64
    });
    (gpu_ms, wall)
}

fn read_y(g: &Gpu, b: &Bufs) -> Vec<f32> {
    let size = (b.rows * 4) as u64;
    let staging = g.dev.create_buffer(&wgpu::BufferDescriptor {
        label: None, size, usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false,
    });
    let mut enc = g.dev.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
    enc.copy_buffer_to_buffer(&b.y, 0, &staging, 0, size);
    g.queue.submit([enc.finish()]);
    let sl = staging.slice(..);
    sl.map_async(wgpu::MapMode::Read, |_| {});
    g.dev.poll(wgpu::PollType::wait_indefinitely()).expect("readback failed");
    let out = bytemuck::cast_slice(&sl.get_mapped_range()).to_vec();
    out
}

fn median(mut v: Vec<f64>) -> (f64, f64, f64) {
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    (v[v.len() / 2], v[0], v[v.len() - 1])
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let arg = |i: usize, d: usize| a.get(i).map(|s| s.parse().expect("expected a number")).unwrap_or(d);
    let g = gpu();
    let sizes: Vec<u32> = SIZES.iter().copied().filter(|&s| s <= g.max_wg).collect();
    match a.get(1).map(String::as_str) {
        Some("check") => {
            let dir = std::path::Path::new(a.get(2).expect("usage: check <out_dir> <rows> <cols>"));
            let (rows, cols) = (arg(3, 300), arg(4, 4096));
            assert!(cols % 32 == 0, "cols must be a multiple of 32");
            let (w, x) = gen(rows, cols, 0x9E3779B97F4A7C15);
            let b = upload(&g, &w, &x, rows, cols);
            std::fs::write(dir.join("w.q8_0"), &w).unwrap();
            std::fs::write(dir.join("x.f32"), bytemuck::cast_slice(&x)).unwrap();
            for &wg in &sizes {
                run(&g, &job(&g, &b, wg), 1);
                std::fs::write(dir.join(format!("y_{wg}.f32")), bytemuck::cast_slice(&read_y(&g, &b))).unwrap();
            }
            println!("{{\"gpu\":\"{}\",\"rows\":{rows},\"cols\":{cols},\"sizes\":{:?}}}", g.name, sizes);
        }
        Some("sweep") => {
            let (rows, cols) = (arg(2, 4096), arg(3, 4096));
            let (rounds, iters, reps) = (arg(4, 5), arg(5, 10), arg(6, 20));
            assert!(cols % 32 == 0, "cols must be a multiple of 32");
            let (w, x) = gen(rows, cols, 1);
            let b = upload(&g, &w, &x, rows, cols);
            let jobs: Vec<Job> = sizes.iter().map(|&s| job(&g, &b, s)).collect();
            for j in &jobs { for _ in 0..3 { run(&g, j, reps); } } // warm-up
            let mut gpu_ms = vec![Vec::new(); jobs.len()];
            let mut wall_ms = vec![Vec::new(); jobs.len()];
            // Rounds visit the sizes in a shuffled order, so clock or thermal drift does not favour one size.
            let trace = std::env::var_os("WG_TRACE").is_some(); // one stderr line per sample
            let mut s = 0x2545F4914F6CDD1Du64;
            let mut order: Vec<usize> = (0..jobs.len()).collect();
            for _ in 0..rounds {
                for i in (1..order.len()).rev() {
                    s ^= s << 13; s ^= s >> 7; s ^= s << 17;
                    order.swap(i, (s % (i as u64 + 1)) as usize);
                }
                for &k in &order {
                    for it in 0..iters {
                        let (gm, wm) = run(&g, &jobs[k], reps);
                        if trace { eprintln!("{{\"wg\":{},\"iter\":{it},\"gpu_ms\":{:.4},\"wall_ms\":{wm:.4}}}", sizes[k], gm.unwrap_or(f64::NAN)); }
                        if let Some(gm) = gm { gpu_ms[k].push(gm); }
                        wall_ms[k].push(wm);
                    }
                }
            }
            let bytes = (w.len() + cols * 4 + rows * 4) as f64;
            for (k, &wg) in sizes.iter().enumerate() {
                let (wmed, wmin, wmax) = median(wall_ms[k].clone());
                let gpu = if gpu_ms[k].is_empty() { "null".to_string() } else {
                    let (m, lo, hi) = median(gpu_ms[k].clone());
                    format!("{{\"median_ms\":{m:.4},\"min_ms\":{lo:.4},\"max_ms\":{hi:.4},\"gb_per_s\":{:.1}}}", bytes / m / 1e6)
                };
                println!(
                    "{{\"gpu\":\"{}\",\"driver\":\"{}\",\"rows\":{rows},\"cols\":{cols},\"wg\":{wg},\"samples\":{},\"reps\":{reps},\"gpu_time\":{gpu},\"wall\":{{\"median_ms\":{wmed:.4},\"min_ms\":{wmin:.4},\"max_ms\":{wmax:.4}}}}}",
                    g.name, g.driver, wall_ms[k].len()
                );
            }
        }
        _ => eprintln!("usage: wg-sweep check <out_dir> <rows> <cols> | sweep <rows> <cols> <rounds> <iters> <reps>"),
    }
}
