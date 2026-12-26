use cuda_core::{CudaContext, DeviceBuffer, LaunchConfig, LaunchConfig1D};
use cuda_device::{
    DisjointSlice, atomic::DeviceAtomicU32, kernel, launch_bounds, launch_contract, thread,
};
use cuda_host::cuda_module;

const HALF_XY: f32 = 8192.0;
const HALF_Z: f32 = 2048.0;
const INVALID: u64 = (1 << 40) - 1;

fn voxel_key(x: f32, y: f32, z: f32, inv: f32) -> u64 {
    let fx = (x * inv).floor();
    let fy = (y * inv).floor();
    let fz = (z * inv).floor();

    let ok = fx >= -HALF_XY
        && fx < HALF_XY
        && fy >= -HALF_XY
        && fy < HALF_XY
        && fz >= -HALF_Z
        && fz < HALF_Z - 1.0;
    if !ok {
        return INVALID;
    }

    let ix = (fx as i32 + 8192) as u64;
    let iy = (fy as i32 + 8192) as u64;
    let iz = (fz as i32 + 2048) as u64;

    (iz << 28) | (iy << 14) | ix
}

#[cuda_module]
mod kernels {
    use cuda_device::{
        atomic::{AtomicOrdering, DeviceAtomicU32},
        gpu_printf,
    };

    use super::*;

    #[kernel]
    #[launch_bounds(256)]
    #[launch_contract(domain = 1, block = (256, 1, 1))]
    pub fn compute_keys(pts: &[f32], inv: f32, mut keys: DisjointSlice<u64>) {
        let idx = thread::index_1d();
        let i = idx.get() * 3;
        if let Some(k) = keys.get_mut(idx) {
            *k = voxel_key(pts[i], pts[i + 1], pts[i + 2], inv);
        }
    }
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let pts: Vec<f32> = vec![
        1.31,
        -0.52,
        0.91,
        1.34,
        -0.53,
        0.94, // 1点目と同じvoxel
        5.01,
        2.02,
        0.32,
        f32::NAN,
        0.0,
        0.0, // 無効点
    ];
    let n = pts.len() / 3;
    let inv = 1.0 / 0.05_f32;

    let ctx = CudaContext::new(0)?;
    let stream = ctx.default_stream();
    let pts_dev = DeviceBuffer::from_host(&stream, &pts)?;
    let mut keys_dev = DeviceBuffer::<u64>::zeroed(&stream, n)?;

    // SAFETY: このクレートが生成したモジュールを読み込む
    let m = unsafe { kernels::load(&ctx)? };
    let blocks = n.div_ceil(256) as u32;
    let cfg = m.prepare_compute_keys(LaunchConfig1D::new(blocks, 256, 0))?;
    m.compute_keys(&stream, &cfg, &pts_dev, inv, &mut keys_dev)?;

    let keys = keys_dev.to_host_vec(&stream)?;
    for (i, k) in keys.iter().enumerate() {
        // CPUでも同じ関数で計算して比べる
        let c = voxel_key(pts[i * 3], pts[i * 3 + 1], pts[i * 3 + 2], inv);
        println!("点{i}: {k} 一致={}", *k == c);
    }

    Ok(())
}
