use cuda_core::{CudaContext, DeviceBuffer, LaunchConfig, LaunchConfig1D};
use cuda_device::{
    DisjointSlice,
    atomic::{DeviceAtomicU32, DeviceAtomicU64},
    kernel, launch_bounds, launch_contract, thread,
};
use cuda_host::cuda_module;
use pcd_rs::{DataKind, PcdDeserialize, PcdMeta, PcdSerialize, Reader, WriterInit};
use std::time::Instant;

const INPUT: &str = "/home/kenji/workspace/rust/cuda_rust_study/data/input/cloud_463.pcd";
const OUTPUT: &str = "data/output/voxel-0.05_world_map_rgb_dense-02.pcd";

const VOXEL: f32 = 0.05;
const STEP: f32 = 4096.0;
/// 1点の要素数：x y z rgb（rgbは0x00RRGGBBのビット列をf32として持つ）
const FIELDS: usize = 4;
/// 1voxelの合計の要素数：x y z 点数 r g b
const SUMS: usize = 7;

fn voxel_of(p: [f32; 3]) -> Option<(u64, [f32; 3])> {
    let (x, y, z) = (p[0] / VOXEL, p[1] / VOXEL, p[2] / VOXEL);
    let (fx, fy, fz) = (x.floor(), y.floor(), z.floor());
    let ok = fx >= -8192.0
        && fx < 8192.0
        && fy >= -8192.0
        && fy < 8192.0
        && fz >= -2048.0
        && fz < 2048.0;
    if !ok {
        return None;
    }
    let ix = (fx as i32 + 8192) as u64;
    let iy = (fy as i32 + 8192) as u64;
    let iz = (fz as i32 + 2048) as u64;
    Some(((iz << 28) | (iy << 14) | ix, [x - fx, y - fy, z - fz]))
}

fn hash(key: u64, mask: usize) -> usize {
    (key.wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 32) as usize & mask
}

#[cuda_module]
mod kernels {
    use cuda_device::{
        atomic::{
            AtomicOrdering::{self, Relaxed},
            DeviceAtomicU32, DeviceAtomicU64,
        },
        gpu_printf,
    };

    use super::*;

    #[kernel]
    #[launch_bounds(256)]
    #[launch_contract(domain = 1, block = (256, 1, 1))]
    pub fn insert(
        pts: &[f32],
        slots: &[DeviceAtomicU64],
        sums: &[DeviceAtomicU32],
        used: &[DeviceAtomicU32],
    ) {
        let i = thread::index_1d().get() * FIELDS;
        if i + 3 >= pts.len() {
            return;
        }
        let Some((key, frac)) = voxel_of([pts[i], pts[i + 1], pts[i + 2]]) else {
            return;
        };

        let tag = key + 1;
        let mask = slots.len() - 1;
        let mut s = hash(key, mask);
        loop {
            match slots[s].compare_exchange(0, tag, Relaxed, Relaxed) {
                Ok(_) => {
                    used[0].fetch_add(1, Relaxed);
                    break;
                }
                Err(old) if old == tag => break,
                Err(_) => s = (s + 1) & mask,
            }
        }

        let rgb = pts[i + 3].to_bits();
        let b = s * SUMS;
        sums[b].fetch_add((frac[0] * STEP) as u32, Relaxed);
        sums[b + 1].fetch_add((frac[1] * STEP) as u32, Relaxed);
        sums[b + 2].fetch_add((frac[2] * STEP) as u32, Relaxed);
        sums[b + 3].fetch_add(1, Relaxed);
        sums[b + 4].fetch_add((rgb >> 16) & 0xFF, Relaxed);
        sums[b + 5].fetch_add((rgb >> 8) & 0xFF, Relaxed);
        sums[b + 6].fetch_add(rgb & 0xFF, Relaxed);
    }

    #[kernel]
    #[launch_bounds(256)]
    #[launch_contract(domain = 1, block = (256, 1, 1))]
    pub fn average(
        slots: &[DeviceAtomicU64],
        sums: &[DeviceAtomicU32],
        used: &[DeviceAtomicU32],
        mut out: DisjointSlice<f32>,
    ) {
        let s = thread::index_1d().get();
        if s >= slots.len() {
            return;
        }
        let tag = slots[s].load(Relaxed);
        if tag == 0 {
            return;
        }
        let key = tag - 1;
        let cell = [
            (key & 0x3FFF) as f32 - 8192.0,
            ((key >> 14) & 0x3FFF) as f32 - 8192.0,
            (key >> 28) as f32 - 2048.0,
        ];
        let b = s * SUMS;
        let count = sums[b + 3].load(Relaxed);
        let n = count as f32;
        let o = used[0].fetch_sub(1, Relaxed) as usize - 1;
        let mut a = 0;
        while a < 3 {
            let mean = sums[b + a].load(Relaxed) as f32 / n / STEP;
            unsafe { *out.get_unchecked_mut(o * FIELDS + a) = (cell[a] + mean) * VOXEL };
            a += 1;
        }

        // 色は四捨五入した平均を0x00RRGGBBに戻す
        let mut rgb = 0;
        let mut c = 4;
        while c < SUMS {
            rgb = (rgb << 8) | ((sums[b + c].load(Relaxed) + count / 2) / count);
            c += 1;
        }
        unsafe { *out.get_unchecked_mut(o * FIELDS + 3) = f32::from_bits(rgb) };
    }
}

/// `x y z rgb` 形式の1点。名前・型・順番がファイルと違えば読み込み時にエラーになる
#[derive(PcdDeserialize, PcdSerialize)]
struct RgbPoint {
    x: f32,
    y: f32,
    z: f32,
    rgb: f32,
}

/// `x y z intensity timestamp` 形式の1点
#[derive(PcdDeserialize, PcdSerialize)]
struct LidarPoint {
    x: f32,
    y: f32,
    z: f32,
    intensity: f32,
    timestamp: f64,
}

#[derive(Clone, Copy)]
enum Format {
    Rgb,
    Lidar,
}

/// PCDを読み、x y z rgbを順に並べた配列と形式を返す。形式はヘッダーのFIELDSで見分ける。
/// intensityとtimestampは使わないので、Lidar形式のrgbの位置には0を入れる
fn load_pcd(path: &str) -> Result<(Vec<f32>, Format), Box<dyn std::error::Error>> {
    let meta = PcdMeta::from_path(path)?;
    let names: Vec<&str> = meta.field_defs.iter().map(|f| f.name.as_str()).collect();
    let mut pts = Vec::with_capacity(meta.num_points as usize * FIELDS);
    let format = match names[..] {
        ["x", "y", "z", "rgb"] => {
            for p in Reader::<RgbPoint, _>::open(path)? {
                let p = p?;
                pts.extend([p.x, p.y, p.z, p.rgb]);
            }
            Format::Rgb
        }
        ["x", "y", "z", "intensity", "timestamp"] => {
            for p in Reader::<LidarPoint, _>::open(path)? {
                let p = p?;
                pts.extend([p.x, p.y, p.z, 0.0]);
            }
            Format::Lidar
        }
        _ => return Err(format!("未対応のPCD形式: FIELDS {}", names.join(" ")).into()),
    };
    Ok((pts, format))
}

/// 指定した形式で、binaryのPCDを保存する。Lidar形式のintensityとtimestampは0にする
fn save_pcd(path: &str, pts: &[f32], format: Format) -> pcd_rs::Result<()> {
    let pts = pts.chunks_exact(FIELDS);
    match format {
        Format::Rgb => write_points(
            path,
            pts.map(|p| RgbPoint {
                x: p[0],
                y: p[1],
                z: p[2],
                rgb: p[3],
            }),
        ),
        Format::Lidar => write_points(
            path,
            pts.map(|p| LidarPoint {
                x: p[0],
                y: p[1],
                z: p[2],
                intensity: 0.0,
                timestamp: 0.0,
            }),
        ),
    }
}

fn write_points<P: PcdSerialize>(
    path: &str,
    points: impl ExactSizeIterator<Item = P>,
) -> pcd_rs::Result<()> {
    let mut writer = WriterInit {
        width: points.len() as u64,
        height: 1,
        viewpoint: Default::default(),
        data_kind: DataKind::Binary,
        schema: None,
        version: None,
    }
    .create::<P, _>(path)?;
    for p in points {
        writer.push(&p)?;
    }
    writer.finish()
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let (pts, format) = load_pcd(INPUT)?;
    let n = pts.len() / FIELDS;
    // 表の大きさ：点数の1.25倍以上の2の累乗。必ず空きが残る
    let cap = (n + n / 4 + 1).next_power_of_two();

    let init_start = Instant::now();
    let ctx = CudaContext::new(0)?;
    let stream = ctx.default_stream();
    // SAFETY: このクレートが生成したモジュールを読み込む
    let m = unsafe { kernels::load(&ctx)? };
    let blocks = |len: usize| LaunchConfig1D::new(len.div_ceil(256) as u32, 256, 0);
    // GPUがここまでの処理を終えた時刻を記録する
    let mark = || stream.record_event(Some(cuda_core::sys::CUevent_flags_enum_CU_EVENT_DEFAULT));
    let init_time = init_start.elapsed();

    // ここからGPUへの転送、計算、ホストへの転送までを測る
    let total_start = Instant::now();
    let pts_dev = DeviceBuffer::from_host(&stream, &pts)?;
    let slots = DeviceBuffer::<u64>::zeroed(&stream, cap)?.wrap_elem::<DeviceAtomicU64>();
    let sums = DeviceBuffer::<u32>::zeroed(&stream, cap * SUMS)?.wrap_elem::<DeviceAtomicU32>();
    let used = DeviceBuffer::<u32>::zeroed(&stream, 1)?.wrap_elem::<DeviceAtomicU32>();

    // 1. 登録と合計
    let cfg = m.prepare_insert(blocks(n))?;
    let insert_start = mark()?;
    m.insert(&stream, &cfg, &pts_dev, &slots, &sums, &used)?;
    let insert_end = mark()?;

    // 2. voxelの数を読み、出力をその分だけ確保
    let used = used.peel_elem::<u32>();
    let voxels = used.to_host_vec(&stream)?[0] as usize;
    let used = used.wrap_elem::<DeviceAtomicU32>();
    let mut out = DeviceBuffer::<f32>::zeroed(&stream, voxels * FIELDS)?;

    // 3. 平均
    let cfg = m.prepare_average(blocks(cap))?;
    let average_start = mark()?;
    m.average(&stream, &cfg, &slots, &sums, &used, &mut out)?;
    let average_end = mark()?;

    // GPUの完了を待ってから返るので、ここで計測を終える
    let result = out.to_host_vec(&stream)?;
    let total_time = total_start.elapsed();

    // 4. 保存
    save_pcd(OUTPUT, &result, format)?;
    println!("{n}点 → {voxels}点: {OUTPUT}");

    let insert_ms = insert_start.elapsed_ms(&insert_end)?;
    let average_ms = average_start.elapsed_ms(&average_end)?;
    println!("GPU初期化: {:.3} ms", init_time.as_secs_f64() * 1e3);
    println!(
        "処理時間（IO・初期化を除く）: {:.3} ms",
        total_time.as_secs_f64() * 1e3
    );
    println!("  カーネル合計: {:.3} ms", insert_ms + average_ms);
    println!("    insert:  {insert_ms:.3} ms");
    println!("    average: {average_ms:.3} ms");
    Ok(())
}
