use cuda_core::{
    CudaContext, CudaStream, DeviceBuffer, LaunchConfig1D,
    memory::{memcpy_dtoh_async, memcpy_htod_async, memset_d8_async},
};
use cuda_device::{
    DisjointSlice,
    atomic::{DeviceAtomicU32, DeviceAtomicU64},
    kernel, launch_bounds, launch_contract, thread,
};
use cuda_host::cuda_module;
use pcd_rs::{DataKind, PcdDeserialize, PcdMeta, PcdSerialize, Reader, WriterInit};
use std::{error::Error, sync::Arc, time::Instant};

const INPUT: &str = "data/input/voxel-0.025_world_map_rgb_dense.pcd";
const OUTPUT: &str = "data/output/voxel-0.05_world_map_rgb_dense-01_fast.pcd";
/// 計測のために同じ処理を繰り返す回数
const REPEAT: usize = 20;

const VOXEL: f32 = 0.05;
/// voxel内の位置を65536段階の整数で足す（0.05mなら1段階は約0.0008mm）
const STEP: f32 = 65536.0;
/// 1点の要素数：x y z rgb（rgbは0x00RRGGBBのビット列をf32として持つ）
const FIELDS: usize = 4;

/// 1スロット = u64が4個（32バイト）。まとめて足すので、1点のatomic加算は3回で済む
///   0: キー+1（0は空き）
///   1: xの合計(下位32bit) | yの合計(上位32bit)
///   2: zの合計(下位32bit) | rの合計(上位32bit)
///   3: gの合計(24bit) | bの合計(24bit) | 点数(16bit)
const SLOT: usize = 4;
/// 1voxelに入れられる点数の上限。超えたらエラーにする
const MAX_COUNT: u64 = 65535;
/// 平均のとき、1スレッドが受け持つスロット数
const GROUP: usize = 8;

/// 座標 → (キー, voxelの角からの距離 [m])。範囲外とNaNは None
fn voxel_of(p: [f32; 3]) -> Option<(u64, [f32; 3])> {
    let (fx, fy, fz) = (
        (p[0] / VOXEL).floor(),
        (p[1] / VOXEL).floor(),
        (p[2] / VOXEL).floor(),
    );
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
    // mul_addは途中で丸めないので、原点から遠くても誤差が増えにくい
    let rest = [
        fx.mul_add(-VOXEL, p[0]),
        fy.mul_add(-VOXEL, p[1]),
        fz.mul_add(-VOXEL, p[2]),
    ];
    Some(((iz << 28) | (iy << 14) | ix, rest))
}

/// 角からの距離 → 0〜65536の整数（四捨五入）
fn quantize(rest: f32) -> u64 {
    (rest / VOXEL * STEP + 0.5).max(0.0).min(STEP) as u64
}

fn hash(key: u64, mask: usize) -> usize {
    (key.wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 32) as usize & mask
}

#[cuda_module]
mod kernels {
    use super::*;
    use cuda_device::atomic::AtomicOrdering::Relaxed;

    /// 1スレッド = 1点。表に登録して、位置と色を足す
    #[kernel]
    #[launch_bounds(256)]
    #[launch_contract(domain = 1, block = (256, 1, 1))]
    pub fn insert(
        pts: &[f32],
        n: u32,
        table: &[DeviceAtomicU64],
        stats: &[DeviceAtomicU32], // 0: voxelの数、1: 点数の上限を超えたか
    ) {
        let i = thread::index_1d().get();
        if i >= n as usize {
            return;
        }
        let p = i * FIELDS;
        let Some((key, rest)) = voxel_of([pts[p], pts[p + 1], pts[p + 2]]) else {
            return;
        };

        let tag = key + 1;
        let mask = table.len() / SLOT - 1;
        let mut s = hash(key, mask);
        loop {
            // 登録済みなら読むだけで分かるので、重いCASは空きのときだけ使う
            let mut old = table[s * SLOT].load(Relaxed);
            if old == 0 {
                old = match table[s * SLOT].compare_exchange(0, tag, Relaxed, Relaxed) {
                    Ok(_) => tag,
                    Err(other) => other,
                };
            }
            if old == tag {
                break;
            }
            s = (s + 1) & mask;
        }

        let rgb = pts[p + 3].to_bits() as u64;
        let (r, g, b) = ((rgb >> 16) & 0xFF, (rgb >> 8) & 0xFF, rgb & 0xFF);
        let (x, y, z) = (quantize(rest[0]), quantize(rest[1]), quantize(rest[2]));
        table[s * SLOT + 1].fetch_add(x | (y << 32), Relaxed);
        table[s * SLOT + 2].fetch_add(z | (r << 32), Relaxed);
        let old = table[s * SLOT + 3].fetch_add(g | (b << 24) | (1 << 48), Relaxed);
        if (old >> 48) == MAX_COUNT {
            stats[1].store(1, Relaxed);
        }
    }

    /// 1スレッド = GROUPスロット。使われたスロットだけ平均し、詰めて書く
    #[kernel]
    #[launch_bounds(256)]
    #[launch_contract(domain = 1, block = (256, 1, 1))]
    pub fn average(
        table: &[DeviceAtomicU64],
        stats: &[DeviceAtomicU32],
        mut out: DisjointSlice<f32>,
    ) {
        let first = thread::index_1d().get() * GROUP;
        if first >= table.len() / SLOT {
            return;
        }

        // 書き込み先をまとめて受け取り、1か所に集中するatomicを減らす
        let mut found = 0;
        let mut s = first;
        while s < first + GROUP {
            if table[s * SLOT].load(Relaxed) != 0 {
                found += 1;
            }
            s += 1;
        }
        if found == 0 {
            return;
        }
        let mut o = stats[0].fetch_add(found, Relaxed) as usize * FIELDS;

        let mut s = first;
        while s < first + GROUP {
            let tag = table[s * SLOT].load(Relaxed);
            if tag != 0 {
                let key = tag - 1;
                let xy = table[s * SLOT + 1].load(Relaxed);
                let zr = table[s * SLOT + 2].load(Relaxed);
                let gbn = table[s * SLOT + 3].load(Relaxed);
                // 上限を超えると0に戻ることがあり、0で割るとGPUが止まるため1以上にする
                let count = (gbn >> 48).max(1);

                // 重心 = voxelの角 + 角からの距離の平均
                let scale = VOXEL / STEP / count as f32;
                let center = |cell: u64, half: f32, sum: u64| {
                    (cell as f32 - half).mul_add(VOXEL, sum as f32 * scale)
                };
                let x = center(key & 0x3FFF, 8192.0, xy & 0xFFFF_FFFF);
                let y = center((key >> 14) & 0x3FFF, 8192.0, xy >> 32);
                let z = center(key >> 28, 2048.0, zr & 0xFFFF_FFFF);

                // 色は四捨五入した平均を0x00RRGGBBに戻す
                let mean = |sum: u64| ((sum + count / 2) / count) as u32;
                let rgb = (mean(zr >> 32) << 16)
                    | (mean(gbn & 0xFF_FFFF) << 8)
                    | mean((gbn >> 24) & 0xFF_FFFF);

                // SAFETY: 番号oはこのスレッド専用で、voxelの数は点の数以下なので範囲内
                unsafe {
                    *out.get_unchecked_mut(o) = x;
                    *out.get_unchecked_mut(o + 1) = y;
                    *out.get_unchecked_mut(o + 2) = z;
                    *out.get_unchecked_mut(o + 3) = f32::from_bits(rgb);
                }
                o += FIELDS;
            }
            s += 1;
        }
    }
}

type Result<T> = std::result::Result<T, Box<dyn Error>>;

/// 必要なスレッド数から、256スレッド単位の起動設定を作る
fn blocks(threads: usize) -> LaunchConfig1D {
    LaunchConfig1D::new(threads.div_ceil(256) as u32, 256, 0)
}

/// GPUのバッファを最初に1回だけ確保し、フレームごとに使い回す
struct Voxelizer {
    stream: Arc<CudaStream>,
    module: kernels::LoadedModule,
    /// 入力の点。平均の結果も同じ場所に上書きするので、出力用の確保はいらない
    pts: DeviceBuffer<f32>,
    table: DeviceBuffer<DeviceAtomicU64>,
    stats: DeviceBuffer<DeviceAtomicU32>,
}

/// 1回分の処理時間 [ms]
struct Times {
    total: f32,
    insert: f32,
    average: f32,
}

impl Voxelizer {
    /// max_points：1フレームの最大点数
    fn new(ctx: &Arc<CudaContext>, max_points: usize) -> Result<Self> {
        let stream = ctx.default_stream();
        // SAFETY: このクレートが生成したモジュールを読み込む
        let module = unsafe { kernels::load(ctx)? };
        // 表の大きさ：点数の1.25倍以上の2の累乗。必ず空きが残る
        let slots = (max_points + max_points / 4 + 1)
            .next_power_of_two()
            .max(GROUP);
        Ok(Self {
            pts: DeviceBuffer::zeroed(&stream, max_points * FIELDS)?,
            table: DeviceBuffer::<u64>::zeroed(&stream, slots * SLOT)?.wrap_elem(),
            stats: DeviceBuffer::<u32>::zeroed(&stream, 2)?.wrap_elem(),
            stream,
            module,
        })
    }

    fn run(&mut self, pts: &[f32]) -> Result<(Vec<f32>, Times)> {
        let n = pts.len() / FIELDS;
        if n == 0 || pts.len() > self.pts.len() {
            return Err(format!("点数が0か、最大数を超えています: {n}").into());
        }
        let (stream, m) = (&self.stream, &self.module);
        let mark = || stream.record_event(Some(cuda_core::sys::CUevent_flags_enum_CU_EVENT_DEFAULT));
        let start = Instant::now();

        // 1. 点を送り、表を0に戻す
        // SAFETY: ptsはバッファに収まり、下のsynchronizeまで変更も解放もされない
        let sent = unsafe {
            memcpy_htod_async(
                self.pts.cu_deviceptr(),
                pts.as_ptr(),
                size_of_val(pts),
                stream.cu_stream(),
            )
        };
        sent.and(stream.synchronize())?;
        // SAFETY: どちらも自分のバッファの全体だけを書き換える
        unsafe {
            let (table, stats) = (&self.table, &self.stats);
            memset_d8_async(table.cu_deviceptr(), 0, table.num_bytes(), stream.cu_stream())?;
            memset_d8_async(stats.cu_deviceptr(), 0, stats.num_bytes(), stream.cu_stream())?;
        }

        // 2. 登録と合計
        let insert_start = mark()?;
        let cfg = m.prepare_insert(blocks(n))?;
        m.insert(stream, &cfg, &self.pts, n as u32, &self.table, &self.stats)?;

        // 3. 平均。入力はもう使わないので、同じバッファに書く
        let average_start = mark()?;
        let cfg = m.prepare_average(blocks(self.table.len() / SLOT / GROUP))?;
        m.average(stream, &cfg, &self.table, &self.stats, &mut self.pts)?;
        let average_end = mark()?;

        // 4. voxelの数を読み、結果をその分だけ受け取る
        let mut stats = [0u32; 2];
        read(stream, self.stats.cu_deviceptr(), &mut stats)?;
        if stats[1] != 0 {
            return Err(format!("1つのvoxelに{MAX_COUNT}点を超えて入りました").into());
        }
        let mut out = vec![0.0f32; stats[0] as usize * FIELDS];
        read(stream, self.pts.cu_deviceptr(), &mut out)?;
        let total = start.elapsed().as_secs_f32() * 1e3;

        Ok((
            out,
            Times {
                total,
                insert: insert_start.elapsed_ms(&average_start)?,
                average: average_start.elapsed_ms(&average_end)?,
            },
        ))
    }
}

/// GPUのバッファの先頭から、dstの長さの分だけ読む
fn read<T: Copy>(stream: &CudaStream, src: u64, dst: &mut [T]) -> Result<()> {
    if dst.is_empty() {
        return Ok(());
    }
    // SAFETY: 呼び出し側はdst以上の大きさのバッファを渡す。完了を待ってから戻る
    let copied = unsafe {
        memcpy_dtoh_async(dst.as_mut_ptr(), src, size_of_val(dst), stream.cu_stream())
    };
    copied.and(stream.synchronize())?;
    Ok(())
}

fn median(mut v: Vec<f32>) -> f32 {
    v.sort_by(f32::total_cmp);
    v[v.len() / 2]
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
fn load_pcd(path: &str) -> Result<(Vec<f32>, Format)> {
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

fn main() -> Result<()> {
    let (pts, format) = load_pcd(INPUT)?;
    let n = pts.len() / FIELDS;

    let init_start = Instant::now();
    let ctx = CudaContext::new(0)?;
    let mut voxelizer = Voxelizer::new(&ctx, n)?;
    let init_time = init_start.elapsed();

    // 1回目は準備の時間が混ざるので、計測に含めない
    let (result, _) = voxelizer.run(&pts)?;
    let mut times = Vec::with_capacity(REPEAT);
    for _ in 0..REPEAT {
        times.push(voxelizer.run(&pts)?.1);
    }

    save_pcd(OUTPUT, &result, format)?;
    println!("{n}点 → {}点: {OUTPUT}", result.len() / FIELDS);
    println!("GPU初期化: {:.3} ms", init_time.as_secs_f64() * 1e3);
    println!(
        "処理時間（転送を含む、{REPEAT}回の中央値）: {:.3} ms",
        median(times.iter().map(|t| t.total).collect())
    );
    println!("    insert:  {:.3} ms", median(times.iter().map(|t| t.insert).collect()));
    println!("    average: {:.3} ms", median(times.iter().map(|t| t.average).collect()));
    Ok(())
}