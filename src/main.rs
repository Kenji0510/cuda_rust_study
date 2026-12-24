use cuda_core::{CudaContext, DeviceBuffer, LaunchConfig1D};
use cuda_host::cuda_module;
use cuda_device::{DisjointSlice, kernel, launch_bounds, launch_contract, thread};


#[cuda_module]
mod kernels {
    use super::*;

    #[kernel]
    #[launch_bounds(256)]
    #[launch_contract(domain = 1, block = (256, 1, 1))]
    pub fn plane_dist(pts: &[f32], pl: &[f32], mut out: DisjointSlice<f32>) {
        let idx = thread::index_1d();
        let i = idx.get() * 3;
        if let Some(o) = out.get_mut(idx) {
            *o = pl[0] * pts[i] + pl[1] * pts[i + 1] + pl[2] * pts[i + 2] + pl[3];
        }
    }
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    const N: usize = 1024 * 1024 * 512;
    let ctx = CudaContext::new(0)?;
    let stream = ctx.default_stream();

    let pts = DeviceBuffer::from_host(&stream, &vec![1.0f32; N * 3])?;
    let pl = DeviceBuffer::from_host(&stream, &vec![0.0f32, 0.0, 1.0, -0.5])?;
    let mut out = DeviceBuffer::<f32>::zeroed(&stream, N)?;

    let m = unsafe {
        kernels::load(&ctx)?
    };
    let cfg = m.prepare_plane_dist(LaunchConfig1D::new(4, 256, 0))?;

    let start = ctx.new_event()?;
    let end = ctx.new_event()?;
    start.record(&stream)?;
    m.plane_dist(&stream, &cfg, &pts, &pl, &mut out)?;
    end.record(&stream)?;
    end.synchronize()?;
    let elapsed_ms = start.elapsed_time(&end)?;
    println!("plane_dist: {elapsed_ms:.6} ms");

    println!("{:?}", &out.to_host_vec(&stream)?[..4]);
    Ok(())
}
