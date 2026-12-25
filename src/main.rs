use cuda_core::{CudaContext, DeviceBuffer, LaunchConfig, LaunchConfig1D};
use cuda_device::{
    DisjointSlice, atomic::DeviceAtomicU32, kernel, launch_bounds, launch_contract, thread,
};
use cuda_host::cuda_module;

#[cuda_module]
mod kernels {
    use cuda_device::{atomic::{AtomicOrdering, DeviceAtomicU32}, gpu_printf};

    use super::*;

    #[kernel]
    pub fn count_voxels(ids: &[u32], counts: &[DeviceAtomicU32]) {
        let i = thread::index_1d().get();
        if let Some(&id) = ids.get(i) {
            if let Some(c) = counts.get(id as usize) {
                c.fetch_add(1, AtomicOrdering::Relaxed);
            }
        }
        if i < 10 {
            gpu_printf!("i={}\n", i as i32);
        }
    }
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    const N: usize = 1024;
    const V: usize = 4;

    let ctx = CudaContext::new(0)?;
    let stream = ctx.default_stream();
    let module = kernels::load(&ctx)?;

    let ids: Vec<u32> = (0..N).map(|i| (i % V) as u32).collect();
    let ids = DeviceBuffer::from_host(&stream, &ids)?;

    let counts = DeviceBuffer::<u32>::zeroed(&stream, V)?.wrap_elem::<DeviceAtomicU32>();

    unsafe {
        module.count_voxels(
            &stream,
            LaunchConfig::for_num_elems(N as u32),
            &ids,
            &counts,
        )
    }?;

    let counts = counts.peel_elem::<u32>();
    println!("{:?}", counts.to_host_vec(&stream)?);

    Ok(())
}
