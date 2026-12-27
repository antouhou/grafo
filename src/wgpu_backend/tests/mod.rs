#[cfg(feature = "performance_measurement")]
use wgpu::Features;
use wgpu::{
    Adapter, BackendOptions, Backends, Device, DeviceDescriptor, Instance, InstanceDescriptor,
    NoopBackendOptions, Queue, RequestAdapterOptions,
};

mod context;
mod msaa;
mod pipeline_compilation;
mod render_target;

fn noop_instance_descriptor() -> InstanceDescriptor {
    InstanceDescriptor {
        backends: Backends::NOOP,
        backend_options: BackendOptions {
            noop: NoopBackendOptions::enabled(),
            ..Default::default()
        },
        ..InstanceDescriptor::new_without_display_handle()
    }
}

fn noop_instance() -> Instance {
    Instance::new(noop_instance_descriptor())
}

fn device_descriptor() -> DeviceDescriptor<'static> {
    DeviceDescriptor {
        #[cfg(feature = "performance_measurement")]
        required_features: Features::TIMESTAMP_QUERY | Features::DEPTH32FLOAT_STENCIL8,
        ..Default::default()
    }
}

fn noop_device(descriptor: &DeviceDescriptor<'_>) -> (Instance, Adapter, Device, Queue) {
    let instance = noop_instance();
    let adapter =
        pollster::block_on(instance.request_adapter(&RequestAdapterOptions::default())).unwrap();
    let (device, queue) = pollster::block_on(adapter.request_device(descriptor)).unwrap();
    (instance, adapter, device, queue)
}
