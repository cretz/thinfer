//! Native renders to images: a headless device and frame readback.

use crate::{Camera, Character, Renderer, Shaders};

impl Renderer {
    /// A renderer on its own headless device (the high-performance adapter).
    pub async fn headless(shaders: &Shaders) -> Result<Renderer, String> {
        let instance = wgpu::Instance::default();
        let adapter = instance
            .request_adapter(&wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::HighPerformance,
                ..Default::default()
            })
            .await
            .map_err(|e| format!("render adapter: {e}"))?;
        let (device, queue) = adapter
            .request_device(&wgpu::DeviceDescriptor {
                label: Some("thinfer-render offscreen"),
                required_limits: wgpu::Limits {
                    max_texture_dimension_2d: 8192,
                    ..Default::default()
                },
                ..Default::default()
            })
            .await
            .map_err(|e| format!("render device: {e}"))?;
        Ok(Renderer::new(device, queue, shaders))
    }

    /// `samples` accumulated frames of `ch` from `cam`, read back as sRGB.
    pub fn capture(
        &mut self,
        ch: &Character,
        cam: &Camera,
        size: (u32, u32),
        samples: u32,
    ) -> image::RgbaImage {
        let format = wgpu::TextureFormat::Rgba8UnormSrgb;
        let tex = self.device().create_texture(&wgpu::TextureDescriptor {
            label: Some("capture"),
            size: wgpu::Extent3d {
                width: size.0,
                height: size.1,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        let view = tex.create_view(&Default::default());
        self.reset_accumulation();
        for _ in 0..samples {
            self.render(ch, cam, &view, format, size);
            // Bound the queue (no TDR from a long chain of heavy submits).
            let _ = self.device().poll(wgpu::PollType::wait_indefinitely());
        }
        let row = (size.0 * 4).div_ceil(256) * 256;
        let buf = self.device().create_buffer(&wgpu::BufferDescriptor {
            label: Some("capture readback"),
            size: (row * size.1) as u64,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let mut enc = self.device().create_command_encoder(&Default::default());
        enc.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo {
                texture: &tex,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::TexelCopyBufferInfo {
                buffer: &buf,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(row),
                    rows_per_image: Some(size.1),
                },
            },
            wgpu::Extent3d {
                width: size.0,
                height: size.1,
                depth_or_array_layers: 1,
            },
        );
        self.queue().submit([enc.finish()]);
        buf.slice(..).map_async(wgpu::MapMode::Read, |_| {});
        let _ = self.device().poll(wgpu::PollType::wait_indefinitely());
        let data = buf.slice(..).get_mapped_range();
        let mut img = image::RgbaImage::new(size.0, size.1);
        for y in 0..size.1 {
            let s = (y * row) as usize;
            img.as_mut()[(y * size.0 * 4) as usize..((y + 1) * size.0 * 4) as usize]
                .copy_from_slice(&data[s..s + (size.0 * 4) as usize]);
        }
        img
    }
}
