use eframe::{egui, egui_wgpu, wgpu};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::mpsc::{Receiver, SyncSender};

pub type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;
pub const WIDTH: u32 = 1920;
pub const HEIGHT: u32 = 1080;
pub const FPS: u32 = 30;

/// Rendered pixels per movie pixel along each axis, filtered down after the frame resolves.
const SUPERSAMPLE: u32 = 2;
/// Shader that averages the supersampled picture down to the video size.
pub(super) const DOWNSAMPLE: &str = include_str!("downsample.wgsl");

/// A submitted frame whose pixels are still being copied into `readback[buffer]`.
struct Pending {
    buffer: usize,
    submission: wgpu::SubmissionIndex,
    mapped: Receiver<std::result::Result<(), wgpu::BufferAsyncError>>,
    still: Option<PathBuf>,
    /// The picture completes its video frame, in which the last one keeps this weight.
    last: Option<f64>,
    /// Where the last video frame does not show through.
    sharp: Vec<egui::Rect>,
}

/// Mean light of the pictures that make one video frame.
struct Exposure {
    /// Light of every pixel value, and the pixel value of every light.
    light: [u32; 256],
    value: Vec<u8>,
    sum: Vec<u32>,
    count: u32,
    /// Light of the last video frame.
    before: Vec<u16>,
}

impl Exposure {
    fn new() -> Self {
        let light: [u32; 256] = std::array::from_fn(|i| {
            let v = i as f64 / 255.0;
            let linear = if v <= 0.04045 {
                v / 12.92
            } else {
                ((v + 0.055) / 1.055).powf(2.4)
            };
            (65535.0 * linear).round() as u32
        });
        let value = (0..=65535)
            .map(|l| {
                let next = light.partition_point(|&x| x <= l).clamp(1, 255);
                let (a, b) = (light[next - 1], light[next]);
                (if l.abs_diff(a) <= l.abs_diff(b) {
                    next - 1
                } else {
                    next
                }) as u8
            })
            .collect();
        Self {
            light,
            value,
            sum: Vec::new(),
            count: 0,
            before: Vec::new(),
        }
    }

    /// Add a picture. The last one of a video frame, which comes with the weight of the frame
    /// before, returns the mean of all. That frame does not show through where the texts are.
    fn add(
        &mut self,
        picture: Vec<u8>,
        last: Option<f64>,
        sharp: &[egui::Rect],
    ) -> Option<Vec<u8>> {
        if self.count == 0 && last == Some(0.0) {
            self.before.clear();
            return Some(picture);
        }
        self.sum.resize(picture.len(), 0);
        for (sum, v) in self.sum.iter_mut().zip(&picture) {
            *sum += self.light[usize::from(*v)];
        }
        self.count += 1;
        let weight = last? as f32;
        let n = self.count;
        let new: Vec<u16> = self
            .sum
            .iter()
            .map(|sum| ((sum + n / 2) / n) as u16)
            .collect();
        self.sum.fill(0);
        self.count = 0;
        let mut out: Vec<u8> = if weight > 0.0 && self.before.len() == new.len() {
            let blend = |(new, old): (&u16, &u16)| {
                let light = (f32::from(*new) + weight * f32::from(*old)) / (1.0 + weight);
                self.value[light.round() as usize]
            };
            new.iter().zip(&self.before).map(blend).collect()
        } else {
            new.iter()
                .map(|light| self.value[usize::from(*light)])
                .collect()
        };
        let end = |v: f32, most: u32| v.clamp(0.0, most as f32).round() as usize;
        for area in sharp {
            let [left, right] = [area.left(), area.right()].map(|x| end(x, WIDTH));
            for y in end(area.top(), HEIGHT)..end(area.bottom(), HEIGHT) {
                let row = y * WIDTH as usize;
                for i in 4 * (row + left)..4 * (row + right) {
                    out[i] = self.value[usize::from(new[i])];
                }
            }
        }
        self.before = new;
        Some(out)
    }
}

/// Thread feeding raw frames to the encoder while the next frame renders.
struct Writer {
    frames: SyncSender<Vec<u8>>,
    thread: std::thread::JoinHandle<std::io::Result<()>>,
}

/// The H.264 file being encoded; dropped unfinished, it leaves nothing behind.
struct Movie {
    writer: Option<Writer>,
    encoder: Child,
    temporary: PathBuf,
    destination: PathBuf,
    finished: bool,
}

impl Movie {
    fn new(destination: &Path, title: &str) -> Result<Self> {
        let temporary = destination.with_extension(format!("{}.partial.mp4", std::process::id()));
        let log = std::fs::File::create(destination.with_extension("ffmpeg.log"))?;
        let mut encoder = Command::new("ffmpeg")
            .args([
                "-hide_banner",
                "-nostdin",
                "-n",
                "-f",
                "rawvideo",
                "-pixel_format",
                "rgba",
                "-video_size",
                "1920x1080",
                "-framerate",
                "30",
                "-i",
                "pipe:0",
                "-an",
                "-c:v",
                "libx264",
                "-preset",
                "slow",
                "-crf",
                "17",
                "-pix_fmt",
                "yuv420p",
                "-threads",
                "8",
                "-vf",
                "scale=out_color_matrix=bt709:out_range=tv",
                "-movflags",
                "+faststart",
                "-color_primaries",
                "bt709",
                "-color_trc",
                "bt709",
                "-colorspace",
                "bt709",
                "-color_range",
                "tv",
            ])
            .arg("-metadata")
            .arg(format!("title={title}"))
            .arg(&temporary)
            .stdin(Stdio::piped())
            .stdout(Stdio::null())
            .stderr(Stdio::from(log))
            .spawn()?;
        let mut input = encoder.stdin.take().ok_or("video encoder has no input")?;
        let (frames, queue) = std::sync::mpsc::sync_channel::<Vec<u8>>(2);
        let thread = std::thread::spawn(move || {
            for frame in queue {
                input.write_all(&frame)?;
            }
            Ok(())
        });
        Ok(Self {
            writer: Some(Writer { frames, thread }),
            encoder,
            temporary,
            destination: destination.into(),
            finished: false,
        })
    }

    fn finish(mut self, frames: u64) -> Result<()> {
        if let Some(writer) = self.writer.take() {
            drop(writer.frames);
            writer
                .thread
                .join()
                .map_err(|_| "video writer panicked")??;
        }
        let status = self.encoder.wait()?;
        if !status.success() || frames == 0 {
            return Err(format!("video encoder failed: {status}").into());
        }
        std::fs::hard_link(&self.temporary, &self.destination)?;
        std::fs::remove_file(&self.temporary)?;
        self.finished = true;
        eprintln!(
            "VIDEO {}: {} frames, {:.3} seconds, 1920x1080 at 30 fps",
            self.destination.display(),
            frames,
            frames as f64 / FPS as f64
        );
        Ok(())
    }
}

impl Drop for Movie {
    fn drop(&mut self) {
        if !self.finished {
            self.writer.take();
            let _ = self.encoder.kill();
            let _ = self.encoder.wait();
            let _ = std::fs::remove_file(&self.temporary);
        }
    }
}

/// Fullscreen pass filtering the supersampled frame down to the movie size.
struct Downsample {
    pipeline: wgpu::RenderPipeline,
    bindings: wgpu::BindGroup,
}

impl Downsample {
    fn new(device: &wgpu::Device, source: &wgpu::TextureView, format: wgpu::TextureFormat) -> Self {
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("frame downsample"),
            source: wgpu::ShaderSource::Wgsl(DOWNSAMPLE.into()),
        });
        let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("frame downsample"),
            layout: None,
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vertex"),
                compilation_options: Default::default(),
                buffers: &[],
            },
            primitive: Default::default(),
            depth_stencil: None,
            multisample: Default::default(),
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("fragment"),
                compilation_options: Default::default(),
                targets: &[Some(format.into())],
            }),
            multiview_mask: None,
            cache: None,
        });
        let bindings = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("supersampled frame"),
            layout: &pipeline.get_bind_group_layout(0),
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: wgpu::BindingResource::TextureView(source),
            }],
        });
        Self { pipeline, bindings }
    }

    fn draw(&self, commands: &mut wgpu::CommandEncoder, target: &wgpu::TextureView) {
        let mut pass = commands.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("frame downsample"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: target,
                resolve_target: None,
                depth_slice: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                    store: wgpu::StoreOp::Store,
                },
            })],
            ..Default::default()
        });
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(0, &self.bindings, &[]);
        pass.draw(0..3, 0..1);
    }
}

pub struct Capture {
    pub ctx: egui::Context,
    state: egui_wgpu::RenderState,
    target: wgpu::Texture,
    /// Supersampled frame the multisampled one resolves into.
    resolved: wgpu::TextureView,
    downsample: Downsample,
    msaa: wgpu::TextureView,
    depth: wgpu::TextureView,
    readback: [wgpu::Buffer; 2],
    pending: Option<Pending>,
    movie: Option<Movie>,
    exposure: Exposure,
    /// Pictures rendered, of which one or several make a video frame.
    pictures: u64,
    pub frames: u64,
}

impl Capture {
    #[allow(dead_code)]
    pub fn new(destination: &Path) -> Result<Self> {
        Self::new_with_title(destination, "Molla | Wood remembers")
    }

    pub fn new_with_title(destination: &Path, title: &str) -> Result<Self> {
        if destination.exists() {
            return Err(format!("output already exists: {}", destination.display()).into());
        }
        if let Some(parent) = destination.parent().filter(|p| !p.as_os_str().is_empty()) {
            std::fs::create_dir_all(parent)?;
        }
        let mut capture = Self::stills()?;
        capture.movie = Some(Movie::new(destination, title)?);
        Ok(capture)
    }

    /// Renderer without a movie: frames go only to the still paths given to [`Self::frame`].
    pub fn stills() -> Result<Self> {
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor {
            backends: wgpu::Backends::VULKAN,
            flags: wgpu::InstanceFlags::default(),
            backend_options: Default::default(),
            memory_budget_thresholds: Default::default(),
            display: None,
        });
        let state = pollster::block_on(egui_wgpu::RenderState::create(
            &Default::default(),
            &instance,
            None,
            egui_wgpu::RendererOptions {
                msaa_samples: 4,
                depth_stencil_format: Some(wgpu::TextureFormat::Depth24Plus),
                ..Default::default()
            },
        ))?;
        eprintln!("Video renderer: {:?}", state.adapter.get_info());
        crate::render::studio::initialize(&state);
        let large = SUPERSAMPLE;
        let texture = |scale, format, samples, usage| {
            state.device.create_texture(&wgpu::TextureDescriptor {
                label: Some("showcase framebuffer"),
                size: wgpu::Extent3d {
                    width: WIDTH * scale,
                    height: HEIGHT * scale,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: samples,
                dimension: wgpu::TextureDimension::D2,
                format,
                usage,
                view_formats: &[],
            })
        };
        let attachment = wgpu::TextureUsages::RENDER_ATTACHMENT;
        let format = state.target_format;
        let target = texture(1, format, 1, attachment | wgpu::TextureUsages::COPY_SRC);
        let sampled = attachment | wgpu::TextureUsages::TEXTURE_BINDING;
        let resolved = texture(large, format, 1, sampled).create_view(&Default::default());
        let downsample = Downsample::new(&state.device, &resolved, format);
        let msaa = texture(large, format, 4, attachment).create_view(&Default::default());
        let depth = texture(large, wgpu::TextureFormat::Depth24Plus, 4, attachment)
            .create_view(&Default::default());
        let readback = [0, 1].map(|_| {
            state.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("showcase readback"),
                size: u64::from(WIDTH * HEIGHT * 4),
                usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
                mapped_at_creation: false,
            })
        });
        let ctx = egui::Context::default();
        ctx.set_visuals(egui::Visuals::dark());
        Ok(Self {
            ctx,
            state,
            target,
            resolved,
            downsample,
            msaa,
            depth,
            readback,
            pending: None,
            movie: None,
            exposure: Exposure::new(),
            pictures: 0,
            frames: 0,
        })
    }

    /// Render a video frame of a single picture.
    pub fn frame(&mut self, draw: impl FnMut(&mut egui::Ui), still: Option<&Path>) -> Result<()> {
        self.expose(draw, still, Some(0.0))
    }

    /// Render one picture; all pictures up to one with `last` are averaged to one video frame,
    /// in which the frame before keeps that weight.
    pub fn expose(
        &mut self,
        draw: impl FnMut(&mut egui::Ui),
        still: Option<&Path>,
        last: Option<f64>,
    ) -> Result<()> {
        let mut input = egui::RawInput {
            screen_rect: Some(egui::Rect::from_min_size(
                egui::Pos2::ZERO,
                egui::vec2(WIDTH as f32, HEIGHT as f32),
            )),
            time: Some(self.frames as f64 / FPS as f64),
            predicted_dt: 1.0 / FPS as f32,
            ..Default::default()
        };
        input
            .viewports
            .entry(egui::ViewportId::ROOT)
            .or_default()
            .native_pixels_per_point = Some(SUPERSAMPLE as f32);
        let output = self.ctx.run_ui(input, draw);
        let jobs = self.ctx.tessellate(output.shapes, output.pixels_per_point);
        let screen = egui_wgpu::ScreenDescriptor {
            size_in_pixels: [WIDTH * SUPERSAMPLE, HEIGHT * SUPERSAMPLE],
            pixels_per_point: output.pixels_per_point,
        };
        let device = &self.state.device;
        let queue = &self.state.queue;
        let mut renderer = self.state.renderer.write();
        for (id, delta) in &output.textures_delta.set {
            renderer.update_texture(device, queue, *id, delta);
        }
        let mut commands = device.create_command_encoder(&Default::default());
        let mut buffers = renderer.update_buffers(device, queue, &mut commands, &jobs, &screen);
        {
            let mut pass = commands
                .begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("showcase render"),
                    color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                        view: &self.msaa,
                        resolve_target: Some(&self.resolved),
                        depth_slice: None,
                        ops: wgpu::Operations {
                            load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                            store: wgpu::StoreOp::Store,
                        },
                    })],
                    depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                        view: &self.depth,
                        depth_ops: Some(wgpu::Operations {
                            load: wgpu::LoadOp::Clear(1.0),
                            store: wgpu::StoreOp::Store,
                        }),
                        stencil_ops: None,
                    }),
                    ..Default::default()
                })
                .forget_lifetime();
            renderer.render(&mut pass, &jobs, &screen);
        }
        let target = self.target.create_view(&Default::default());
        self.downsample.draw(&mut commands, &target);
        let buffer = (self.pictures % 2) as usize;
        commands.copy_texture_to_buffer(
            self.target.as_image_copy(),
            wgpu::TexelCopyBufferInfo {
                buffer: &self.readback[buffer],
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(WIDTH * 4),
                    rows_per_image: Some(HEIGHT),
                },
            },
            self.target.size(),
        );
        buffers.push(commands.finish());
        let submission = queue.submit(buffers);
        let (tx, mapped) = std::sync::mpsc::sync_channel(1);
        self.readback[buffer]
            .slice(..)
            .map_async(wgpu::MapMode::Read, move |r| {
                let _ = tx.send(r);
            });
        for id in &output.textures_delta.free {
            renderer.free_texture(id);
        }
        drop(renderer);
        let previous = self.pending.replace(Pending {
            buffer,
            submission,
            mapped,
            still: still.map(Path::to_path_buf),
            last,
            sharp: Vec::new(),
        });
        if let Some(previous) = previous {
            self.deliver(previous)?;
        }
        self.pictures += 1;
        self.frames += u64::from(last.is_some());
        Ok(())
    }

    /// Texts of the picture just rendered: the last video frame does not show through there.
    pub fn keep_sharp(&mut self, areas: Vec<egui::Rect>) {
        if let Some(pending) = &mut self.pending {
            pending.sharp = areas;
        }
    }

    /// Wait for one submitted frame, hand its pixels to the encoder and save its still.
    fn deliver(&mut self, frame: Pending) -> Result<()> {
        self.state.device.poll(wgpu::PollType::Wait {
            submission_index: Some(frame.submission),
            timeout: Some(std::time::Duration::from_secs(30)),
        })?;
        frame
            .mapped
            .recv_timeout(std::time::Duration::from_secs(30))??;
        let buffer = &self.readback[frame.buffer];
        let rgba = buffer.slice(..).get_mapped_range().to_vec();
        buffer.unmap();
        let Some(rgba) = self.exposure.add(rgba, frame.last, &frame.sharp) else {
            return Ok(());
        };
        if let Some(path) = &frame.still {
            image::save_buffer(path, &rgba, WIDTH, HEIGHT, image::ColorType::Rgba8)?;
        }
        if let Some(movie) = &self.movie {
            movie
                .writer
                .as_ref()
                .ok_or("closed video encoder")?
                .frames
                .send(rgba)
                .map_err(|_| "video encoder input closed")?;
        }
        Ok(())
    }

    pub fn finish(mut self) -> Result<()> {
        if let Some(last) = self.pending.take() {
            self.deliver(last)?;
        }
        match self.movie.take() {
            Some(movie) => movie.finish(self.frames),
            None => Ok(()),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fixed_1080p_rows_satisfy_wgpu_copy_alignment() {
        assert_eq!((WIDTH, HEIGHT, FPS), (1920, 1080, 30));
        assert_eq!((WIDTH * 4) % wgpu::COPY_BYTES_PER_ROW_ALIGNMENT, 0);
    }

    #[test]
    fn exposure_averages_light_and_keeps_single_pictures() {
        let mut exposure = Exposure::new();
        let ramp: Vec<u8> = (0..=255).collect();
        assert_eq!(
            exposure.add(ramp.clone(), Some(0.0), &[]),
            Some(ramp.clone())
        );
        assert_eq!(exposure.add(ramp.clone(), None, &[]), None);
        assert_eq!(exposure.add(ramp.clone(), Some(0.0), &[]), Some(ramp));
        assert_eq!(exposure.add(vec![0, 255], None, &[]), None);
        // Half of the light of white is the sRGB value 188.
        assert_eq!(
            exposure.add(vec![255, 255], Some(0.0), &[]),
            Some(vec![188, 255])
        );
        // Frames that alternate come out even once each keeps the one before.
        assert_eq!(
            exposure.add(vec![0, 0], Some(1.0), &[]),
            Some(vec![137, 188])
        );
        for picture in [255, 0, 255] {
            assert_eq!(
                exposure.add(vec![picture; 2], Some(1.0), &[]),
                Some(vec![188; 2])
            );
        }
        // A text is taken from the new frame alone.
        let mut exposure = Exposure::new();
        let size = (4 * WIDTH * HEIGHT) as usize;
        let text = egui::Rect::from_min_size(egui::pos2(2.0, 1.0), egui::vec2(3.0, 1.0));
        exposure.add(vec![0; size], Some(1.0), &[]);
        let out = exposure.add(vec![255; size], Some(1.0), &[text]).unwrap();
        let row = 4 * WIDTH as usize;
        assert_eq!(out.iter().filter(|v| **v == 255).count(), 12);
        assert!(out[row + 8..row + 20].iter().all(|v| *v == 255));
    }

    #[test]
    fn existing_movie_is_rejected_without_overwriting() {
        let path =
            std::env::temp_dir().join(format!("molla-preserve-movie-{}.mp4", std::process::id()));
        let mut file = std::fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&path)
            .unwrap();
        file.write_all(b"existing movie").unwrap();
        assert!(Capture::new(&path).is_err());
        assert_eq!(std::fs::read(&path).unwrap(), b"existing movie");
        std::fs::remove_file(path).unwrap();
    }
}
