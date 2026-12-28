use super::exposure::Exposure;
use eframe::{egui, egui_wgpu, wgpu};
use std::cell::RefCell;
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
        let mut command = Command::new("ffmpeg");
        command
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
            .arg(&temporary);
        // Pieces of equal length beside the film. A run cut short leaves all but its last three seconds.
        if let Ok(length) = std::env::var("MOLLA_PIECES") {
            command
                .args(["-an", "-c:v", "libx264", "-preset", "medium", "-crf", "17"])
                .args(["-pix_fmt", "yuv420p", "-threads", "4", "-vf"])
                .arg("scale=out_color_matrix=bt709:out_range=tv")
                .arg("-force_key_frames")
                .arg("expr:gte(t,n_forced)")
                .args([
                    "-segment_format_options",
                    "movflags=+frag_keyframe+empty_moov:flush_packets=1",
                ])
                .args(["-f", "segment", "-reset_timestamps", "1"])
                .args(["-segment_time_delta", "0.05", "-segment_time"])
                .arg(&length)
                .arg(destination.with_extension("%02d.mp4"));
        }
        let mut encoder = command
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
    /// The last picture handed to the card.
    latest: Option<wgpu::SubmissionIndex>,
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
        let sampled = attachment | wgpu::TextureUsages::TEXTURE_BINDING;
        let target = texture(1, format, 1, sampled | wgpu::TextureUsages::COPY_SRC);
        let exposure = Exposure::new(&state.device, target.size(), format);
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
            exposure,
            latest: None,
            frames: 0,
        })
    }

    /// Render a video frame of a single picture.
    pub fn frame(&mut self, draw: impl FnMut(&mut egui::Ui), still: Option<&Path>) -> Result<()> {
        self.expose(draw, still, Some(0.0), &Default::default())
    }

    /// Render one picture; all pictures up to one with `last` are averaged to one video frame,
    /// in which the frame before keeps that weight, but not in the `sharp` areas that `draw` notes.
    pub fn expose(
        &mut self,
        draw: impl FnMut(&mut egui::Ui),
        still: Option<&Path>,
        last: Option<f64>,
        sharp: &RefCell<Vec<egui::Rect>>,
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
        buffers.push(commands.finish());
        let submission = queue.submit(buffers);
        for id in &output.textures_delta.free {
            renderer.free_texture(id);
        }
        drop(renderer);
        self.exposure
            .expose(device, queue, &target, last, &sharp.borrow());
        // One picture is drawn while the next one is made, not more.
        if let Some(before) = self.latest.replace(submission) {
            device.poll(wgpu::PollType::Wait {
                submission_index: Some(before),
                timeout: Some(std::time::Duration::from_secs(30)),
            })?;
        }
        if last.is_none() {
            return Ok(());
        }
        let buffer = (self.frames % 2) as usize;
        let mut commands = device.create_command_encoder(&Default::default());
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
        let submission = queue.submit([commands.finish()]);
        let (tx, mapped) = std::sync::mpsc::sync_channel(1);
        self.readback[buffer]
            .slice(..)
            .map_async(wgpu::MapMode::Read, move |r| {
                let _ = tx.send(r);
            });
        let previous = self.pending.replace(Pending {
            buffer,
            submission,
            mapped,
            still: still.map(Path::to_path_buf),
        });
        if let Some(previous) = previous {
            self.deliver(previous)?;
        }
        self.frames += 1;
        Ok(())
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
        let dir = std::env::temp_dir().join(format!("molla-exposure-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let still = |i: usize| dir.join(format!("{i}.png"));
        let mut capture = Capture::stills().unwrap();
        let text = egui::Rect::from_min_size(egui::pos2(200.0, 100.0), egui::vec2(30.0, 10.0));
        // Grey values of the pictures of each frame and the weight of the frame before. Half of
        // the light of white is the sRGB value 188, a quarter of it 137.
        let frames: [(&[u8], f64, u8); 5] = [
            (&[200], 0.0, 200),
            (&[0, 255], 0.0, 188),
            (&[0], 1.0, 137),
            (&[255], 1.0, 188),
            (&[255, 0, 0], 0.5, 197),
        ];
        for (i, (pictures, weight, _)) in frames.iter().enumerate() {
            let sharp = RefCell::new(if i == 3 { vec![text] } else { Vec::new() });
            for (k, grey) in pictures.iter().enumerate() {
                let fill = |ui: &mut egui::Ui| {
                    let all = ui.max_rect().expand(50.0);
                    let painter = ui.ctx().layer_painter(egui::LayerId::background());
                    painter.rect_filled(all, 0.0, egui::Color32::from_gray(*grey));
                };
                let last = (k + 1 == pictures.len()).then_some(*weight);
                capture.expose(fill, Some(&still(i)), last, &sharp).unwrap();
            }
        }
        capture.finish().unwrap();
        for (i, (_, _, expected)) in frames.iter().enumerate() {
            let image = image::open(still(i)).unwrap().to_rgba8();
            assert_eq!(image.get_pixel(5, 5)[0], *expected, "frame {i}");
            if i == 3 {
                let white = image.pixels().filter(|p| p[0] == 255).count();
                assert_eq!((white, image.get_pixel(205, 105)[0]), (300, 255));
            }
        }
        std::fs::remove_dir_all(&dir).unwrap();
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
