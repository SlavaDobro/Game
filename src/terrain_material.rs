//! Photographic terrain material: CC0 texture sets from Poly Haven blended in a shader.
//!
//! Layers (array index): 0 grass, 1 earth, 2 rock, 3 sand, 4 snow. Each layer has an albedo,
//! a normal map (OpenGL convention) and an AO/roughness/metal map, packed into three texture
//! arrays with a full mip chain built at startup (JPEGs carry no mips, and without them distant
//! ground shimmers).
//!
//! Blend weights: sand, earth and river bed come from vertex colors written by the terrain mesh
//! (see `terrain::build_chunk_mesh`); rock and snow are decided in the shader from slope and
//! altitude.

use bevy::{
    asset::RenderAssetUsages,
    image::{ImageAddressMode, ImageFilterMode, ImageSampler, ImageSamplerDescriptor},
    pbr::{ExtendedMaterial, MaterialExtension},
    prelude::*,
    render::render_resource::{
        AsBindGroup, Extent3d, TextureDimension, TextureFormat, TextureViewDescriptor, TextureViewDimension,
    },
    shader::ShaderRef,
};
use image::imageops::FilterType;

use crate::terrain::assets_dir;

pub type TerrainMaterial = ExtendedMaterial<StandardMaterial, TerrainExtension>;

#[derive(Asset, AsBindGroup, TypePath, Debug, Clone)]
pub struct TerrainExtension {
    #[texture(100, dimension = "2d_array")]
    #[sampler(101)]
    pub albedo: Handle<Image>,
    #[texture(102, dimension = "2d_array")]
    #[sampler(103)]
    pub normal: Handle<Image>,
    #[texture(104, dimension = "2d_array")]
    #[sampler(105)]
    pub arm: Handle<Image>,
}

impl MaterialExtension for TerrainExtension {
    fn fragment_shader() -> ShaderRef {
        "shaders/terrain.wesl".into()
    }
}

/// Texture sets in layer order, folders under assets/textures/.
const LAYERS: [&str; 5] = ["leafy_grass", "dirt_floor", "aerial_rocks_02", "coast_sand_01", "snow_02"];

/// Loads the layer textures and returns the terrain material.
pub fn create(images: &mut Assets<Image>, materials: &mut Assets<TerrainMaterial>) -> Handle<TerrainMaterial> {
    let started = std::time::Instant::now();
    // Albedo carries most of what the eye sees, so it keeps the full 2K; normals and
    // AO/roughness are fine at 1K and that saves video memory.
    let (albedo, normal, arm) = std::thread::scope(|s| {
        let a = s.spawn(|| build_array("diff", 2048, true));
        let n = s.spawn(|| build_array("nor_gl", 1024, false));
        let r = s.spawn(|| build_array("arm", 1024, false));
        (a.join().unwrap(), n.join().unwrap(), r.join().unwrap())
    });
    info!("terrain textures: {} ms", started.elapsed().as_millis());
    materials.add(TerrainMaterial {
        base: StandardMaterial {
            base_color: Color::WHITE,
            perceptual_roughness: 0.9,
            reflectance: 0.35,
            ..default()
        },
        extension: TerrainExtension {
            albedo: images.add(albedo),
            normal: images.add(normal),
            arm: images.add(arm),
        },
    })
}

/// One texture array: every layer's `map` resized to `size`, with mips down to 1×1.
fn build_array(map: &str, size: u32, srgb: bool) -> Image {
    build_texture(&LAYERS, map, size, srgb, true)
}

/// A single repeating texture with mips, e.g. `texture("asphalt_02", "diff", 1024, true)`.
pub fn texture(set: &str, map: &str, size: u32, srgb: bool) -> Image {
    build_texture(&[set], map, size, srgb, false)
}

/// Texture from assets/textures/<set>/<map>.jpg for each set (one array layer per set),
/// resized to `size` with a full mip chain and a repeating anisotropic sampler.
fn build_texture(sets: &[&str], map: &str, size: u32, srgb: bool, array: bool) -> Image {
    let mips = size.ilog2() + 1;
    let mut data = Vec::new();
    // Layer-major order: layer 0 mip 0..n, then layer 1, ...
    for layer in sets {
        let path = assets_dir().join("textures").join(layer).join(format!("{map}.jpg"));
        let img = image::open(&path)
            .unwrap_or_else(|e| panic!("Cannot load {}: {e}", path.display()))
            .to_rgba8();
        let mut level = if img.width() == size && img.height() == size {
            img
        } else {
            image::imageops::resize(&img, size, size, FilterType::Triangle)
        };
        for mip in 0..mips {
            if mip > 0 {
                let s = (size >> mip).max(1);
                level = image::imageops::resize(&level, s, s, FilterType::Triangle);
            }
            data.extend_from_slice(level.as_raw());
        }
    }

    let format = if srgb { TextureFormat::Rgba8UnormSrgb } else { TextureFormat::Rgba8Unorm };
    let mut image = Image::new_uninit(
        Extent3d { width: size, height: size, depth_or_array_layers: sets.len() as u32 },
        TextureDimension::D2,
        format,
        RenderAssetUsages::RENDER_WORLD,
    );
    image.data = Some(data);
    image.texture_descriptor.mip_level_count = mips;
    if array {
        image.texture_view_descriptor = Some(TextureViewDescriptor {
            dimension: Some(TextureViewDimension::D2Array),
            ..default()
        });
    }
    image.sampler = ImageSampler::Descriptor(ImageSamplerDescriptor {
        address_mode_u: ImageAddressMode::Repeat,
        address_mode_v: ImageAddressMode::Repeat,
        mag_filter: ImageFilterMode::Linear,
        min_filter: ImageFilterMode::Linear,
        mipmap_filter: ImageFilterMode::Linear,
        anisotropy_clamp: 16,
        ..default()
    });
    image
}

/// A foliage card from assets/textures/trees/cards/<name>.png (baked by trees_generate.py),
/// for an alpha-masked material with cutoff `cutoff`.
///
/// Two things keep cards from going wrong in the distance:
/// - colour is bled into transparent pixels, so mips don't average leaves with black;
/// - every mip's alpha is rescaled to keep the same share of pixels above the cutoff as the
///   full-size card. Plain box-filtered alpha shrinks with each mip and far trees go bald.
pub fn card_texture(name: &str, cutoff: f32) -> Image {
    cutout_texture(&format!("textures/trees/cards/{name}.png"), cutoff)
}

/// An RGBA texture under assets/ for an alpha-masked material, prepared like the foliage
/// cards (see [`card_texture`]).
pub fn cutout_texture(rel_path: &str, cutoff: f32) -> Image {
    let path = assets_dir().join(rel_path);
    let mut img = image::open(&path)
        .unwrap_or_else(|e| panic!("Cannot load {}: {e}", path.display()))
        .to_rgba8();
    bleed_colour(&mut img);
    let (w, h) = img.dimensions();
    let coverage = alpha_coverage(&img, 1.0, cutoff);
    let mips = w.max(h).ilog2() + 1;
    let mut data = img.as_raw().clone();
    let mut level = img;
    for mip in 1..mips {
        let (mw, mh) = ((w >> mip).max(1), (h >> mip).max(1));
        level = image::imageops::resize(&level, mw, mh, FilterType::Triangle);
        let mut out = level.clone();
        // Binary search for the alpha scale that restores the coverage.
        let (mut lo, mut hi) = (0.0f32, 4.0f32);
        for _ in 0..12 {
            let mid = (lo + hi) / 2.0;
            if alpha_coverage(&level, mid, cutoff) < coverage { lo = mid } else { hi = mid }
        }
        for p in out.pixels_mut() {
            p[3] = (p[3] as f32 * hi).min(255.0) as u8;
        }
        data.extend_from_slice(out.as_raw());
    }
    let mut image = Image::new_uninit(
        Extent3d { width: w, height: h, depth_or_array_layers: 1 },
        TextureDimension::D2,
        TextureFormat::Rgba8UnormSrgb,
        RenderAssetUsages::RENDER_WORLD,
    );
    image.data = Some(data);
    image.texture_descriptor.mip_level_count = mips;
    image.sampler = ImageSampler::Descriptor(ImageSamplerDescriptor {
        address_mode_u: ImageAddressMode::ClampToEdge,
        address_mode_v: ImageAddressMode::ClampToEdge,
        mag_filter: ImageFilterMode::Linear,
        min_filter: ImageFilterMode::Linear,
        mipmap_filter: ImageFilterMode::Linear,
        anisotropy_clamp: 4,
        ..default()
    });
    image
}

/// A linear (non-colour) texture under assets/, e.g. a normal map, with a full mip chain.
pub fn linear_texture(rel_path: &str) -> Image {
    let path = assets_dir().join(rel_path);
    let img = image::open(&path)
        .unwrap_or_else(|e| panic!("Cannot load {}: {e}", path.display()))
        .to_rgba8();
    let (w, h) = img.dimensions();
    let mips = w.max(h).ilog2() + 1;
    let mut data = img.as_raw().clone();
    for mip in 1..mips {
        let level = image::imageops::resize(&img, (w >> mip).max(1), (h >> mip).max(1), FilterType::Triangle);
        data.extend_from_slice(level.as_raw());
    }
    let mut image = Image::new_uninit(
        Extent3d { width: w, height: h, depth_or_array_layers: 1 },
        TextureDimension::D2,
        TextureFormat::Rgba8Unorm,
        RenderAssetUsages::RENDER_WORLD,
    );
    image.data = Some(data);
    image.texture_descriptor.mip_level_count = mips;
    image.sampler = ImageSampler::Descriptor(ImageSamplerDescriptor {
        address_mode_u: ImageAddressMode::ClampToEdge,
        address_mode_v: ImageAddressMode::ClampToEdge,
        mag_filter: ImageFilterMode::Linear,
        min_filter: ImageFilterMode::Linear,
        mipmap_filter: ImageFilterMode::Linear,
        anisotropy_clamp: 4,
        ..default()
    });
    image
}

/// Share of pixels whose alpha, multiplied by `scale`, passes `cutoff`.
fn alpha_coverage(img: &image::RgbaImage, scale: f32, cutoff: f32) -> f32 {
    let limit = cutoff * 255.0;
    let passing = img.pixels().filter(|p| p[3] as f32 * scale > limit).count();
    passing as f32 / (img.width() * img.height()) as f32
}

/// Fills the colour of transparent pixels from their opaque neighbours (a few rings), and the
/// rest with the card's average colour.
fn bleed_colour(img: &mut image::RgbaImage) {
    let (w, h) = img.dimensions();
    let mut known: Vec<bool> = img.pixels().map(|p| p[3] > 8).collect();
    let (mut sum, mut n) = ([0u64; 3], 0u64);
    for (p, &k) in img.pixels().zip(&known) {
        if k {
            for c in 0..3 {
                sum[c] += p[c] as u64;
            }
            n += 1;
        }
    }
    let mean = sum.map(|s| (s / n.max(1)) as u8);
    for _ in 0..8 {
        let mut next = known.clone();
        let src = img.clone();
        for y in 0..h {
            for x in 0..w {
                let i = (y * w + x) as usize;
                if known[i] {
                    continue;
                }
                let (mut acc, mut cnt) = ([0u32; 3], 0u32);
                for (dx, dy) in [(-1i32, 0i32), (1, 0), (0, -1), (0, 1)] {
                    let (nx, ny) = (x as i32 + dx, y as i32 + dy);
                    if nx < 0 || ny < 0 || nx >= w as i32 || ny >= h as i32 {
                        continue;
                    }
                    if known[(ny as u32 * w + nx as u32) as usize] {
                        let q = src.get_pixel(nx as u32, ny as u32);
                        for c in 0..3 {
                            acc[c] += q[c] as u32;
                        }
                        cnt += 1;
                    }
                }
                if cnt > 0 {
                    let p = img.get_pixel_mut(x, y);
                    for c in 0..3 {
                        p[c] = (acc[c] / cnt) as u8;
                    }
                    next[i] = true;
                }
            }
        }
        known = next;
    }
    for (p, &k) in img.pixels_mut().zip(&known) {
        if !k {
            p[0] = mean[0];
            p[1] = mean[1];
            p[2] = mean[2];
        }
    }
}
