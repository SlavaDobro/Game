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
