"""Curated 16-material 4x4 stratified CC0 PBR catalog and 2 showcase HDRIs (DR-01, DR-04).

All assets are sourced from Poly Haven (100% CC0 public domain) via its official JSON API.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class MaterialSpec:
    material_id: str
    polyhaven_id: str
    category: str
    description: str
    # "opengl" uses nor_gl directly; "directx" intentionally pulls nor_dx and applies DR-02 auto-flip
    source_normal_convention: str = "opengl"
    # Fallback constant metallic value if the upstream CC0 texture is purely dielectric (no Metal map)
    default_metallic: float = 0.0
    # Optional affine roughness calibration (min_r, max_r) preserving real scanned micro-scratch structure
    roughness_remap: tuple[float, float] | None = None


# Exactly 16 materials: 4 stratified categories x 4 materials (DR-01)
MATERIAL_CATALOG: tuple[MaterialSpec, ...] = (
    # --- Category 1: low_rough_metal (specular / brushed metallic surfaces, r in [0.08, 0.35] per DR-01) ---
    MaterialSpec(
        material_id="m01_metal_plate",
        polyhaven_id="metal_plate",
        category="low_rough_metal",
        description="Brushed bare metal plate with fine directional scratches and specular response",
        source_normal_convention="opengl",
        default_metallic=1.0,
        roughness_remap=(0.10, 0.32),
    ),
    MaterialSpec(
        material_id="m02_metal_plate_02",
        polyhaven_id="metal_plate_02",
        category="low_rough_metal",
        description="Industrial machined metal plate with subtle specular variation",
        source_normal_convention="opengl",
        default_metallic=1.0,
        roughness_remap=(0.10, 0.34),
    ),
    MaterialSpec(
        material_id="m03_corrugated_iron",
        polyhaven_id="corrugated_iron",
        category="low_rough_metal",
        description="Corrugated galvanized iron sheet with strong grazing-angle ridge highlights",
        source_normal_convention="directx",  # Exercises DR-02 DirectX -Y -> OpenGL +Y auto-flip
        default_metallic=1.0,
        roughness_remap=(0.12, 0.32),
    ),
    MaterialSpec(
        material_id="m04_corrugated_iron_02",
        polyhaven_id="corrugated_iron_02",
        category="low_rough_metal",
        description="Fine-ribbed metallic iron panels with specular anisotropic-like ridges",
        source_normal_convention="opengl",
        default_metallic=1.0,
        roughness_remap=(0.09, 0.30),
    ),
    # --- Category 2: high_freq_hard (micro-bump bricks / carved stone / tiles) ---
    MaterialSpec(
        material_id="m05_brick_floor",
        polyhaven_id="brick_floor",
        category="high_freq_hard",
        description="High-frequency weathered masonry brick floor with mortar joints",
        source_normal_convention="opengl",
        default_metallic=0.0,
    ),
    MaterialSpec(
        material_id="m06_brick_pavement_02",
        polyhaven_id="brick_pavement_02",
        category="high_freq_hard",
        description="Interlocking geometric brick pavement with sharp crevice normals",
        source_normal_convention="directx",  # Exercises DR-02 DirectX -Y -> OpenGL +Y auto-flip
        default_metallic=0.0,
    ),
    MaterialSpec(
        material_id="m07_japanese_stone_wall",
        polyhaven_id="japanese_stone_wall",
        category="high_freq_hard",
        description="Carved irregular stone wall with strong albedo-normal cross-channel correlation",
        source_normal_convention="opengl",
        default_metallic=0.0,
    ),
    MaterialSpec(
        material_id="m08_coral_stone_wall",
        polyhaven_id="coral_stone_wall",
        category="high_freq_hard",
        description="Porous micro-pitted coral stone wall stressing high-frequency normal reconstruction",
        source_normal_convention="opengl",
        default_metallic=0.0,
    ),
    # --- Category 3: woven_fabric (periodic high-frequency woven textiles) ---
    MaterialSpec(
        material_id="m09_denim_fabric",
        polyhaven_id="denim_fabric",
        category="woven_fabric",
        description="Diagonal twill denim weave testing periodic high-frequency spectral bias",
        source_normal_convention="opengl",
        default_metallic=0.0,
    ),
    MaterialSpec(
        material_id="m10_denim_fabric_03",
        polyhaven_id="denim_fabric_03",
        category="woven_fabric",
        description="Fine-grain woven denim textile with tight thread-level micro-normals",
        source_normal_convention="opengl",
        default_metallic=0.0,
    ),
    MaterialSpec(
        material_id="m11_cotton_jersey",
        polyhaven_id="cotton_jersey",
        category="woven_fabric",
        description="Knit cotton jersey with periodic micro-loop normal modulation",
        source_normal_convention="opengl",
        default_metallic=0.0,
    ),
    MaterialSpec(
        material_id="m12_caban",
        polyhaven_id="caban",
        category="woven_fabric",
        description="Heavy woven wool caban fabric with crisp grid fiber periodicity",
        source_normal_convention="opengl",
        default_metallic=0.0,
    ),
    # --- Category 4: sharp_edge_mixed (metal-dielectric / sharp seam transitions) ---
    MaterialSpec(
        material_id="m13_metal_grate_rusty",
        polyhaven_id="metal_grate_rusty",
        category="sharp_edge_mixed",
        description="Rusty industrial metal grate with sharp dielectric rust vs bare metal steps",
        source_normal_convention="opengl",
        default_metallic=0.0,
    ),
    MaterialSpec(
        material_id="m14_rusty_metal_04",
        polyhaven_id="rusty_metal_04",
        category="sharp_edge_mixed",
        description="Weathered steel with sharp metallic-to-oxide boundary masks",
        source_normal_convention="opengl",
        default_metallic=0.0,
    ),
    MaterialSpec(
        material_id="m15_painted_metal_shutter",
        polyhaven_id="painted_metal_shutter",
        category="sharp_edge_mixed",
        description="Painted slatted shutter with crisp geometric edges and chipped coating",
        source_normal_convention="opengl",
        default_metallic=0.0,
    ),
    MaterialSpec(
        material_id="m16_floor_tiles_02",
        polyhaven_id="floor_tiles_02",
        category="sharp_edge_mixed",
        description="Glazed ceramic tiles with sharp low-roughness tile vs matte grout seams",
        source_normal_convention="opengl",
        default_metallic=0.0,
    ),
)

# 2 high-contrast CC0 HDRIs strictly isolated for DR-04 qualitative showcase
SHOWCASE_HDRIS: tuple[tuple[str, str, str], ...] = (
    ("hdri_outdoor", "aarfontein_dawn", "High-contrast outdoor dawn sky HDRI (CC0)"),
    ("hdri_indoor", "brown_photostudio_02", "High-contrast studio lighting HDRI (CC0)"),
)

# Representative 4 materials (1 per category) locked for FR-08 6.00 bpp loss ablation
ABLATION_MATERIAL_IDS: tuple[str, ...] = (
    "m01_metal_plate",
    "m05_brick_floor",
    "m09_denim_fabric",
    "m13_metal_grate_rusty",
)
