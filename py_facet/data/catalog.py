"""Curated 16-material 4x4 stratified CC0 PBR catalog and 2 showcase HDRIs (DR-01, DR-04).

All assets are sourced from Poly Haven (100% CC0 public domain) via its official JSON API.
Metallic channels are governed by explicit physical policies (metallic_policy) so pure
dielectrics never inherit noisy upstream Metal maps and bare conductive metals follow
PBR metallic-roughness physics (FACET-SRS-1.1.2 DR-01/DR-02, ADR-002).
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
    # Explicit metallic channel policy:
    # - "force_dielectric": pure dielectric surface (metallic = 0.0; ignores noisy upstream Metal maps)
    # - "source_map": authentic spatially varying Poly Haven Metal map (required; fails if absent)
    # - "force_metal": bare/anodized conductive metal sheet (metallic = 1.0)
    metallic_policy: str = "force_dielectric"
    # Optional affine roughness calibration (min_r, max_r) preserving real scanned micro-scratch structure
    roughness_remap: tuple[float, float] | None = None


# Exactly 16 materials: 4 stratified categories x 4 materials (DR-01)
MATERIAL_CATALOG: tuple[MaterialSpec, ...] = (
    # --- Category 1: low_rough_metal (specular / brushed bare metals, r in [0.08, 0.35] per DR-01) ---
    MaterialSpec(
        material_id="m01_blue_metal_plate",
        polyhaven_id="blue_metal_plate",
        category="low_rough_metal",
        description="Anodized industrial metal plate with native low roughness and directional abrasion scratches",
        source_normal_convention="opengl",
        metallic_policy="force_metal",
        roughness_remap=None,  # Native low roughness (mean ~0.284, p10-p90 ~[0.225, 0.339])
    ),
    MaterialSpec(
        material_id="m02_metal_plate_02",
        polyhaven_id="metal_plate_02",
        category="low_rough_metal",
        description="Industrial machined metal plate with authentic Metal map and subtle specular variation",
        source_normal_convention="opengl",
        metallic_policy="source_map",
        roughness_remap=(0.10, 0.34),
    ),
    MaterialSpec(
        material_id="m03_corrugated_iron",
        polyhaven_id="corrugated_iron",
        category="low_rough_metal",
        description="Corrugated galvanized iron sheet with strong grazing-angle ridge highlights",
        source_normal_convention="directx",  # Exercises DR-02 DirectX -Y -> OpenGL +Y auto-flip
        metallic_policy="source_map",
        roughness_remap=(0.12, 0.32),
    ),
    MaterialSpec(
        material_id="m04_corrugated_iron_02",
        polyhaven_id="corrugated_iron_02",
        category="low_rough_metal",
        description="Fine-ribbed galvanized iron panels with specular ridges (bare metal override for 0.20 upstream cap)",
        source_normal_convention="opengl",
        metallic_policy="force_metal",
        roughness_remap=(0.09, 0.30),
    ),
    # --- Category 2: high_freq_hard (pure dielectric micro-bump bricks / carved stone) ---
    MaterialSpec(
        material_id="m05_brick_floor",
        polyhaven_id="brick_floor",
        category="high_freq_hard",
        description="High-frequency weathered masonry brick floor with mortar joints",
        source_normal_convention="opengl",
        metallic_policy="force_dielectric",
    ),
    MaterialSpec(
        material_id="m06_brick_pavement_02",
        polyhaven_id="brick_pavement_02",
        category="high_freq_hard",
        description="Interlocking geometric brick pavement with sharp crevice normals",
        source_normal_convention="directx",  # Exercises DR-02 DirectX -Y -> OpenGL +Y auto-flip
        metallic_policy="force_dielectric",
    ),
    MaterialSpec(
        material_id="m07_japanese_stone_wall",
        polyhaven_id="japanese_stone_wall",
        category="high_freq_hard",
        description="Carved irregular stone wall with strong albedo-normal cross-channel correlation",
        source_normal_convention="opengl",
        metallic_policy="force_dielectric",
    ),
    MaterialSpec(
        material_id="m08_coral_stone_wall",
        polyhaven_id="coral_stone_wall",
        category="high_freq_hard",
        description="Porous micro-pitted coral stone wall stressing high-frequency normal reconstruction",
        source_normal_convention="opengl",
        metallic_policy="force_dielectric",
    ),
    # --- Category 3: woven_fabric (pure dielectric periodic high-frequency woven textiles) ---
    MaterialSpec(
        material_id="m09_denim_fabric",
        polyhaven_id="denim_fabric",
        category="woven_fabric",
        description="Diagonal twill denim weave testing periodic high-frequency spectral bias",
        source_normal_convention="opengl",
        metallic_policy="force_dielectric",
    ),
    MaterialSpec(
        material_id="m10_denim_fabric_03",
        polyhaven_id="denim_fabric_03",
        category="woven_fabric",
        description="Fine-grain woven denim textile with tight thread-level micro-normals",
        source_normal_convention="opengl",
        metallic_policy="force_dielectric",
    ),
    MaterialSpec(
        material_id="m11_cotton_jersey",
        polyhaven_id="cotton_jersey",
        category="woven_fabric",
        description="Knit cotton jersey with periodic micro-loop normal modulation",
        source_normal_convention="opengl",
        metallic_policy="force_dielectric",
    ),
    MaterialSpec(
        material_id="m12_caban",
        polyhaven_id="caban",
        category="woven_fabric",
        description="Heavy woven wool caban fabric with crisp grid fiber periodicity",
        source_normal_convention="opengl",
        metallic_policy="force_dielectric",
    ),
    # --- Category 4: sharp_edge_mixed (3 metal-dielectric boundaries + 1 glazed ceramic/grout step) ---
    MaterialSpec(
        material_id="m13_metal_grate_rusty",
        polyhaven_id="metal_grate_rusty",
        category="sharp_edge_mixed",
        description="Rusty industrial metal grate with sharp dielectric rust vs bare metal steps",
        source_normal_convention="opengl",
        metallic_policy="source_map",
    ),
    MaterialSpec(
        material_id="m14_rusty_metal_04",
        polyhaven_id="rusty_metal_04",
        category="sharp_edge_mixed",
        description="Weathered steel with sharp metallic-to-oxide boundary masks",
        source_normal_convention="opengl",
        metallic_policy="source_map",
    ),
    MaterialSpec(
        material_id="m15_metal_plate",
        polyhaven_id="metal_plate",
        category="sharp_edge_mixed",
        description="Painted and bare industrial iron plate with strong native metal-dielectric & roughness contrast",
        source_normal_convention="opengl",
        metallic_policy="source_map",
        roughness_remap=None,  # Native roughness [0.29, 0.80] matching bare metal vs matte coating
    ),
    MaterialSpec(
        material_id="m16_floor_tiles_02",
        polyhaven_id="floor_tiles_02",
        category="sharp_edge_mixed",
        description="Glazed ceramic tiles with sharp low-roughness tile vs matte grout seams",
        source_normal_convention="opengl",
        metallic_policy="force_dielectric",
    ),
)

# 2 high-contrast CC0 HDRIs strictly isolated for DR-04 qualitative showcase
SHOWCASE_HDRIS: tuple[tuple[str, str, str], ...] = (
    ("hdri_outdoor", "aarfontein_dawn", "High-contrast outdoor dawn sky HDRI (CC0)"),
    ("hdri_indoor", "brown_photostudio_02", "High-contrast studio lighting HDRI (CC0)"),
)

# Representative 4 materials (1 per category) locked for FR-08 6.00 bpp loss ablation
ABLATION_MATERIAL_IDS: tuple[str, ...] = (
    "m01_blue_metal_plate",
    "m05_brick_floor",
    "m09_denim_fabric",
    "m13_metal_grate_rusty",
)
