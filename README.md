# FACET

**F**idelity of **A**ppearance, **C**ompression, and **E**xecution on **T**ensor-shaders

> **Benchmarking Inductive Biases and Shader Co-Design of Compact Neural Representations for Relightable PBR Materials**

`FACET` is a single-GPU reproducible dual-stack benchmark (PyTorch differentiable training + C++20 Vulkan 1.4 / Slang inline shader evaluation) designed to dissect how different machine learning function approximation paradigms propagate reconstruction error through the nonlinear Cook-Torrance GGX microfacet shading operator, and to establish the real-world **Rate–Shading Fidelity–Frame Latency** Pareto frontier on modern consumer GPUs (`RTX 4060 Laptop`, `VK_NV_cooperative_vector`, native `BCn` TMU).

---

## Documentation & Single Source of Truth

- **Documentation Hub & Lifecycle Index**: [docs/README.md](docs/README.md)
- **Formal Software & Paper Requirements Specification**: [docs/01_requirements/SRS.md](docs/01_requirements/SRS.md)
- **Paper Authoring & LaTeX Conventions**: [paper/README.md](paper/README.md)

## Repository Layout

```text
FACET/
├── docs/           # Lifecycle documentation hub (01_requirements/SRS.md, 02_design/, 03_verification/, 04_reviews/, 05_guides/, adr/)
├── assets/         # 16 stratified 1K CC0 PBR materials, analytic light trajectories, showcase HDRIs
├── py_facet/       # uv Python 3.13 + CUDA 12.8 PyTorch stack: Iso-bpp balancer, 5+1 models, STE QAT, GGX, metrics & plots
├── vk_facet/       # C++20 Vulkan 1.4 + Slang offscreen evaluator: .facet loader, Scalar FP16 / CoopVec / BCn & VkQueryPool
├── artifacts/      # Exported .facet weight packages, compressed .dds/.astc textures, render caches & raw CSV logs
└── paper/          # IEEE Transactions LaTeX source (IEEEtran.cls ready), figures/, references.bib
```

## Target Hardware Baseline

- **GPU**: NVIDIA GeForce RTX 4060 Laptop GPU (8 GB VRAM, Ada Lovelace, Vulkan 1.4)
- **Key Extensions**: `VK_NV_cooperative_vector` (rev 4), `textureCompressionBC` (`BC7`/`BC5`/`BC4`)
- **Offline Reference**: ARM `astcenc` for mobile variable-bitrate RD quality curves (not timed on desktop GPU)
