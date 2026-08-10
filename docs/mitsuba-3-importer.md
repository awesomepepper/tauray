# Restricted Mitsuba 3 XML importer

Tauray accepts a concrete `.xml` file through the Mitsuba importer only when
the document root is `<scene>`. Other XML inputs remain on the existing Assimp
route. The importer parses and validates scene data into the shared CPU-only
`imported_scene`, then uses the same Tauray conversion layer as the PBRT v4
importer. It does not select or modify a renderer.

The first version supports Mitsuba `scene version="3.0.0"`, defaults,
Includes, search paths, IDs/references/aliases, static affine transforms,
perspective sensors, OBJ shapes, bitmap reflectance textures, diffuse,
roughplastic, roughconductor, dielectric and twosided BSDFs, and emissive
spheres. OBJ material/MTL data is deliberately ignored in favor of the XML
BSDF. Mitsuba integrator, sampler, film and reconstruction-filter settings are
reported and ignored; Tauray command-line settings remain authoritative.

The following controlled approximations are reported as consolidated warnings:

- roughplastic uses Tauray's single-layer dielectric material model;
- roughconductor uses the metallic Fresnel-F0 representation;
- Beckmann alpha is represented by GGX with the same alpha;
- homogeneous media with zero scattering albedo are validated, but their
  absorption is ignored;
- source OBJ degenerate triangles are retained, with a warning, to preserve
  topology and official-scene triangle counts.

Unsupported plugins or parameters, scattering media, external media,
procedural/non-reflectance textures, non-OBJ meshes, non-emissive spheres and
non-affine transforms are fatal. Diagnostics include file, line, column and the
Include stack.

## Living Room 3 baseline

Keep the downloaded dataset outside the repository. With
`C:\code\datasets\living-room-3\scene.xml`, run:

```powershell
.\build\Debug\tauray.exe --renderer=path-tracer --display=headless `
  --headless=tmp/mitsuba-living-room/frame_ --filetype=png --frames=1 `
  --samples-per-pixel=64 --max-ray-depth=8 --width=1280 --height=720 `
  "C:\code\datasets\living-room-3\scene.xml"
```

The validated scene statistics are:

```text
35 non-empty OBJ meshes
786,208 unique triangles
3 bitmap texture declarations
1 perspective camera
1 spherical area light
10 homogeneous pure-absorption approximations
```

The output is `tmp/mitsuba-living-room/frame_0.png`. Compare it with the
dataset's `TungstenRender.png`: the camera framing, floor/picture/fabric texture
orientation, and main spherical light position should agree. Material layering
and colored glass absorption are intentionally not pixel-identical in this
restricted importer.
