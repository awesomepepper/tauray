import fs from "node:fs";
import path from "node:path";

const SCENES = [
    "kitchen",
    "dining-room",
    "living-room",
    "staircase",
    "veach-bidir",
    "volumetric-caustic",
    "water-caustic",
];

const TYPES = {
    char:    { size: 1, little: "readInt8",     big: "readInt8" },
    int8:    { size: 1, little: "readInt8",     big: "readInt8" },
    uchar:   { size: 1, little: "readUInt8",    big: "readUInt8" },
    uint8:   { size: 1, little: "readUInt8",    big: "readUInt8" },
    short:   { size: 2, little: "readInt16LE",  big: "readInt16BE" },
    int16:   { size: 2, little: "readInt16LE",  big: "readInt16BE" },
    ushort:  { size: 2, little: "readUInt16LE", big: "readUInt16BE" },
    uint16:  { size: 2, little: "readUInt16LE", big: "readUInt16BE" },
    int:     { size: 4, little: "readInt32LE",  big: "readInt32BE" },
    int32:   { size: 4, little: "readInt32LE",  big: "readInt32BE" },
    uint:    { size: 4, little: "readUInt32LE", big: "readUInt32BE" },
    uint32:  { size: 4, little: "readUInt32LE", big: "readUInt32BE" },
    float:   { size: 4, little: "readFloatLE",  big: "readFloatBE" },
    float32: { size: 4, little: "readFloatLE",  big: "readFloatBE" },
    double:  { size: 8, little: "readDoubleLE", big: "readDoubleBE" },
    float64: { size: 8, little: "readDoubleLE", big: "readDoubleBE" },
};

function transposeMatrices(text) {
    return text.replace(
        /^(\s*(?:Transform|ConcatTransform)\s*\[\s*)([^\]]+)(\])/gm,
        (_match, prefix, body, suffix) => {
            const values = body.trim().split(/\s+/);
            if(values.length !== 16)
                throw new Error("Transform/ConcatTransform must contain 16 values");
            const transposed = [];
            for(let row = 0; row < 4; ++row)
                for(let column = 0; column < 4; ++column)
                    transposed.push(values[column * 4 + row]);
            return `${prefix}${transposed.join(" ")} ${suffix}`;
        },
    );
}

function splitLinesPreservingEndings(text) {
    return text.match(/[^\r\n]*(?:\r\n|\n|$)/g).filter(line => line.length);
}

function convertMaterialBlocks(text) {
    const lines = splitLinesPreservingEndings(text);
    const output = [];
    const warnings = [];
    let index = 0;
    while(index < lines.length) {
        if(!/^MakeNamedMaterial\b/.test(lines[index])) {
            output.push(lines[index++]);
            continue;
        }

        let block = [lines[index++]];
        while(index < lines.length && (!lines[index].trim() || /^\s/.test(lines[index])))
            block.push(lines[index++]);
        let blockText = block.join("");

        if(blockText.includes('"string type" [ "coateddiffuse" ]')) {
            const name = /MakeNamedMaterial\s+"([^"]+)"/.exec(blockText)[1];
            block = block
                .filter(line => !/"float [uv]roughness"/.test(line))
                .map(line => line.replace(
                    '"string type" [ "coateddiffuse" ]',
                    '"string type" [ "diffuse" ]',
                ));
            warnings.push(`${name}: coateddiffuse -> diffuse`);
        }

        blockText = block.join("");
        if(blockText.includes('"string type" [ "diffusetransmission" ]')) {
            const name = /MakeNamedMaterial\s+"([^"]+)"/.exec(blockText)[1];
            block = block
                .filter(line => !/"(?:texture|rgb|spectrum) transmittance"|"float scale"/.test(line))
                .map(line => line.replace(
                    '"string type" [ "diffusetransmission" ]',
                    '"string type" [ "diffuse" ]',
                ));
            warnings.push(`${name}: diffusetransmission -> opaque diffuse`);
        }

        const converted = [];
        for(const line of block) {
            const indent = /^\s*/.exec(line)[0];
            const newline = line.endsWith("\r\n") ? "\r\n" : "\n";
            if(line.includes('"spectrum eta" [ "metal-Ag-eta" ]')) {
                converted.push(`${indent}"rgb eta" [ 0.155 0.116 0.138 ]${newline}`);
                warnings.push("named silver eta -> RGB eta");
            } else if(line.includes('"spectrum k" [ "metal-Ag-k" ]')) {
                converted.push(`${indent}"rgb k" [ 4.828 3.122 2.146 ]${newline}`);
                warnings.push("named silver k -> RGB k");
            } else if(line.includes('"texture displacement"')) {
                warnings.push("material displacement removed");
            } else {
                converted.push(line);
            }
        }
        output.push(...converted);
    }
    return { text: output.join(""), warnings };
}

function removeDirectiveBlock(text, directive, name = null) {
    const lines = splitLinesPreservingEndings(text);
    const output = [];
    const escaped = directive.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
    const namePart = name === null
        ? ""
        : `\\s+"${name.replace(/[.*+?^${}()|[\]\\]/g, "\\$&")}"`;
    const pattern = new RegExp(`^${escaped}\\b${namePart}`);
    let index = 0;
    while(index < lines.length) {
        if(!pattern.test(lines[index])) {
            output.push(lines[index++]);
            continue;
        }
        ++index;
        while(index < lines.length && (!lines[index].trim() || /^\s/.test(lines[index])))
            ++index;
    }
    return output.join("");
}

function convertSceneText(sceneName, original) {
    let text = transposeMatrices(original);
    text = text.replace(/^(\s*)TransformBegin\s*$/gm, "$1AttributeBegin");
    text = text.replace(/^(\s*)TransformEnd\s*$/gm, "$1AttributeEnd");
    text = text.replaceAll('"normal N"', '"normal3 N"');
    text = text.replace(/("string filename"\s+(?:\[\s*)?"[^"]+)\.pfm(")/gi, "$1.hdr$2");
    text = text.replace(
        /^(Texture\s+"[^"]+"\s+)"float"(\s+"imagemap")/gm,
        '$1"spectrum"$2',
    );
    const materialResult = convertMaterialBlocks(text);
    text = materialResult.text;
    const warnings = [...materialResult.warnings];

    if(sceneName === "volumetric-caustic") {
        text = removeDirectiveBlock(text, "MakeNamedMedium", "gas");
        text = removeDirectiveBlock(text, "MakeNamedMaterial", "FrontWall");
        const frontBoundary = /^AttributeBegin\s*\r?\n\s+MediumInterface\s+"gas"\s+""\s*\r?\n.*?^AttributeEnd\s*\r?\n/ms;
        if(!frontBoundary.test(text))
            throw new Error("Could not identify the volumetric scene's front medium boundary");
        text = text.replace(frontBoundary, "");
        text = text.replace(/^\s*MediumInterface\b.*\r?\n/gm, "");
        const sphere = /^(\s*)Shape\s+"sphere"\s*\r?\n\s*"float radius"\s*\[\s*0\.3\s*\]\s*$/m;
        if(!sphere.test(text))
            throw new Error("Could not replace the volumetric scene's sphere");
        text = text.replace(
            sphere,
            (_match, indent) =>
                `${indent}Shape "plymesh"\n` +
                `${indent}    "string filename" [ "models/caustic-sphere.ply" ]`,
        );
        warnings.push(
            "homogeneous participating medium removed",
            "null front medium boundary removed",
            "analytic sphere replaced with a triangulated sphere",
        );
    }
    return { text, warnings };
}

function parsePfmHeader(data, file) {
    let cursor = 0;
    const readLine = () => {
        const newline = data.indexOf(0x0a, cursor);
        if(newline < 0)
            throw new Error(`${file}: truncated PFM header`);
        let line = data.subarray(cursor, newline).toString("ascii");
        if(line.endsWith("\r"))
            line = line.slice(0, -1);
        cursor = newline + 1;
        return line;
    };
    const magic = readLine();
    if(magic !== "PF")
        throw new Error(`${file}: only RGB PFM files are supported`);
    let dimensions = readLine();
    while(dimensions.startsWith("#"))
        dimensions = readLine();
    const [width, height] = dimensions.trim().split(/\s+/).map(Number);
    const scale = Number(readLine());
    if(!Number.isInteger(width) || !Number.isInteger(height) ||
        width <= 0 || height <= 0 || !Number.isFinite(scale) || scale === 0)
        throw new Error(`${file}: invalid PFM header`);
    return {
        width,
        height,
        scale: Math.abs(scale),
        littleEndian: scale < 0,
        dataOffset: cursor,
    };
}

function floatToRgbe(red, green, blue) {
    const maximum = Math.max(red, green, blue);
    if(!(maximum > 1e-32) || !Number.isFinite(maximum))
        return [0, 0, 0, 0];
    const exponent = Math.floor(Math.log2(maximum)) + 1;
    const scale = 256 / 2 ** exponent;
    return [
        Math.max(0, Math.min(255, Math.floor(red * scale))),
        Math.max(0, Math.min(255, Math.floor(green * scale))),
        Math.max(0, Math.min(255, Math.floor(blue * scale))),
        exponent + 128,
    ];
}

function convertPfmToHdr(source, target) {
    const input = fs.readFileSync(source);
    const header = parsePfmHeader(input, source);
    const expectedBytes = header.width * header.height * 3 * 4;
    if(input.length - header.dataOffset !== expectedBytes)
        throw new Error(`${source}: PFM pixel payload size does not match its header`);

    const radianceHeader = Buffer.from(
        "#?RADIANCE\nFORMAT=32-bit_rle_rgbe\n\n" +
        `-Y ${header.height} +X ${header.width}\n`,
        "ascii",
    );
    const pixels = Buffer.allocUnsafe(header.width * header.height * 4);
    const readMethod = header.littleEndian ? "readFloatLE" : "readFloatBE";
    let outputOffset = 0;
    for(let outputY = 0; outputY < header.height; ++outputY) {
        const sourceY = header.height - 1 - outputY;
        for(let x = 0; x < header.width; ++x) {
            const sourceOffset =
                header.dataOffset + (sourceY * header.width + x) * 3 * 4;
            const red = input[readMethod](sourceOffset) * header.scale;
            const green = input[readMethod](sourceOffset + 4) * header.scale;
            const blue = input[readMethod](sourceOffset + 8) * header.scale;
            const rgbe = floatToRgbe(red, green, blue);
            pixels[outputOffset++] = rgbe[0];
            pixels[outputOffset++] = rgbe[1];
            pixels[outputOffset++] = rgbe[2];
            pixels[outputOffset++] = rgbe[3];
        }
    }
    fs.writeFileSync(target, Buffer.concat([radianceHeader, pixels]));
}

function readScalar(buffer, offset, typeName, littleEndian) {
    const type = TYPES[typeName];
    if(!type)
        throw new Error(`Unsupported PLY scalar type: ${typeName}`);
    return buffer[littleEndian ? type.little : type.big](offset);
}

function crossLengthSquared(a, b, c) {
    const ab = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
    const ac = [c[0] - a[0], c[1] - a[1], c[2] - a[2]];
    const cross = [
        ab[1] * ac[2] - ab[2] * ac[1],
        ab[2] * ac[0] - ab[0] * ac[2],
        ab[0] * ac[1] - ab[1] * ac[0],
    ];
    return cross.reduce((sum, value) => sum + value * value, 0);
}

function sanitizeBinaryPly(file) {
    const data = fs.readFileSync(file);
    let marker = Buffer.from("end_header\n", "ascii");
    let markerAt = data.indexOf(marker);
    if(markerAt < 0) {
        marker = Buffer.from("end_header\r\n", "ascii");
        markerAt = data.indexOf(marker);
    }
    if(markerAt < 0)
        throw new Error(`${file}: missing end_header`);

    const bodyAt = markerAt + marker.length;
    const header = data.subarray(0, bodyAt).toString("ascii");
    const lines = header.split(/\r?\n/);
    const formatLine = lines.find(line => line.startsWith("format "));
    if(formatLine.includes("format ascii"))
        return { faces: 0, removed: 0 };
    const littleEndian = formatLine.includes("binary_little_endian");
    if(!littleEndian && !formatLine.includes("binary_big_endian"))
        throw new Error(`${file}: unsupported PLY encoding`);

    let vertexCount = 0;
    let faceCount = 0;
    const vertexProperties = [];
    let faceList = null;
    let element = null;
    for(const line of lines) {
        const fields = line.trim().split(/\s+/);
        if(!fields[0])
            continue;
        if(fields[0] === "element") {
            element = fields[1];
            if(element === "vertex")
                vertexCount = Number(fields[2]);
            else if(element === "face")
                faceCount = Number(fields[2]);
        } else if(fields[0] === "property") {
            if(element === "vertex") {
                if(fields[1] === "list")
                    throw new Error(`${file}: vertex list properties are unsupported`);
                vertexProperties.push({ type: fields[1], name: fields[2] });
            } else if(element === "face") {
                if(fields[1] !== "list" ||
                    !["vertex_indices", "vertex_index"].includes(fields.at(-1)))
                    throw new Error(`${file}: unsupported face property: ${line}`);
                faceList = { countType: fields[2], indexType: fields[3] };
            }
        }
    }
    if(!vertexCount || !faceCount || faceList === null)
        throw new Error(`${file}: missing vertices or faces`);

    let vertexStride = 0;
    const propertyOffsets = new Map();
    for(const property of vertexProperties) {
        propertyOffsets.set(property.name, { offset: vertexStride, type: property.type });
        vertexStride += TYPES[property.type].size;
    }
    for(const axis of ["x", "y", "z"])
        if(!propertyOffsets.has(axis))
            throw new Error(`${file}: missing position property ${axis}`);

    const verticesSize = vertexStride * vertexCount;
    const verticesRaw = data.subarray(bodyAt, bodyAt + verticesSize);
    if(verticesRaw.length !== verticesSize)
        throw new Error(`${file}: truncated vertex data`);
    const positions = [];
    for(let vertex = 0; vertex < vertexCount; ++vertex) {
        const base = bodyAt + vertex * vertexStride;
        positions.push(["x", "y", "z"].map(axis => {
            const property = propertyOffsets.get(axis);
            return Number(readScalar(data, base + property.offset, property.type, littleEndian));
        }));
    }

    const countSize = TYPES[faceList.countType].size;
    const indexSize = TYPES[faceList.indexType].size;
    let cursor = bodyAt + verticesSize;
    const kept = [];
    let removed = 0;
    for(let face = 0; face < faceCount; ++face) {
        const faceStart = cursor;
        const count = readScalar(data, cursor, faceList.countType, littleEndian);
        cursor += countSize;
        if(count !== 3)
            throw new Error(`${file}: non-triangle face encountered`);
        const indices = [];
        for(let i = 0; i < count; ++i) {
            indices.push(readScalar(data, cursor, faceList.indexType, littleEndian));
            cursor += indexSize;
        }
        if(indices.some(index => index < 0 || index >= vertexCount))
            throw new Error(`${file}: face index out of range`);
        if(crossLengthSquared(...indices.map(index => positions[index])) < 1e-20)
            ++removed;
        else
            kept.push(data.subarray(faceStart, cursor));
    }
    if(cursor !== data.length)
        throw new Error(`${file}: unexpected trailing PLY data`);

    const newline = header.includes("\r\n") ? "\r\n" : "\n";
    const updatedHeader = header
        .replace(/\r?\n+$/, "")
        .replace(/^element face\s+\d+\s*$/m, `element face ${kept.length}`) + newline;
    fs.writeFileSync(file, Buffer.concat([
        Buffer.from(updatedHeader, "ascii"),
        verticesRaw,
        ...kept,
    ]));
    return { faces: faceCount, removed };
}

function writeUvSphere(file, radius = 0.3, rings = 32, segments = 64) {
    const vertices = [[0, radius, 0]];
    for(let ring = 1; ring < rings; ++ring) {
        const theta = Math.PI * ring / rings;
        const y = radius * Math.cos(theta);
        const ringRadius = radius * Math.sin(theta);
        for(let segment = 0; segment < segments; ++segment) {
            const phi = 2 * Math.PI * segment / segments;
            vertices.push([
                ringRadius * Math.cos(phi),
                y,
                ringRadius * Math.sin(phi),
            ]);
        }
    }
    const south = vertices.length;
    vertices.push([0, -radius, 0]);

    const faces = [];
    for(let segment = 0; segment < segments; ++segment)
        faces.push([0, 1 + (segment + 1) % segments, 1 + segment]);
    for(let ring = 0; ring < rings - 2; ++ring) {
        const current = 1 + ring * segments;
        const following = current + segments;
        for(let segment = 0; segment < segments; ++segment) {
            const next = (segment + 1) % segments;
            faces.push([current + segment, current + next, following + next]);
            faces.push([current + segment, following + next, following + segment]);
        }
    }
    const lastRing = 1 + (rings - 2) * segments;
    for(let segment = 0; segment < segments; ++segment)
        faces.push([lastRing + segment, lastRing + (segment + 1) % segments, south]);

    const lines = [
        "ply",
        "format ascii 1.0",
        `element vertex ${vertices.length}`,
        "property float x",
        "property float y",
        "property float z",
        `element face ${faces.length}`,
        "property list uchar int vertex_indices",
        "end_header",
        ...vertices.map(vertex => vertex.map(value => value.toPrecision(9)).join(" ")),
        ...faces.map(face => `3 ${face.join(" ")}`),
        "",
    ];
    fs.mkdirSync(path.dirname(file), { recursive: true });
    fs.writeFileSync(file, lines.join("\n"), "ascii");
}

function listFilesRecursive(root) {
    const output = [];
    for(const entry of fs.readdirSync(root, { withFileTypes: true })) {
        const fullPath = path.join(root, entry.name);
        if(entry.isDirectory())
            output.push(...listFilesRecursive(fullPath));
        else
            output.push(fullPath);
    }
    return output;
}

function unique(values) {
    return [...new Set(values)];
}

function prepareScene(sceneRoot, sceneName) {
    const source = path.join(sceneRoot, sceneName);
    const target = path.join(sceneRoot, `${sceneName}-tauray`);
    const sourceScene = path.join(source, "scene-v4.pbrt");
    if(!fs.statSync(sourceScene).isFile())
        throw new Error(`Missing scene entry: ${sourceScene}`);

    fs.cpSync(source, target, { recursive: true, force: true });
    const targetScene = path.join(target, "scene-v4.pbrt");
    const originalText = fs.readFileSync(targetScene, "utf8");
    const mappedTransformStack = /^\s*Transform(Begin|End)\s*$/m.test(originalText);
    const result = convertSceneText(sceneName, originalText);
    fs.writeFileSync(targetScene, result.text.replace(/\r\n/g, "\n"), "utf8");

    let totalFaces = 0;
    let totalRemoved = 0;
    let convertedPfmImages = 0;
    for(const file of listFilesRecursive(target)) {
        if(path.extname(file).toLowerCase() === ".pfm") {
            convertPfmToHdr(file, file.slice(0, -4) + ".hdr");
            ++convertedPfmImages;
        }
        if(path.extname(file).toLowerCase() !== ".ply" ||
            path.basename(file) === "caustic-sphere.ply")
            continue;
        const stats = sanitizeBinaryPly(file);
        totalFaces += stats.faces;
        totalRemoved += stats.removed;
    }
    if(sceneName === "volumetric-caustic")
        writeUvSphere(path.join(target, "models", "caustic-sphere.ply"));

    const readme = [
        `Tauray-compatible derivative of ${source}.`,
        "The source directory is not modified.",
        "",
        "Common compatibility changes:",
        "- Transposed PBRT Transform/ConcatTransform matrices for the current importer.",
        "- Changed trianglemesh normal parameter spelling from normal to normal3.",
        `- Removed ${totalRemoved} zero-area triangles from ${totalFaces} PLY faces.`,
    ];
    if(mappedTransformStack)
        readme.push("- Mapped TransformBegin/End to AttributeBegin/End.");
    if(convertedPfmImages)
        readme.push(
            `- Converted ${convertedPfmImages} PFM environment map(s) to RGBE HDR ` +
            "(small RGBE quantization is introduced).",
        );
    if(result.warnings.length) {
        readme.push("", "Scene-specific approximations:");
        readme.push(...unique(result.warnings).map(warning => `- ${warning}`));
    }
    readme.push(
        "",
        "This derivative is intended for Tauray importer/render testing.",
        "It is not a material-identical PBRT ground-truth version of the source.",
        "",
    );
    fs.writeFileSync(
        path.join(target, "README-tauray.txt"),
        readme.join("\n"),
        "utf8",
    );
    console.log(
        `${sceneName}: ${targetScene} ` +
        `(${totalRemoved} / ${totalFaces} degenerate PLY faces removed)`,
    );
}

let sceneRoot = String.raw`C:\code\scene`;
const rootArgument = process.argv.indexOf("--scene-root");
if(rootArgument >= 0) {
    if(rootArgument + 1 >= process.argv.length)
        throw new Error("--scene-root requires a value");
    sceneRoot = process.argv[rootArgument + 1];
}

const sceneArguments = [];
for(let index = 2; index < process.argv.length; ++index) {
    if(process.argv[index] !== "--scene")
        continue;
    if(index + 1 >= process.argv.length)
        throw new Error("--scene requires a value");
    sceneArguments.push(process.argv[++index]);
}
const selectedScenes = sceneArguments.length ? sceneArguments : SCENES;
for(const sceneName of selectedScenes) {
    if(!SCENES.includes(sceneName))
        throw new Error(
            `Unknown scene '${sceneName}'. Available scenes: ${SCENES.join(", ")}`,
        );
    prepareScene(sceneRoot, sceneName);
}
