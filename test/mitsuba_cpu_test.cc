#include "mitsuba.hh"

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>

namespace fs = std::filesystem;

void check(bool condition, const char* message)
{
    if(condition) return;
    std::cerr << "Check failed: " << message << '\n';
    std::abort();
}

void write_text(const fs::path& path, const std::string& text)
{
    std::ofstream file(path, std::ios::binary);
    file << text;
}

void expect_error(const fs::path& path, const std::string& needle)
{
    try { (void)tr::mitsuba::parse(path.string()); }
    catch(const std::exception& error)
    {
        if(std::string(error.what()).find(needle) != std::string::npos) return;
        std::cerr << "Unexpected diagnostic: " << error.what() << '\n';
        std::abort();
    }
    std::cerr << "Expected parsing to fail for " << path << '\n';
    std::abort();
}

int main()
{
    check(tr::mitsuba::is_scene_xml("test/mitsuba/scene.xml"),
        "Mitsuba XML root probing");
    check(!tr::mitsuba::is_scene_xml("test/CMakeLists.txt"),
        "non-XML root probing");

    tr::imported_scene scene = tr::mitsuba::parse("test/mitsuba/scene.xml");
    check(scene.meshes.size() == 4, "OBJ mesh count");
    check(scene.world_meshes.size() == 4, "world mesh count");
    check(scene.textures.size() == 1, "bitmap count");
    check(scene.textures[0].wrapping == tr::imported_texture::wrap::MIRROR,
        "mirror addressing");
    check(scene.textures[0].filtering == tr::imported_texture::filter::POINT,
        "nearest bitmap filtering");
    check(scene.camera.present, "perspective camera");
    check(scene.camera.axis == tr::imported_camera::fov_axis::HORIZONTAL,
        "horizontal FOV axis");
    check(std::abs(scene.camera.near_clip - 0.05f) < 1e-6f &&
        std::abs(scene.camera.far_clip - 100.0f) < 1e-6f, "camera clip range");
    tr::mat4 camera_to_world = tr::inverse(scene.camera.camera_from_world);
    check(tr::distance(tr::vec3(camera_to_world[3]), tr::vec3(0, 0, -3)) < 1e-5f,
        "lookat camera position");
    check(tr::distance(tr::normalize(tr::vec3(camera_to_world[2])),
        tr::vec3(0, 0, 1)) < 1e-5f, "Mitsuba +Z camera forward");

    // Transform children use left multiplication: scale * translate moves the
    // origin to x=2, not x=1.
    check(std::abs(scene.meshes[1].local_transform[3].x - 2.0f) < 1e-6f,
        "left-multiplied shape transform");
    check(std::abs(scene.meshes[0].vertices[0].uv.y - 1.0f) < 1e-6f,
        "default OBJ V flip");
    check(std::abs(scene.meshes[2].vertices[0].uv.y) < 1e-6f,
        "disabled OBJ V flip");

    auto plastic = std::find_if(scene.materials.begin(), scene.materials.end(),
        [](const auto& material){ return material.name == "matPlastic"; });
    check(plastic != scene.materials.end(), "roughplastic material");
    check(std::abs(plastic->roughness - 0.5f) < 1e-6f,
        "roughplastic sqrt(alpha) conversion");
    check(std::abs(plastic->ior - 1.5f) < 1e-6f,
        "roughplastic relative IOR");

    auto metal = std::find_if(scene.materials.begin(), scene.materials.end(),
        [](const auto& material){ return material.name == "matMetal"; });
    check(metal != scene.materials.end(), "roughconductor material");
    tr::vec3 eta(0.2f, 0.9f, 1.1f), k(3.9f, 2.5f, 2.1f), one(1);
    tr::vec3 expected_f0 = (((eta - one) * (eta - one) + k * k) /
        ((eta + one) * (eta + one) + k * k)) * 0.5f;
    check(tr::distance(metal->albedo, expected_f0) < 1e-6f,
        "roughconductor Fresnel F0 conversion");
    check(std::abs(metal->roughness - 0.4f) < 1e-6f,
        "roughconductor sqrt(alpha) conversion");

    auto glass = std::find_if(scene.materials.begin(), scene.materials.end(),
        [](const auto& material){ return material.name == "matGlass"; });
    check(glass != scene.materials.end() && glass->transmittance == 1.0f,
        "dielectric conversion");

    check(scene.point_lights.size() == 1, "spherical area light count");
    check(std::abs(scene.point_lights[0].radius - 0.5f) < 1e-6f,
        "spherical area light radius");
    check(tr::distance(scene.point_lights[0].intensity,
        tr::vec3(4, 8, 12) * (glm::pi<float>() * 0.25f)) < 1e-5f,
        "spherical area light intensity conversion");
    check(std::count(scene.warnings.begin(), scene.warnings.end(),
        "Mitsuba homogeneous pure absorption is validated but ignored; glass attenuation will differ.") == 1,
        "homogeneous absorption warning");

    fs::path temp = fs::temp_directory_path() / "tauray-mitsuba-tests";
    fs::remove_all(temp);
    fs::create_directories(temp);
    write_text(temp / "cycle-a.xml",
        "<scene version=\"3.0.0\"><include filename=\"cycle-b.xml\"/></scene>");
    write_text(temp / "cycle-b.xml",
        "<scene><include filename=\"cycle-a.xml\"/></scene>");
    expect_error(temp / "cycle-a.xml", "Include cycle");

    write_text(temp / "unsupported.xml",
        "<scene version=\"3.0.0\"><sensor type=\"perspective\"/>"
        "<bsdf type=\"coateddiffuse\" id=\"bad\"/></scene>");
    expect_error(temp / "unsupported.xml", "Unsupported Mitsuba BSDF plugin 'coateddiffuse'");

    write_text(temp / "scattering.xml",
        "<scene version=\"3.0.0\"><sensor type=\"perspective\"/>"
        "<bsdf type=\"dielectric\" id=\"glass\"/>"
        "<shape type=\"obj\"><string name=\"filename\" value=\"missing.obj\"/>"
        "<ref id=\"glass\"/><medium type=\"homogeneous\" name=\"interior\">"
        "<rgb name=\"albedo\" value=\"0.1,0,0\"/><rgb name=\"sigma_t\" value=\"1,1,1\"/>"
        "</medium></shape></scene>");
    // Missing geometry is diagnosed before medium conversion in a shape, so
    // use the fixture OBJ to exercise strict medium rejection.
    fs::copy_file("test/mitsuba/triangle.obj", temp / "missing.obj");
    expect_error(temp / "scattering.xml", "nonzero albedo");

    write_text(temp / "bad-version.xml", "<scene version=\"2.0.0\"/>");
    expect_error(temp / "bad-version.xml", "version 3.0.0");
    fs::remove_all(temp);
    return 0;
}
