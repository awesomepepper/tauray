#ifndef TAURAY_IMPORTED_SCENE_HH
#define TAURAY_IMPORTED_SCENE_HH

#include "math.hh"
#include <cstdint>
#include <limits>
#include <optional>
#include <string>
#include <unordered_map>
#include <vector>

namespace tr
{

// CPU-only scene representation shared by strict scene importers. References
// are stable vector indices; no Vulkan object is created while parsing or
// validating a source scene.
struct imported_source_location
{
    std::string file;
    uint32_t line = 1;
    uint32_t column = 1;
    std::vector<std::string> include_stack;
};

struct imported_texture
{
    enum class kind { CONSTANT_FLOAT, CONSTANT_RGB, IMAGEMAP };
    enum class wrap { REPEAT, MIRROR, CLAMP, BLACK };
    enum class filter { POINT, BILINEAR, TRILINEAR };

    std::string name;
    kind type = kind::CONSTANT_RGB;
    float float_value = 1.0f;
    vec3 rgb_value = vec3(1.0f);
    std::string filename;
    wrap wrapping = wrap::REPEAT;
    filter filtering = filter::TRILINEAR;
    bool srgb = true;
    imported_source_location source;
};

struct imported_material
{
    enum class kind { DIFFUSE, CONDUCTOR, DIELECTRIC };
    static constexpr uint32_t no_texture = std::numeric_limits<uint32_t>::max();

    std::string name;
    kind type = kind::DIFFUSE;
    vec3 albedo = vec3(0.5f);
    float metallic = 0.0f;
    float roughness = 1.0f;
    float ior = 1.5f;
    float transmittance = 0.0f;
    bool double_sided = true;
    uint32_t albedo_texture = no_texture;
    uint32_t normal_texture = no_texture;
    imported_source_location source;
};

struct imported_vertex
{
    pvec3 position = pvec3(0);
    pvec3 normal = pvec3(0);
    pvec2 uv = pvec2(0);
    pvec4 tangent = pvec4(0);
};

struct imported_mesh
{
    std::string name;
    std::vector<imported_vertex> vertices;
    std::vector<uint32_t> indices;
    uint32_t material = 0;
    mat4 local_transform = mat4(1);
    bool has_normals = false;
    bool has_tangents = false;
    bool has_uv = false;
    bool reverse_orientation = false;
    vec3 emission = vec3(0);
    bool emissive = false;
    imported_source_location source;
};

struct imported_object
{
    std::string name;
    std::vector<uint32_t> meshes;
    imported_source_location source;
};

struct imported_instance
{
    std::string name;
    uint32_t object = 0;
    mat4 transform = mat4(1);
    imported_source_location source;
};

struct imported_point_light
{
    enum class kind { POINT, SPOT };
    kind type = kind::POINT;
    vec3 intensity = vec3(1);
    vec3 from = vec3(0);
    vec3 to = vec3(0, 0, 1);
    float cone_angle = 30.0f;
    float cone_delta = 5.0f;
    float radius = 0.0f;
    std::string name;
    imported_source_location source;
};

struct imported_directional_light
{
    vec3 radiance = vec3(1);
    vec3 direction = vec3(0, 0, 1);
    imported_source_location source;
};

struct imported_environment
{
    enum class projection { LAT_LONG, EQUAL_AREA };

    bool present = false;
    std::string filename;
    vec3 radiance = vec3(1);
    mat4 environment_to_world = mat4(1);
    projection mapping = projection::LAT_LONG;
    bool require_square = false;
    imported_source_location source;
};

struct imported_camera
{
    enum class fov_axis { VERTICAL, HORIZONTAL, DIAGONAL, SMALLER, LARGER };

    bool present = false;
    float fov_degrees = 90.0f;
    fov_axis axis = fov_axis::VERTICAL;
    float near_clip = 0.01f;
    float far_clip = std::numeric_limits<float>::infinity();
    mat4 camera_from_world = mat4(1);
    imported_source_location source;
};

struct imported_scene
{
    std::vector<imported_texture> textures;
    std::vector<imported_material> materials;
    std::vector<imported_mesh> meshes;
    std::vector<uint32_t> world_meshes;
    std::vector<imported_object> objects;
    std::vector<imported_instance> instances;
    std::vector<imported_point_light> point_lights;
    std::vector<imported_directional_light> directional_lights;
    imported_environment environment;
    imported_camera camera;
    std::vector<std::string> warnings;
};

}

#endif
