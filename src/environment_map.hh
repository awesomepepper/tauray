#ifndef TAURAY_ENVIRONMENT_MAP_HH
#define TAURAY_ENVIRONMENT_MAP_HH
#include "texture.hh"
#include "transformable.hh"

namespace tr
{

vec3 equal_area_square_to_sphere(vec2 uv);
vec2 equal_area_sphere_to_square(vec3 direction);

class environment_map: public texture, public transformable
{
public:
    enum projection
    {
        LAT_LONG = 0,
        EQUAL_AREA = 1
    };

    environment_map(
        device_mask dev,
        const std::string& path,
        projection proj = LAT_LONG,
        vec3 factor = vec3(1.0f)
    );
    // Uniform environment light. The 1x1 texture stores white and radiance is
    // represented by factor, so it has an exactly uniform solid-angle PDF.
    environment_map(
        device_mask dev,
        vec3 factor,
        projection proj = EQUAL_AREA
    );

    void set_factor(vec3 factor);
    vec3 get_factor() const;

    projection get_projection() const;
    vk::Buffer get_alias_table(size_t device_index) const;

private:
    void generate_alias_table();

    vec3 factor;
    projection proj;

    double average_luminance;
    struct alias_table_entry
    {
        uint32_t alias_id;
        uint32_t probability;
        float pdf;
        float alias_pdf;
    };
    std::vector<alias_table_entry> alias_table;

    per_device<vkm<vk::Buffer>> alias_table_buffers;
};

}

#endif

