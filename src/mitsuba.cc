#include "mitsuba.hh"
#include "imported_scene_loader.hh"
#include "log.hh"

#include <assimp/Importer.hpp>
#include <assimp/config.h>
#include <assimp/postprocess.h>
#include <assimp/scene.h>
#include <pugixml.hpp>

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <limits>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <unordered_map>
#include <unordered_set>

namespace fs = std::filesystem;

namespace tr::mitsuba
{
namespace
{

constexpr uint32_t NO_INDEX = std::numeric_limits<uint32_t>::max();

std::string lower(std::string value)
{
    std::transform(value.begin(), value.end(), value.begin(),
        [](unsigned char c){ return char(std::tolower(c)); });
    return value;
}

std::string read_text_file(const fs::path& path)
{
    std::ifstream input(path, std::ios::binary);
    if(!input)
        throw std::runtime_error("Unable to open XML file '" + path.string() + "'.");
    return std::string(std::istreambuf_iterator<char>(input),
        std::istreambuf_iterator<char>());
}

fs::path normalized(const fs::path& path)
{
    std::error_code error;
    fs::path result = fs::weakly_canonical(path, error);
    return error ? fs::absolute(path).lexically_normal() : result;
}

struct document_context
{
    fs::path path;
    std::string text;
    pugi::xml_document document;
    std::vector<std::string> include_stack;
};

imported_source_location location(const document_context& context, pugi::xml_node node)
{
    ptrdiff_t raw_offset = node ? node.offset_debug() : 0;
    size_t offset = raw_offset < 0 ? 0 : std::min<size_t>(
        size_t(raw_offset), context.text.size());
    uint32_t line = 1, column = 1;
    for(size_t i = 0; i < offset; ++i)
    {
        if(context.text[i] == '\n') { ++line; column = 1; }
        else ++column;
    }
    return {context.path.string(), line, column, context.include_stack};
}

[[noreturn]] void fail(
    const document_context& context,
    pugi::xml_node node,
    const std::string& message
){
    imported_scene_error(location(context, node), message);
}

bool finite(const vec3& value)
{
    return std::isfinite(value.x) && std::isfinite(value.y) &&
        std::isfinite(value.z);
}

bool finite(const mat4& value)
{
    for(int column = 0; column < 4; ++column)
    for(int row = 0; row < 4; ++row)
        if(!std::isfinite(value[column][row])) return false;
    return true;
}

class parser
{
public:
    explicit parser(const std::string& path): root_file(normalized(path)) {}

    imported_scene run()
    {
        process_file(root_file, {}, true);
        if(!output.camera.present)
            imported_scene_error({root_file.string(), 1, 1, {}},
                "Mitsuba scene must contain one perspective sensor.");
        return std::move(output);
    }

private:
    std::string expand(
        const document_context& context,
        pugi::xml_node node,
        std::string value
    ) const {
        for(unsigned pass = 0; pass < 32; ++pass)
        {
            bool changed = false;
            std::string result;
            for(size_t i = 0; i < value.size();)
            {
                if(value[i] != '$')
                {
                    result.push_back(value[i++]);
                    continue;
                }
                size_t begin = ++i;
                while(i < value.size() &&
                    (std::isalnum(static_cast<unsigned char>(value[i])) || value[i] == '_'))
                    ++i;
                if(begin == i) fail(context, node, "Invalid empty default-variable reference.");
                std::string name = value.substr(begin, i - begin);
                auto it = defaults.find(name);
                if(it == defaults.end())
                    fail(context, node, "Unknown default variable '$" + name + "'.");
                result += it->second;
                changed = true;
            }
            value = std::move(result);
            if(!changed) return value;
        }
        fail(context, node, "Default-variable expansion exceeds 32 substitutions.");
    }

    std::string attribute(
        const document_context& context,
        pugi::xml_node node,
        const char* name,
        const std::string& fallback = {}
    ) const {
        pugi::xml_attribute value = node.attribute(name);
        return value ? expand(context, node, value.value()) : fallback;
    }

    std::string required_attribute(
        const document_context& context,
        pugi::xml_node node,
        const char* name
    ) const {
        if(!node.attribute(name))
            fail(context, node, "Element <" + std::string(node.name()) +
                "> requires attribute '" + name + "'.");
        return attribute(context, node, name);
    }

    void check_attributes(
        const document_context& context,
        pugi::xml_node node,
        std::initializer_list<const char*> allowed
    ) const {
        std::unordered_set<std::string> names;
        for(const char* value: allowed) names.emplace(value);
        for(pugi::xml_attribute value: node.attributes())
            if(names.find(value.name()) == names.end())
                fail(context, node, "Unsupported attribute '" +
                    std::string(value.name()) + "' on <" + node.name() + ">.");
    }

    double number(
        const document_context& context,
        pugi::xml_node node,
        const std::string& value,
        const std::string& what
    ) const {
        char* end = nullptr;
        errno = 0;
        double result = std::strtod(value.c_str(), &end);
        while(end && std::isspace(static_cast<unsigned char>(*end))) ++end;
        if(errno == ERANGE || !end || end == value.c_str() || *end || !std::isfinite(result))
            fail(context, node, what + " must be a finite number, got '" + value + "'.");
        return result;
    }

    std::vector<double> numbers(
        const document_context& context,
        pugi::xml_node node,
        std::string value,
        const std::string& what
    ) const {
        std::replace(value.begin(), value.end(), ',', ' ');
        std::istringstream input(value);
        std::vector<double> result;
        std::string token;
        while(input >> token) result.push_back(number(context, node, token, what));
        if(result.empty()) fail(context, node, what + " may not be empty.");
        return result;
    }

    bool boolean_value(
        const document_context& context,
        pugi::xml_node node,
        const std::string& value
    ) const {
        std::string normalized_value = lower(value);
        if(normalized_value == "true") return true;
        if(normalized_value == "false") return false;
        fail(context, node, "Boolean value must be true or false, got '" + value + "'.");
    }

    pugi::xml_node named_child(
        const document_context& context,
        pugi::xml_node parent,
        const std::string& parameter
    ) const {
        pugi::xml_node result;
        for(pugi::xml_node child: parent.children())
        {
            if(child.type() != pugi::node_element) continue;
            if(attribute(context, child, "name") != parameter) continue;
            if(result) fail(context, child, "Duplicate parameter '" + parameter + "'.");
            result = child;
        }
        return result;
    }

    float float_parameter(
        const document_context& context,
        pugi::xml_node parent,
        const std::string& name,
        float fallback
    ) const {
        pugi::xml_node child = named_child(context, parent, name);
        if(!child) return fallback;
        if(std::string(child.name()) != "float")
            fail(context, child, "Parameter '" + name + "' must be a <float>.");
        check_attributes(context, child, {"name", "value"});
        return float(number(context, child, required_attribute(context, child, "value"),
            "Parameter '" + name + "'"));
    }

    bool bool_parameter(
        const document_context& context,
        pugi::xml_node parent,
        const std::string& name,
        bool fallback
    ) const {
        pugi::xml_node child = named_child(context, parent, name);
        if(!child) return fallback;
        if(std::string(child.name()) != "boolean")
            fail(context, child, "Parameter '" + name + "' must be a <boolean>.");
        check_attributes(context, child, {"name", "value"});
        return boolean_value(context, child,
            required_attribute(context, child, "value"));
    }

    std::string string_parameter(
        const document_context& context,
        pugi::xml_node parent,
        const std::string& name,
        const std::string& fallback = {}
    ) const {
        pugi::xml_node child = named_child(context, parent, name);
        if(!child) return fallback;
        if(std::string(child.name()) != "string")
            fail(context, child, "Parameter '" + name + "' must be a <string>.");
        check_attributes(context, child, {"name", "value"});
        return required_attribute(context, child, "value");
    }

    vec3 vector_value(
        const document_context& context,
        pugi::xml_node node,
        const std::string& what
    ) const {
        if(node.attribute("value"))
        {
            std::vector<double> values = numbers(context, node,
                attribute(context, node, "value"), what);
            if(values.size() != 3) fail(context, node, what + " requires three values.");
            return vec3(values[0], values[1], values[2]);
        }
        if(node.attribute("x") && node.attribute("y") && node.attribute("z"))
            return vec3(
                number(context, node, attribute(context, node, "x"), what),
                number(context, node, attribute(context, node, "y"), what),
                number(context, node, attribute(context, node, "z"), what));
        fail(context, node, what + " requires value=\"x,y,z\" or x/y/z attributes.");
    }

    vec3 rgb_parameter(
        const document_context& context,
        pugi::xml_node parent,
        const std::string& name,
        vec3 fallback,
        bool* found = nullptr
    ) const {
        pugi::xml_node child = named_child(context, parent, name);
        if(found) *found = bool(child);
        if(!child) return fallback;
        if(std::string(child.name()) != "rgb")
            fail(context, child, "Parameter '" + name + "' must be an RGB value.");
        check_attributes(context, child, {"name", "value"});
        return vector_value(context, child, "RGB parameter '" + name + "'");
    }

    vec3 constant_rgb_parameter(
        const document_context& context,
        pugi::xml_node parent,
        const std::string& name,
        vec3 fallback,
        bool* found = nullptr
    ) const {
        pugi::xml_node child = named_child(context, parent, name);
        if(found) *found = bool(child);
        if(!child) return fallback;
        if(std::string(child.name()) == "rgb")
        {
            check_attributes(context, child, {"name", "value"});
            return vector_value(context, child, "Parameter '" + name + "'");
        }
        if(std::string(child.name()) == "float")
        {
            check_attributes(context, child, {"name", "value"});
            return vec3(float(number(context, child,
                required_attribute(context, child, "value"),
                "Parameter '" + name + "'")));
        }
        fail(context, child, "Parameter '" + name + "' must be a constant float or RGB value.");
    }

    vec3 point_parameter(
        const document_context& context,
        pugi::xml_node parent,
        const std::string& name,
        vec3 fallback
    ) const {
        pugi::xml_node child = named_child(context, parent, name);
        if(!child) return fallback;
        if(std::string(child.name()) != "point")
            fail(context, child, "Parameter '" + name + "' must be a <point>.");
        check_attributes(context, child, {"name", "value", "x", "y", "z"});
        return vector_value(context, child, "Point parameter '" + name + "'");
    }

    mat4 parse_transform(const document_context& context, pugi::xml_node transform) const
    {
        check_attributes(context, transform, {"name"});
        mat4 result(1.0f);
        for(pugi::xml_node child: transform.children())
        {
            if(child.type() != pugi::node_element) continue;
            std::string type = lower(child.name());
            mat4 operation(1.0f);
            if(type == "matrix")
            {
                check_attributes(context, child, {"value"});
                std::vector<double> value = numbers(context, child,
                    required_attribute(context, child, "value"), "Transform matrix");
                if(value.size() != 16)
                    fail(context, child, "Transform matrix requires 16 row-major values.");
                for(int row = 0; row < 4; ++row)
                for(int column = 0; column < 4; ++column)
                    operation[column][row] = float(value[row * 4 + column]);
                if(std::abs(operation[0][3]) > 1e-6f ||
                    std::abs(operation[1][3]) > 1e-6f ||
                    std::abs(operation[2][3]) > 1e-6f ||
                    std::abs(operation[3][3] - 1.0f) > 1e-6f)
                    fail(context, child, "Projective transforms are not supported.");
            }
            else if(type == "translate" || type == "scale")
            {
                check_attributes(context, child, {"value", "x", "y", "z"});
                vec3 value = vector_value(context, child, type + " transform");
                operation = type == "translate" ? glm::translate(mat4(1), value) :
                    glm::scale(mat4(1), value);
            }
            else if(type == "rotate")
            {
                check_attributes(context, child, {"angle", "x", "y", "z"});
                vec3 axis(
                    number(context, child, attribute(context, child, "x", "0"), "Rotation axis"),
                    number(context, child, attribute(context, child, "y", "0"), "Rotation axis"),
                    number(context, child, attribute(context, child, "z", "0"), "Rotation axis"));
                if(length2(axis) < 1e-20f) fail(context, child, "Rotation axis may not be zero.");
                float angle = float(number(context, child,
                    required_attribute(context, child, "angle"), "Rotation angle"));
                operation = glm::rotate(mat4(1), glm::radians(angle), normalize(axis));
            }
            else if(type == "lookat")
            {
                check_attributes(context, child, {"origin", "target", "up"});
                pugi::xml_attribute origin_attr = child.attribute("origin");
                pugi::xml_attribute target_attr = child.attribute("target");
                if(!origin_attr || !target_attr)
                    fail(context, child, "lookat requires origin and target attributes.");
                auto parse_attribute_vector = [&](const char* name, vec3 fallback){
                    if(!child.attribute(name)) return fallback;
                    std::vector<double> values = numbers(context, child,
                        attribute(context, child, name), std::string("lookat ") + name);
                    if(values.size() != 3)
                        fail(context, child, std::string("lookat ") + name + " requires three values.");
                    return vec3(values[0], values[1], values[2]);
                };
                vec3 origin = parse_attribute_vector("origin", vec3(0));
                vec3 target = parse_attribute_vector("target", vec3(0, 0, 1));
                vec3 up = parse_attribute_vector("up", vec3(0, 1, 0));
                vec3 forward = target - origin;
                if(length2(forward) < 1e-20f || length2(up) < 1e-20f)
                    fail(context, child, "Degenerate lookat vectors.");
                forward = normalize(forward);
                vec3 right = cross(normalize(up), forward);
                if(length2(right) < 1e-20f) fail(context, child, "lookat up is parallel to view direction.");
                right = normalize(right);
                vec3 corrected_up = normalize(cross(forward, right));
                operation[0] = vec4(right, 0);
                operation[1] = vec4(corrected_up, 0);
                operation[2] = vec4(forward, 0);
                operation[3] = vec4(origin, 1);
            }
            else fail(context, child, "Unsupported transform operation <" + type + ">.");

            // Mitsuba composes transform children by left multiplication.
            result = operation * result;
        }
        if(!finite(result)) fail(context, transform, "Transform contains non-finite values.");
        return result;
    }

    mat4 transform_parameter(
        const document_context& context,
        pugi::xml_node parent,
        const std::string& name,
        mat4 fallback = mat4(1)
    ) const {
        pugi::xml_node child = named_child(context, parent, name);
        if(!child) return fallback;
        if(std::string(child.name()) != "transform")
            fail(context, child, "Parameter '" + name + "' must be a <transform>.");
        return parse_transform(context, child);
    }

    fs::path resolve_asset(
        const document_context& context,
        pugi::xml_node node,
        const std::string& requested
    ) const {
        fs::path value(requested);
        if(value.is_absolute()) return normalized(value);
        fs::path local = normalized(context.path.parent_path() / value);
        if(fs::exists(local)) return local;
        for(const fs::path& search: search_paths)
        {
            fs::path candidate = normalized(search / value);
            if(fs::exists(candidate)) return candidate;
        }
        (void)node;
        return local;
    }

    uint32_t parse_bitmap(
        const document_context& context,
        pugi::xml_node node,
        const std::string& semantic_name
    ) {
        check_attributes(context, node, {"name", "type", "id"});
        if(lower(required_attribute(context, node, "type")) != "bitmap")
            fail(context, node, "Only bitmap textures are supported.");
        if(semantic_name != "reflectance" && semantic_name != "diffuse_reflectance" &&
            semantic_name != "specular_reflectance")
            fail(context, node, "Bitmap textures are supported only for reflectance parameters.");

        imported_texture texture;
        texture.name = attribute(context, node, "id", semantic_name);
        texture.type = imported_texture::kind::IMAGEMAP;
        std::string filename = string_parameter(context, node, "filename");
        if(filename.empty()) fail(context, node, "bitmap texture requires filename.");
        texture.filename = resolve_asset(context, node, filename).string();
        std::string filter = lower(string_parameter(context, node, "filter_type", "bilinear"));
        if(filter == "nearest") texture.filtering = imported_texture::filter::POINT;
        else if(filter == "bilinear") texture.filtering = imported_texture::filter::BILINEAR;
        else fail(context, node, "bitmap filter_type must be nearest or bilinear.");
        std::string wrap = lower(string_parameter(context, node, "wrap_mode", "repeat"));
        if(wrap == "repeat") texture.wrapping = imported_texture::wrap::REPEAT;
        else if(wrap == "mirror") texture.wrapping = imported_texture::wrap::MIRROR;
        else if(wrap == "clamp") texture.wrapping = imported_texture::wrap::CLAMP;
        else fail(context, node, "bitmap wrap_mode must be repeat, mirror, or clamp.");
        if(bool_parameter(context, node, "raw", false))
            fail(context, node, "raw=true bitmap encoding is not supported for reflectance textures.");
        texture.srgb = true;
        texture.source = location(context, node);

        for(pugi::xml_node child: node.children())
        {
            if(child.type() != pugi::node_element) continue;
            std::string name = attribute(context, child, "name");
            if(std::string(child.name()) == "transform" && name == "to_uv")
                fail(context, child, "bitmap to_uv transforms are not supported.");
            if((std::string(child.name()) == "string" &&
                (name == "filename" || name == "filter_type" || name == "wrap_mode")) ||
               (std::string(child.name()) == "boolean" && name == "raw")) continue;
            fail(context, child, "Unsupported bitmap parameter '" + name + "'.");
        }

        uint32_t result = uint32_t(output.textures.size());
        output.textures.push_back(std::move(texture));
        return result;
    }

    struct color_parameter
    {
        vec3 factor = vec3(1);
        uint32_t texture = NO_INDEX;
    };

    color_parameter read_color(
        const document_context& context,
        pugi::xml_node parent,
        const std::string& name,
        vec3 fallback
    ) {
        pugi::xml_node child = named_child(context, parent, name);
        if(!child) return {fallback, NO_INDEX};
        std::string type = lower(child.name());
        if(type == "rgb")
        {
            check_attributes(context, child, {"name", "value"});
            return {vector_value(context, child, "RGB parameter '" + name + "'"), NO_INDEX};
        }
        if(type == "texture") return {vec3(1), parse_bitmap(context, child, name)};
        if(type == "ref")
        {
            check_attributes(context, child, {"name", "id"});
            std::string id = resolve_alias(required_attribute(context, child, "id"));
            auto it = texture_ids.find(id);
            if(it == texture_ids.end()) fail(context, child, "Unknown texture reference '" + id + "'.");
            return {vec3(1), it->second};
        }
        if(type == "spectrum" || type == "srgb")
            fail(context, child, "Only RGB color values are supported.");
        fail(context, child, "Parameter '" + name + "' must be RGB, bitmap texture, or texture ref.");
    }

    imported_material parse_bsdf_value(
        const document_context& context,
        pugi::xml_node node,
        const std::string& fallback_name
    ) {
        check_attributes(context, node, {"type", "id", "name"});
        std::string type = lower(required_attribute(context, node, "type"));
        if(type == "twosided")
        {
            pugi::xml_node nested;
            for(pugi::xml_node child: node.children())
            {
                if(child.type() != pugi::node_element) continue;
                if(std::string(child.name()) != "bsdf")
                    fail(context, child, "twosided accepts exactly one nested BSDF.");
                if(nested) fail(context, child, "twosided accepts only one nested BSDF.");
                nested = child;
            }
            if(!nested) fail(context, node, "twosided requires one nested BSDF.");
            imported_material result = parse_bsdf_value(context, nested, fallback_name);
            result.double_sided = true;
            result.name = attribute(context, node, "id", fallback_name);
            result.source = location(context, node);
            return result;
        }

        imported_material result;
        result.name = attribute(context, node, "id", fallback_name);
        result.double_sided = false;
        result.source = location(context, node);
        std::unordered_set<std::string> accepted;

        if(type == "diffuse")
        {
            result.type = imported_material::kind::DIFFUSE;
            color_parameter reflectance = read_color(context, node, "reflectance", vec3(0.5f));
            result.albedo = reflectance.factor;
            result.albedo_texture = reflectance.texture;
            result.metallic = 0;
            result.roughness = 1;
            accepted = {"reflectance"};
        }
        else if(type == "roughplastic")
        {
            result.type = imported_material::kind::DIFFUSE;
            color_parameter diffuse = read_color(context, node, "diffuse_reflectance", vec3(0.5f));
            result.albedo = diffuse.factor;
            result.albedo_texture = diffuse.texture;
            float alpha = float_parameter(context, node, "alpha", 0.1f);
            if(!(alpha > 0 && alpha <= 1)) fail(context, node, "roughplastic alpha must be in (0,1].");
            result.roughness = std::sqrt(alpha);
            float int_ior = float_parameter(context, node, "int_ior", 1.49f);
            float ext_ior = float_parameter(context, node, "ext_ior", 1.000277f);
            if(int_ior <= 0 || ext_ior <= 0) fail(context, node, "roughplastic IOR values must be positive.");
            result.ior = int_ior / ext_ior;
            std::string distribution = lower(string_parameter(context, node, "distribution", "beckmann"));
            if(distribution == "beckmann")
                output.warnings.push_back("Mitsuba Beckmann microfacets are approximated with GGX using the same alpha.");
            else if(distribution != "ggx")
                fail(context, node, "roughplastic distribution must be beckmann or ggx.");
            bool nonlinear = bool_parameter(context, node, "nonlinear", false);
            output.warnings.push_back("Mitsuba roughplastic is approximated by Tauray's single-layer dielectric material model.");
            if(nonlinear)
                output.warnings.push_back("Mitsuba roughplastic nonlinear diffuse compensation is not represented.");
            accepted = {"diffuse_reflectance", "alpha", "int_ior", "ext_ior", "distribution", "nonlinear"};
        }
        else if(type == "roughconductor")
        {
            result.type = imported_material::kind::CONDUCTOR;
            bool eta_found = false, k_found = false;
            vec3 eta = rgb_parameter(context, node, "eta", vec3(0), &eta_found);
            vec3 k = rgb_parameter(context, node, "k", vec3(0), &k_found);
            if(!eta_found || !k_found)
                fail(context, node, "roughconductor requires RGB eta and k values.");
            vec3 one(1);
            vec3 f0 = ((eta - one) * (eta - one) + k * k) /
                ((eta + one) * (eta + one) + k * k);
            color_parameter specular = read_color(
                context, node, "specular_reflectance", vec3(1));
            result.albedo = f0 * specular.factor;
            result.albedo_texture = specular.texture;
            result.metallic = 1;
            float alpha = float_parameter(context, node, "alpha", 0.1f);
            if(!(alpha > 0 && alpha <= 1)) fail(context, node, "roughconductor alpha must be in (0,1].");
            result.roughness = std::sqrt(alpha);
            std::string distribution = lower(string_parameter(context, node, "distribution", "beckmann"));
            if(distribution == "beckmann")
                output.warnings.push_back("Mitsuba Beckmann microfacets are approximated with GGX using the same alpha.");
            else if(distribution != "ggx")
                fail(context, node, "roughconductor distribution must be beckmann or ggx.");
            output.warnings.push_back("Mitsuba roughconductor is approximated by Tauray's metallic Fresnel-F0 material model.");
            accepted = {"eta", "k", "specular_reflectance", "alpha", "distribution"};
        }
        else if(type == "dielectric")
        {
            result.type = imported_material::kind::DIELECTRIC;
            result.albedo = vec3(1);
            result.metallic = 0;
            result.roughness = 0;
            result.transmittance = 1;
            float int_ior = float_parameter(context, node, "int_ior", 1.5046f);
            float ext_ior = float_parameter(context, node, "ext_ior", 1.000277f);
            if(int_ior <= 0 || ext_ior <= 0) fail(context, node, "dielectric IOR values must be positive.");
            result.ior = int_ior / ext_ior;
            accepted = {"int_ior", "ext_ior"};
        }
        else fail(context, node, "Unsupported Mitsuba BSDF plugin '" + type + "'.");

        for(pugi::xml_node child: node.children())
        {
            if(child.type() != pugi::node_element) continue;
            std::string name = attribute(context, child, "name");
            if(accepted.find(name) != accepted.end()) continue;
            fail(context, child, "Unsupported parameter '" + name + "' for " + type + " BSDF.");
        }
        return result;
    }

    void parse_top_level_bsdf(const document_context& context, pugi::xml_node node)
    {
        std::string id = required_attribute(context, node, "id");
        if(material_ids.find(id) != material_ids.end())
            fail(context, node, "Duplicate BSDF id '" + id + "'.");
        imported_material material = parse_bsdf_value(context, node, id);
        uint32_t index = uint32_t(output.materials.size());
        output.materials.push_back(std::move(material));
        material_ids[id] = index;
    }

    std::string resolve_alias(std::string id) const
    {
        std::unordered_set<std::string> seen;
        while(true)
        {
            auto it = aliases.find(id);
            if(it == aliases.end()) return id;
            if(!seen.insert(id).second) return id;
            id = it->second;
        }
    }

    uint32_t shape_material(
        const document_context& context,
        pugi::xml_node shape,
        bool required
    ) {
        std::optional<uint32_t> result;
        for(pugi::xml_node child: shape.children())
        {
            if(child.type() != pugi::node_element) continue;
            std::string tag = lower(child.name());
            if(tag == "ref" &&
                (attribute(context, child, "name").empty() ||
                 attribute(context, child, "name") == "bsdf"))
            {
                check_attributes(context, child, {"id", "name"});
                std::string id = resolve_alias(required_attribute(context, child, "id"));
                auto it = material_ids.find(id);
                if(it == material_ids.end()) fail(context, child, "Unknown BSDF reference '" + id + "'.");
                if(result) fail(context, child, "Shape has more than one BSDF.");
                result = it->second;
            }
            else if(tag == "bsdf")
            {
                if(result) fail(context, child, "Shape has more than one BSDF.");
                imported_material material = parse_bsdf_value(context, child,
                    attribute(context, shape, "id", "inline") + " material");
                result = uint32_t(output.materials.size());
                output.materials.push_back(std::move(material));
            }
        }
        if(!result && required) fail(context, shape, "OBJ shape requires one XML BSDF or BSDF ref.");
        return result.value_or(NO_INDEX);
    }

    void parse_medium(
        const document_context& context,
        pugi::xml_node node,
        const imported_material& material
    ) {
        check_attributes(context, node, {"type", "name", "id"});
        if(attribute(context, node, "name") != "interior")
            fail(context, node, "Only an interior medium is supported.");
        if(lower(required_attribute(context, node, "type")) != "homogeneous")
            fail(context, node, "Only homogeneous pure-absorption media are supported.");
        if(material.type != imported_material::kind::DIELECTRIC)
            fail(context, node, "Interior medium is supported only on dielectric shapes.");
        vec3 albedo = constant_rgb_parameter(context, node, "albedo", vec3(0));
        if(any(greaterThan(abs(albedo), vec3(1e-7f))))
            fail(context, node, "Scattering homogeneous media (nonzero albedo) are not supported.");
        bool sigma_found = false;
        vec3 sigma_t = constant_rgb_parameter(
            context, node, "sigma_t", vec3(1), &sigma_found);
        if(!sigma_found || any(lessThan(sigma_t, vec3(0))))
            fail(context, node, "Pure-absorption medium requires nonnegative constant RGB sigma_t.");
        float scale = float_parameter(context, node, "scale", 1.0f);
        if(scale < 0) fail(context, node, "Medium scale must be nonnegative.");
        for(pugi::xml_node child: node.children())
        {
            if(child.type() != pugi::node_element) continue;
            std::string name = attribute(context, child, "name");
            if(name == "albedo" || name == "sigma_t" || name == "scale") continue;
            fail(context, child, "Unsupported homogeneous medium parameter '" + name + "'.");
        }
        output.warnings.push_back(
            "Mitsuba homogeneous pure absorption is validated but ignored; glass attenuation will differ.");
    }

    void validate_mesh(const document_context& context, pugi::xml_node node,
        const imported_mesh& mesh)
    {
        if(mesh.vertices.empty() || mesh.indices.empty())
            fail(context, node, "OBJ contains no triangle geometry.");
        if(mesh.indices.size() % 3 != 0)
            fail(context, node, "OBJ indices do not form triangles.");
        for(const imported_vertex& vertex: mesh.vertices)
            if(!finite(vec3(vertex.position)) ||
               (mesh.has_normals && !finite(vec3(vertex.normal))) ||
               !std::isfinite(vertex.uv.x) || !std::isfinite(vertex.uv.y))
                fail(context, node, "OBJ contains non-finite vertex data.");
        size_t degenerate_count = 0;
        for(size_t i = 0; i < mesh.indices.size(); i += 3)
        {
            uint32_t ia = mesh.indices[i], ib = mesh.indices[i + 1], ic = mesh.indices[i + 2];
            if(ia >= mesh.vertices.size() || ib >= mesh.vertices.size() || ic >= mesh.vertices.size())
                fail(context, node, "OBJ triangle index is out of range.");
            vec3 a = mesh.vertices[ia].position;
            vec3 b = mesh.vertices[ib].position;
            vec3 c = mesh.vertices[ic].position;
            if(length2(cross(b - a, c - a)) < 1e-24f)
                ++degenerate_count;
        }
        if(degenerate_count != 0)
            output.warnings.push_back(
                "Mitsuba OBJ contains degenerate triangles; they are preserved to retain source topology.");
    }

    void import_obj(
        const document_context& context,
        pugi::xml_node node,
        const fs::path& filename,
        uint32_t material,
        const mat4& to_world,
        bool face_normals,
        bool flip_tex_coords
    ) {
        Assimp::Importer importer;
        unsigned flags = aiProcess_Triangulate | aiProcess_SortByPType |
            aiProcess_ValidateDataStructure | aiProcess_CalcTangentSpace;
        if(face_normals)
        {
            importer.SetPropertyInteger(AI_CONFIG_PP_RVC_FLAGS,
                aiComponent_NORMALS | aiComponent_TANGENTS_AND_BITANGENTS);
            flags |= aiProcess_RemoveComponent | aiProcess_GenNormals;
        }
        else flags |= aiProcess_GenSmoothNormals;

        const aiScene* scene = importer.ReadFile(filename.string(), flags);
        if(!scene)
            fail(context, node, "Failed to load OBJ '" + filename.string() + "': " +
                importer.GetErrorString());
        if(scene->mNumMeshes == 0)
            fail(context, node, "OBJ contains no meshes: '" + filename.string() + "'.");

        std::string shape_name = attribute(context, node, "id", filename.stem().string());
        for(unsigned mesh_index = 0; mesh_index < scene->mNumMeshes; ++mesh_index)
        {
            const aiMesh* source = scene->mMeshes[mesh_index];
            imported_mesh mesh;
            mesh.name = shape_name;
            if(scene->mNumMeshes > 1) mesh.name += " mesh " + std::to_string(mesh_index);
            mesh.material = material;
            mesh.local_transform = to_world;
            mesh.source = location(context, node);
            mesh.has_normals = source->HasNormals();
            mesh.has_uv = source->HasTextureCoords(0);
            mesh.has_tangents = source->HasTangentsAndBitangents();
            mesh.vertices.resize(source->mNumVertices);
            for(unsigned i = 0; i < source->mNumVertices; ++i)
            {
                imported_vertex& vertex = mesh.vertices[i];
                vertex.position = pvec3(source->mVertices[i].x,
                    source->mVertices[i].y, source->mVertices[i].z);
                if(mesh.has_normals)
                    vertex.normal = pvec3(source->mNormals[i].x,
                        source->mNormals[i].y, source->mNormals[i].z);
                if(mesh.has_uv)
                {
                    float v = source->mTextureCoords[0][i].y;
                    vertex.uv = pvec2(source->mTextureCoords[0][i].x,
                        flip_tex_coords ? 1.0f - v : v);
                }
                if(mesh.has_tangents)
                {
                    vec3 normal(source->mNormals[i].x, source->mNormals[i].y, source->mNormals[i].z);
                    vec3 tangent(source->mTangents[i].x, source->mTangents[i].y, source->mTangents[i].z);
                    vec3 bitangent(source->mBitangents[i].x, source->mBitangents[i].y, source->mBitangents[i].z);
                    float handedness = dot(cross(normal, tangent), bitangent) < 0 ? -1.0f : 1.0f;
                    vertex.tangent = pvec4(tangent, handedness);
                }
            }
            mesh.indices.reserve(source->mNumFaces * 3);
            for(unsigned i = 0; i < source->mNumFaces; ++i)
            {
                const aiFace& face = source->mFaces[i];
                if(face.mNumIndices != 3)
                    fail(context, node, "Only triangular OBJ faces are supported.");
                mesh.indices.insert(mesh.indices.end(), face.mIndices, face.mIndices + 3);
            }
            validate_mesh(context, node, mesh);
            uint32_t index = uint32_t(output.meshes.size());
            output.meshes.push_back(std::move(mesh));
            output.world_meshes.push_back(index);
        }
    }

    void parse_obj_shape(const document_context& context, pugi::xml_node node)
    {
        check_attributes(context, node, {"type", "id"});
        uint32_t material = shape_material(context, node, true);
        std::string filename_value = string_parameter(context, node, "filename");
        if(filename_value.empty()) fail(context, node, "OBJ shape requires filename.");
        fs::path filename = resolve_asset(context, node, filename_value);
        if(!fs::exists(filename)) fail(context, node, "OBJ file does not exist: '" + filename.string() + "'.");
        bool face_normals = bool_parameter(context, node, "face_normals", false);
        bool flip_tex_coords = bool_parameter(context, node, "flip_tex_coords", true);
        mat4 to_world = transform_parameter(context, node, "to_world");
        if(std::abs(determinant(mat3(to_world))) < 1e-12f)
            fail(context, node, "OBJ to_world transform must be nonsingular.");

        for(pugi::xml_node child: node.children())
        {
            if(child.type() != pugi::node_element) continue;
            std::string tag = lower(child.name());
            std::string name = attribute(context, child, "name");
            if((tag == "string" && name == "filename") ||
               (tag == "boolean" && (name == "face_normals" || name == "flip_tex_coords")) ||
               (tag == "transform" && name == "to_world") || tag == "bsdf" || tag == "ref")
                continue;
            if(tag == "medium")
            {
                parse_medium(context, child, output.materials.at(material));
                continue;
            }
            fail(context, child, "Unsupported OBJ shape child <" + tag + "> or parameter '" + name + "'.");
        }
        import_obj(context, node, filename, material, to_world, face_normals, flip_tex_coords);
    }

    void parse_sphere_light(const document_context& context, pugi::xml_node node)
    {
        check_attributes(context, node, {"type", "id"});
        uint32_t material_index = shape_material(context, node, false);
        if(material_index != NO_INDEX)
        {
            const imported_material& material = output.materials.at(material_index);
            if(material.type != imported_material::kind::DIFFUSE ||
               material.albedo_texture != imported_material::no_texture ||
               any(greaterThan(abs(material.albedo), vec3(1e-7f))))
                fail(context, node, "Emissive sphere accepts only no BSDF or a black diffuse BSDF.");
        }
        float radius = float_parameter(context, node, "radius", 1.0f);
        if(!(radius > 0)) fail(context, node, "Sphere radius must be positive.");
        vec3 center = point_parameter(context, node, "center", vec3(0));
        mat4 to_world = transform_parameter(context, node, "to_world");
        vec3 basis_scale(length(vec3(to_world[0])), length(vec3(to_world[1])),
            length(vec3(to_world[2])));
        if(any(lessThanEqual(basis_scale, vec3(0))) ||
           std::abs(basis_scale.x - basis_scale.y) > 1e-5f ||
           std::abs(basis_scale.x - basis_scale.z) > 1e-5f)
            fail(context, node, "Sphere to_world supports only rigid transforms and uniform scale.");
        mat3 basis(to_world);
        for(int i = 0; i < 3; ++i) basis[i] /= basis_scale[i];
        if(std::abs(dot(basis[0], basis[1])) > 1e-4f ||
           std::abs(dot(basis[0], basis[2])) > 1e-4f ||
           std::abs(dot(basis[1], basis[2])) > 1e-4f)
            fail(context, node, "Sphere to_world may not contain shear.");
        radius *= basis_scale.x;
        center = vec3(to_world * vec4(center, 1));

        pugi::xml_node emitter;
        for(pugi::xml_node child: node.children("emitter"))
        {
            if(emitter) fail(context, child, "Sphere may contain only one emitter.");
            emitter = child;
        }
        if(!emitter) fail(context, node, "Non-emissive spheres are not supported.");
        check_attributes(context, emitter, {"type", "id", "name"});
        if(lower(required_attribute(context, emitter, "type")) != "area")
            fail(context, emitter, "Sphere supports only an area emitter.");
        vec3 radiance = rgb_parameter(context, emitter, "radiance", vec3(1));
        for(pugi::xml_node child: emitter.children())
        {
            if(child.type() != pugi::node_element) continue;
            if(attribute(context, child, "name") == "radiance") continue;
            fail(context, child, "Unsupported area emitter parameter '" +
                attribute(context, child, "name") + "'.");
        }

        for(pugi::xml_node child: node.children())
        {
            if(child.type() != pugi::node_element) continue;
            std::string tag = lower(child.name());
            std::string name = attribute(context, child, "name");
            if((tag == "float" && name == "radius") ||
               (tag == "point" && name == "center") ||
               (tag == "transform" && name == "to_world") ||
               tag == "bsdf" || tag == "ref" || tag == "emitter") continue;
            fail(context, child, "Unsupported sphere child <" + tag + ">.");
        }

        imported_point_light light;
        light.type = imported_point_light::kind::POINT;
        light.from = center;
        light.radius = radius;
        light.intensity = radiance * (glm::pi<float>() * radius * radius);
        light.name = attribute(context, node, "id", "Mitsuba spherical area light");
        light.source = location(context, node);
        output.point_lights.push_back(light);
    }

    void parse_shape(const document_context& context, pugi::xml_node node)
    {
        std::string type = lower(required_attribute(context, node, "type"));
        if(type == "obj") parse_obj_shape(context, node);
        else if(type == "sphere") parse_sphere_light(context, node);
        else fail(context, node, "Unsupported Mitsuba shape plugin '" + type + "'.");
    }

    void parse_sensor(const document_context& context, pugi::xml_node node)
    {
        check_attributes(context, node, {"type", "id"});
        if(output.camera.present) fail(context, node, "Only one sensor is supported.");
        if(lower(required_attribute(context, node, "type")) != "perspective")
            fail(context, node, "Only a perspective sensor is supported.");
        imported_camera camera;
        camera.present = true;
        camera.fov_degrees = float_parameter(context, node, "fov", 30.0f);
        if(!(camera.fov_degrees > 0 && camera.fov_degrees < 180))
            fail(context, node, "Perspective fov must be between 0 and 180 degrees.");
        std::string axis = lower(string_parameter(context, node, "fov_axis", "x"));
        if(axis == "x") camera.axis = imported_camera::fov_axis::HORIZONTAL;
        else if(axis == "y") camera.axis = imported_camera::fov_axis::VERTICAL;
        else if(axis == "diagonal") camera.axis = imported_camera::fov_axis::DIAGONAL;
        else if(axis == "smaller") camera.axis = imported_camera::fov_axis::SMALLER;
        else if(axis == "larger") camera.axis = imported_camera::fov_axis::LARGER;
        else fail(context, node, "fov_axis must be x, y, diagonal, smaller, or larger.");
        camera.near_clip = float_parameter(context, node, "near_clip", 1e-2f);
        camera.far_clip = float_parameter(context, node, "far_clip", 1e4f);
        if(!(camera.near_clip > 0 && camera.far_clip > camera.near_clip))
            fail(context, node, "Perspective clip range must satisfy 0 < near_clip < far_clip.");
        mat4 camera_to_world = transform_parameter(context, node, "to_world");
        if(std::abs(determinant(mat3(camera_to_world))) < 1e-12f)
            fail(context, node, "Sensor to_world transform must be nonsingular.");
        camera.camera_from_world = inverse(camera_to_world);
        camera.source = location(context, node);
        output.camera = camera;

        for(pugi::xml_node child: node.children())
        {
            if(child.type() != pugi::node_element) continue;
            std::string tag = lower(child.name());
            std::string name = attribute(context, child, "name");
            if((tag == "float" && (name == "fov" || name == "near_clip" || name == "far_clip")) ||
               (tag == "string" && name == "fov_axis") ||
               (tag == "transform" && name == "to_world")) continue;
            if(tag == "sampler" || tag == "film" || tag == "rfilter")
            {
                output.warnings.push_back("Mitsuba " + tag +
                    " settings are ignored; Tauray command-line rendering settings remain authoritative.");
                continue;
            }
            fail(context, child, "Unsupported perspective sensor child <" + tag + ">.");
        }
    }

    void parse_default(const document_context& context, pugi::xml_node node)
    {
        check_attributes(context, node, {"name", "value"});
        std::string name = required_attribute(context, node, "name");
        std::string value = expand(context, node, required_attribute(context, node, "value"));
        defaults[name] = value;
    }

    void parse_alias(const document_context& context, pugi::xml_node node)
    {
        check_attributes(context, node, {"id", "as"});
        std::string source = required_attribute(context, node, "id");
        std::string destination = required_attribute(context, node, "as");
        if(aliases.find(destination) != aliases.end() ||
           material_ids.find(destination) != material_ids.end() ||
           texture_ids.find(destination) != texture_ids.end())
            fail(context, node, "Duplicate alias/id '" + destination + "'.");
        aliases[destination] = source;
    }

    void process_children(document_context& context, pugi::xml_node root)
    {
        for(pugi::xml_node node: root.children())
        {
            if(node.type() != pugi::node_element) continue;
            std::string tag = lower(node.name());
            if(tag == "default") parse_default(context, node);
            else if(tag == "path")
            {
                check_attributes(context, node, {"value"});
                fs::path path_value = required_attribute(context, node, "value");
                if(path_value.is_relative()) path_value = root_file.parent_path() / path_value;
                search_paths.push_back(normalized(path_value));
            }
            else if(tag == "include")
            {
                check_attributes(context, node, {"filename"});
                if(context.include_stack.size() >= 64)
                    fail(context, node, "Include nesting exceeds the maximum depth of 64.");
                fs::path include_path = resolve_asset(context, node,
                    required_attribute(context, node, "filename"));
                std::vector<std::string> stack = context.include_stack;
                imported_source_location include_location = location(context, node);
                stack.push_back(include_location.file + ":" +
                    std::to_string(include_location.line) + ":" +
                    std::to_string(include_location.column));
                process_file(include_path, std::move(stack), false);
            }
            else if(tag == "alias") parse_alias(context, node);
            else if(tag == "bsdf") parse_top_level_bsdf(context, node);
            else if(tag == "texture")
            {
                std::string id = required_attribute(context, node, "id");
                if(texture_ids.find(id) != texture_ids.end())
                    fail(context, node, "Duplicate texture id '" + id + "'.");
                texture_ids[id] = parse_bitmap(context, node, "reflectance");
            }
            else if(tag == "shape") parse_shape(context, node);
            else if(tag == "sensor") parse_sensor(context, node);
            else if(tag == "integrator" || tag == "sampler" || tag == "film" ||
                    tag == "rfilter")
                output.warnings.push_back("Mitsuba " + tag +
                    " settings are ignored; Tauray command-line rendering settings remain authoritative.");
            else fail(context, node, "Unsupported top-level Mitsuba element <" + tag + ">.");
        }
    }

    void process_file(
        const fs::path& requested,
        std::vector<std::string> include_stack,
        bool entry
    ) {
        fs::path path = normalized(requested);
        std::string key = lower(path.string());
        if(active_files.find(key) != active_files.end())
            imported_scene_error({path.string(), 1, 1, include_stack}, "Include cycle detected.");
        active_files.insert(key);

        document_context context;
        context.path = path;
        context.include_stack = std::move(include_stack);
        try { context.text = read_text_file(path); }
        catch(const std::exception& error)
        {
            active_files.erase(key);
            imported_scene_error({path.string(), 1, 1, context.include_stack}, error.what());
        }
        pugi::xml_parse_result parsed = context.document.load_buffer(
            context.text.data(), context.text.size(), pugi::parse_default);
        if(!parsed)
        {
            size_t offset = parsed.offset < 0 ? 0 : size_t(parsed.offset);
            uint32_t line = 1, column = 1;
            for(size_t i = 0; i < std::min(offset, context.text.size()); ++i)
            {
                if(context.text[i] == '\n') { ++line; column = 1; }
                else ++column;
            }
            active_files.erase(key);
            imported_scene_error({path.string(), line, column, context.include_stack},
                "XML parse error: " + std::string(parsed.description()));
        }
        pugi::xml_node root = context.document.document_element();
        if(!root || std::string(root.name()) != "scene")
        {
            active_files.erase(key);
            fail(context, root, "Mitsuba XML document root must be <scene>.");
        }
        check_attributes(context, root, {"version"});
        if(entry && !root.attribute("version"))
            fail(context, root, "Entry scene requires version=\"3.0.0\".");
        if(root.attribute("version") && attribute(context, root, "version") != "3.0.0")
            fail(context, root, "Only Mitsuba scene version 3.0.0 is supported.");
        process_children(context, root);
        active_files.erase(key);
    }

    fs::path root_file;
    imported_scene output;
    std::unordered_map<std::string, std::string> defaults;
    std::unordered_map<std::string, uint32_t> material_ids;
    std::unordered_map<std::string, uint32_t> texture_ids;
    std::unordered_map<std::string, std::string> aliases;
    std::unordered_set<std::string> active_files;
    std::vector<fs::path> search_paths;
};

} // namespace

bool is_scene_xml(const std::string& path)
{
    pugi::xml_document document;
    pugi::xml_parse_result result = document.load_file(path.c_str(), pugi::parse_default);
    return result && document.document_element() &&
        std::string(document.document_element().name()) == "scene";
}

imported_scene parse(const std::string& path)
{
    return parser(path).run();
}

} // namespace tr::mitsuba

namespace tr
{

scene_assets load_mitsuba(
    device_mask dev,
    scene& destination,
    const std::string& path,
    float output_aspect
){
    TR_LOG("Started loading restricted Mitsuba 3 scene from ", path);
    imported_scene imported = mitsuba::parse(path);
    imported_scene_load_options options;
    options.format_name = "Mitsuba 3";
    options.entity_prefix = "Mitsuba";
    options.output_aspect = output_aspect;
    return load_imported_scene(dev, destination, imported, options);
}

} // namespace tr
