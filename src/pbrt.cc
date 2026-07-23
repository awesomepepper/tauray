#include "pbrt.hh"
#include "camera.hh"
#include "environment_map.hh"
#include "light.hh"
#include "log.hh"
#include "material.hh"
#include "mesh.hh"
#include "model.hh"
#include "sampler.hh"
#include "texture.hh"
#include "tinyply.h"

#include <zlib.h>
#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <unordered_map>
#include <unordered_set>
#include <variant>

namespace fs = std::filesystem;

namespace tr::pbrt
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

bool ends_with_ci(const std::string& value, const std::string& suffix)
{
    if(value.size() < suffix.size()) return false;
    return lower(value.substr(value.size() - suffix.size())) == lower(suffix);
}

std::string read_file(const fs::path& path)
{
    if(ends_with_ci(path.string(), ".gz"))
    {
        gzFile file = gzopen(path.string().c_str(), "rb");
        if(!file) throw std::runtime_error("Unable to open gzip file '" + path.string() + "'.");
        std::string result;
        char buffer[64 * 1024];
        int count = 0;
        while((count = gzread(file, buffer, int(sizeof(buffer)))) > 0)
            result.append(buffer, size_t(count));
        int zerror = Z_OK;
        const char* zmessage = gzerror(file, &zerror);
        std::string message = zmessage ? zmessage : "zlib error";
        gzclose(file);
        if(zerror != Z_OK && zerror != Z_STREAM_END)
            throw std::runtime_error("Failed to decompress '" + path.string() + "': " + message);
        return result;
    }

    std::ifstream file(path, std::ios::binary);
    if(!file) throw std::runtime_error("Unable to open file '" + path.string() + "'.");
    return std::string(std::istreambuf_iterator<char>(file), std::istreambuf_iterator<char>());
}

enum class token_kind { IDENTIFIER, STRING, NUMBER, LEFT_BRACKET, RIGHT_BRACKET, END };

struct token
{
    token_kind kind = token_kind::END;
    std::string text;
    double number = 0;
    imported_source_location source;
};

[[noreturn]] void fail(const imported_source_location& source, const std::string& message)
{
    std::ostringstream out;
    out << source.file << ':' << source.line << ':' << source.column << ": " << message;
    if(!source.include_stack.empty())
    {
        out << "\n  included from";
        for(auto it = source.include_stack.rbegin(); it != source.include_stack.rend(); ++it)
            out << "\n    " << *it;
    }
    throw std::runtime_error(out.str());
}

class lexer
{
public:
    lexer(std::string input, fs::path path, std::vector<std::string> include_stack)
    : input(std::move(input)), path(std::move(path)), include_stack(std::move(include_stack)) {}

    std::vector<token> run()
    {
        std::vector<token> result;
        while(true)
        {
            skip_space();
            imported_source_location source{path.string(), line, column, include_stack};
            if(offset == input.size())
            {
                result.push_back({token_kind::END, {}, 0, source});
                return result;
            }
            char c = input[offset];
            if(c == '[') { advance(); result.push_back({token_kind::LEFT_BRACKET, "[", 0, source}); continue; }
            if(c == ']') { advance(); result.push_back({token_kind::RIGHT_BRACKET, "]", 0, source}); continue; }
            if(c == '"') { result.push_back(read_string(source)); continue; }
            result.push_back(read_word(source));
        }
    }

private:
    void advance()
    {
        if(input[offset++] == '\n') { ++line; column = 1; }
        else ++column;
    }

    void skip_space()
    {
        while(offset < input.size())
        {
            unsigned char c = input[offset];
            if(std::isspace(c)) { advance(); continue; }
            if(c == '#')
            {
                while(offset < input.size() && input[offset] != '\n') advance();
                continue;
            }
            break;
        }
    }

    token read_string(const imported_source_location& source)
    {
        advance();
        std::string value;
        while(offset < input.size() && input[offset] != '"')
        {
            char c = input[offset];
            if(c == '\\')
            {
                advance();
                if(offset == input.size()) fail(source, "Unterminated escape in string.");
                c = input[offset];
                if(c == 'n') value.push_back('\n');
                else if(c == 't') value.push_back('\t');
                else value.push_back(c);
                advance();
            }
            else { value.push_back(c); advance(); }
        }
        if(offset == input.size()) fail(source, "Unterminated string.");
        advance();
        return {token_kind::STRING, std::move(value), 0, source};
    }

    token read_word(const imported_source_location& source)
    {
        size_t begin = offset;
        while(offset < input.size())
        {
            char c = input[offset];
            if(std::isspace(static_cast<unsigned char>(c)) || c == '[' || c == ']' || c == '#' || c == '"') break;
            advance();
        }
        if(begin == offset) fail(source, "Unexpected character.");
        std::string value = input.substr(begin, offset - begin);
        char* end = nullptr;
        double number = std::strtod(value.c_str(), &end);
        if(end == value.c_str() + value.size())
        {
            if(!std::isfinite(number)) fail(source,"PBRT numeric values must be finite.");
            return {token_kind::NUMBER, value, number, source};
        }
        return {token_kind::IDENTIFIER, value, 0, source};
    }

    std::string input;
    fs::path path;
    std::vector<std::string> include_stack;
    size_t offset = 0;
    uint32_t line = 1;
    uint32_t column = 1;
};

struct parameter
{
    std::string type;
    std::string name;
    std::vector<double> numbers;
    std::vector<std::string> strings;
    imported_source_location source;
    mutable bool used = false;
};

class parameters
{
public:
    void set(parameter value) { values[lower(value.name)] = std::move(value); }
    void merge_defaults(const parameters& defaults)
    {
        for(const auto& [name, value]: defaults.values)
            if(values.find(name) == values.end()) values[name] = value;
    }
    const parameter* find(const std::string& name) const
    {
        auto it = values.find(lower(name));
        if(it == values.end()) return nullptr;
        it->second.used = true;
        return &it->second;
    }
    void check_unused(const std::string& context, const std::unordered_set<std::string>& allowed = {}) const
    {
        for(const auto& [name, value]: values)
            if(!value.used && allowed.find(name) == allowed.end())
                fail(value.source, "Unsupported parameter '" + value.type + " " + value.name + "' for " + context + ".");
    }
    bool empty() const { return values.empty(); }

private:
    std::unordered_map<std::string, parameter> values;
};

class file_tokens
{
public:
    explicit file_tokens(std::vector<token> tokens): tokens(std::move(tokens)) {}
    const token& peek() const { return tokens[index]; }
    token take() { return tokens[index++]; }
    bool at_end() const { return peek().kind == token_kind::END; }

    token require(token_kind kind, const std::string& what)
    {
        token result = take();
        if(result.kind != kind) fail(result.source, "Expected " + what + ", got '" + result.text + "'.");
        return result;
    }

private:
    std::vector<token> tokens;
    size_t index = 0;
};

bool parameter_declaration(const token& tok)
{
    if(tok.kind != token_kind::STRING) return false;
    size_t space = tok.text.find_first_of(" \t");
    return space != std::string::npos && tok.text.find_first_not_of(" \t", space) != std::string::npos;
}

parameter read_parameter(file_tokens& tokens)
{
    token declaration = tokens.require(token_kind::STRING, "a quoted PBRT parameter declaration");
    size_t split = declaration.text.find_first_of(" \t");
    parameter result;
    result.type = lower(declaration.text.substr(0, split));
    size_t name_begin = declaration.text.find_first_not_of(" \t", split);
    result.name = declaration.text.substr(name_begin);
    result.source = declaration.source;

    bool bracketed = tokens.peek().kind == token_kind::LEFT_BRACKET;
    if(bracketed) tokens.take();
    do
    {
        const token& next = tokens.peek();
        if(bracketed && next.kind == token_kind::RIGHT_BRACKET) break;
        if(!bracketed && (!result.numbers.empty() || !result.strings.empty())) break;
        token value = tokens.take();
        if(value.kind == token_kind::NUMBER) result.numbers.push_back(value.number);
        else if(value.kind == token_kind::STRING || value.kind == token_kind::IDENTIFIER) result.strings.push_back(value.text);
        else fail(value.source, "Expected a PBRT parameter value.");
    } while(true);
    if(bracketed) tokens.require(token_kind::RIGHT_BRACKET, "']'");
    if(result.numbers.empty() && result.strings.empty()) fail(declaration.source, "Parameter array may not be empty.");
    if(!result.numbers.empty() && !result.strings.empty()) fail(declaration.source, "A PBRT parameter cannot mix numeric and string values.");
    return result;
}

parameters read_parameters(file_tokens& tokens)
{
    parameters result;
    while(parameter_declaration(tokens.peek())) result.set(read_parameter(tokens));
    return result;
}

std::vector<double> numeric(const parameters& params, const std::string& name, const std::string& type, size_t count, std::vector<double> fallback = {})
{
    const parameter* p = params.find(name);
    if(!p) return fallback;
    if(p->type != type && !(type == "rgb" && (p->type == "color" || p->type == "spectrum")))
        fail(p->source, "Parameter '" + name + "' must have type " + type + ".");
    if(p->numbers.size() != count) fail(p->source, "Parameter '" + name + "' must contain " + std::to_string(count) + " numeric value(s).");
    return p->numbers;
}

double scalar(const parameters& params, const std::string& name, double fallback)
{
    auto values = numeric(params, name, "float", 1, {});
    return values.empty() ? fallback : values[0];
}

int integer(const parameters& params, const std::string& name, int fallback)
{
    auto values = numeric(params, name, "integer", 1, {});
    return values.empty() ? fallback : int(values[0]);
}

bool boolean(const parameters& params, const std::string& name, bool fallback)
{
    const parameter* p = params.find(name);
    if(!p) return fallback;
    if(p->type != "bool" || p->strings.size() != 1) fail(p->source, "Parameter '" + name + "' must be a bool.");
    std::string value = lower(p->strings[0]);
    if(value == "true") return true;
    if(value == "false") return false;
    fail(p->source, "Boolean parameter '" + name + "' must be true or false.");
}

std::string string_value(const parameters& params, const std::string& name, std::string fallback = {})
{
    const parameter* p = params.find(name);
    if(!p) return fallback;
    if((p->type != "string" && p->type != "texture" && p->type != "filename") || p->strings.size() != 1)
        fail(p->source, "Parameter '" + name + "' must contain one string.");
    return p->strings[0];
}

vec3 vector3(const parameters& params, const std::string& name, vec3 fallback, const std::string& type = "point3")
{
    auto values = numeric(params, name, type, 3, {});
    return values.empty() ? fallback : vec3(values[0], values[1], values[2]);
}

vec3 rgb(const parameters& params, const std::string& name, vec3 fallback)
{
    const parameter* p = params.find(name);
    if(!p) return fallback;
    if(p->type == "texture") fail(p->source, "Texture-valued '" + name + "' must be resolved as a texture reference.");
    if(p->type != "rgb" && p->type != "color" && p->type != "spectrum")
        fail(p->source, "Parameter '" + name + "' must be an RGB value.");
    if(!p->strings.empty()) fail(p->source, "Named/sampled spectra are not supported; provide three RGB numbers.");
    if(p->numbers.size() != 3) fail(p->source, "RGB parameter '" + name + "' must contain exactly three values.");
    return vec3(p->numbers[0], p->numbers[1], p->numbers[2]);
}

vec3 color_scale(const parameters& params,const std::string& name,vec3 fallback=vec3(1))
{
    const parameter* p=params.find(name);
    if(!p) return fallback;
    if(p->type=="float" && p->numbers.size()==1) return vec3(p->numbers[0]);
    if((p->type=="rgb" || p->type=="color" || p->type=="spectrum") && p->numbers.size()==3)
        return vec3(p->numbers[0],p->numbers[1],p->numbers[2]);
    fail(p->source,"Parameter '"+name+"' must be one float or three RGB values.");
}

std::vector<double> numeric_array(const parameters& params, const std::string& name, const std::unordered_set<std::string>& types)
{
    const parameter* p = params.find(name);
    if(!p) return {};
    if(types.find(p->type) == types.end()) fail(p->source, "Parameter '" + name + "' has the wrong type.");
    if(!p->strings.empty()) fail(p->source, "Parameter '" + name + "' must be numeric.");
    return p->numbers;
}

mat4 pbrt_matrix(const std::vector<double>& values, const imported_source_location& source)
{
    if(values.size() != 16) fail(source, "A transform matrix must contain 16 values.");
    if(std::abs(values[12]) > 1e-6 || std::abs(values[13]) > 1e-6 || std::abs(values[14]) > 1e-6 || std::abs(values[15] - 1.0) > 1e-6)
        fail(source, "Non-affine/projective matrices are not supported.");
    mat4 result(1);
    for(int row = 0; row < 4; ++row)
        for(int column = 0; column < 4; ++column)
            result[column][row] = float(values[row * 4 + column]);
    return result;
}

float roughness_to_alpha(float roughness)
{
    // PBRT v4 TrowbridgeReitzDistribution::RoughnessToAlpha(). Tauray's
    // material shader squares roughness_factor to obtain GGX alpha, hence the
    // additional sqrt in parse_roughness().
    return std::sqrt(std::max(roughness,0.0f));
}

struct area_state
{
    vec3 emission = vec3(0);
    bool active = false;
};

struct graphics_state
{
    mat4 ctm = mat4(1);
    uint32_t material = 0;
    bool reverse_orientation = false;
    area_state area;
    std::unordered_map<std::string, parameters> defaults;
};

class parser
{
public:
    explicit parser(fs::path root_file)
    : root_file(fs::absolute(std::move(root_file)).lexically_normal()), root_directory(this->root_file.parent_path())
    {
        imported_material default_material;
        default_material.name = "PBRT default diffuse";
        output.materials.push_back(default_material);
        material_names[default_material.name] = 0;
        coordinate_systems["camera"] = mat4(1);
        coordinate_systems["world"] = mat4(1);
    }

    imported_scene run()
    {
        parse_file(root_file, {});
        if(!saw_world) fail({root_file.string(), 1, 1, {}}, "PBRT scene is missing WorldBegin.");
        if(!attribute_stack.empty()) fail(attribute_stack.back().second, "Unclosed AttributeBegin block.");
        if(current_object) fail(output.objects[*current_object].source, "Unclosed ObjectBegin block.");
        for(const auto& [kind, count]: ignored_directives)
            output.warnings.push_back("Ignored PBRT renderer directive " + kind + " (" + std::to_string(count) + " occurrence(s)); Tauray rendering settings are unchanged.");
        return std::move(output);
    }

private:
    void parse_file(const fs::path& requested, std::vector<std::string> include_stack)
    {
        if(include_stack.size() >= 64) fail({requested.string(), 1, 1, include_stack}, "Include nesting exceeds the maximum depth of 64.");
        fs::path path = requested.is_absolute() ? requested : root_directory / requested;
        path = fs::absolute(path).lexically_normal();
        std::string key = lower(path.string());
        if(active_files.find(key) != active_files.end()) fail({path.string(), 1, 1, include_stack}, "Include cycle detected.");
        active_files.insert(key);
        std::string input;
        try { input = read_file(path); }
        catch(const std::exception& e) { fail({path.string(), 1, 1, include_stack}, e.what()); }
        file_tokens tokens(lexer(std::move(input), path, include_stack).run());
        while(!tokens.at_end()) parse_directive(tokens, path, include_stack);
        active_files.erase(key);
    }

    token require_name(file_tokens& tokens, const std::string& what)
    {
        return tokens.require(token_kind::STRING, what);
    }

    std::vector<double> read_number_list(file_tokens& tokens, size_t exact, const std::string& what)
    {
        token begin = tokens.peek();
        bool bracketed = begin.kind == token_kind::LEFT_BRACKET;
        if(bracketed) tokens.take();
        std::vector<double> result;
        while(tokens.peek().kind == token_kind::NUMBER && (bracketed || result.size() < exact)) result.push_back(tokens.take().number);
        if(bracketed) tokens.require(token_kind::RIGHT_BRACKET, "']'");
        if(result.size() != exact) fail(begin.source, what + " requires " + std::to_string(exact) + " numeric values.");
        return result;
    }

    parameters with_defaults(parameters local, const std::string& target)
    {
        auto it = state.defaults.find(lower(target));
        if(it != state.defaults.end()) local.merge_defaults(it->second);
        return local;
    }

    void parse_directive(file_tokens& tokens, const fs::path&, std::vector<std::string> include_stack)
    {
        token directive = tokens.require(token_kind::IDENTIFIER, "a PBRT directive");
        std::string name = lower(directive.text);

        if(name == "include")
        {
            token filename = require_name(tokens, "an Include filename");
            include_stack.push_back(directive.source.file + ':' + std::to_string(directive.source.line));
            parse_file(root_directory / fs::path(filename.text), std::move(include_stack));
        }
        else if(name == "import") fail(directive.source, "Import is not supported; use Include or convert the imported scene explicitly.");
        else if(name == "worldbegin") world_begin(directive);
        else if(name == "attributebegin") attribute_begin(directive);
        else if(name == "attributeend") attribute_end(directive);
        else if(name == "attribute") attribute(tokens, directive);
        else if(name == "reverseorientation") state.reverse_orientation = !state.reverse_orientation;
        else if(name == "identity") state.ctm = mat4(1);
        else if(name == "translate") { auto v=read_number_list(tokens,3,"Translate"); state.ctm *= glm::translate(vec3(v[0],v[1],v[2])); }
        else if(name == "scale") { auto v=read_number_list(tokens,3,"Scale"); state.ctm *= glm::scale(vec3(v[0],v[1],v[2])); }
        else if(name == "rotate") { auto v=read_number_list(tokens,4,"Rotate"); state.ctm *= glm::rotate(glm::radians(float(v[0])),vec3(v[1],v[2],v[3])); }
        else if(name == "lookat") look_at(tokens, directive);
        else if(name == "transform" || name == "concattransform")
        {
            mat4 m = pbrt_matrix(read_number_list(tokens, 16, directive.text), directive.source);
            if(name == "transform") state.ctm = m; else state.ctm *= m;
        }
        else if(name == "coordinatesystem") coordinate_systems[lower(require_name(tokens,"a coordinate system name").text)] = state.ctm;
        else if(name == "coordsystransform")
        {
            token coord = require_name(tokens, "a coordinate system name");
            auto it = coordinate_systems.find(lower(coord.text));
            if(it == coordinate_systems.end()) fail(coord.source, "Unknown coordinate system '" + coord.text + "'.");
            state.ctm = it->second;
        }
        else if(name == "transformtimes" || name == "activetransform" || name == "animatedtransform")
            fail(directive.source, "Animated transforms are not supported.");
        else if(name == "colorspace")
        {
            token color_space = require_name(tokens, "a ColorSpace name");
            if(lower(color_space.text) != "srgb") fail(color_space.source, "Only the sRGB PBRT ColorSpace is supported.");
        }
        else if(name == "camera") parse_camera(tokens, directive);
        else if(name == "texture") parse_texture(tokens, directive);
        else if(name == "makenamedmaterial") make_named_material(tokens, directive);
        else if(name == "material")
        {
            token material_type=require_name(tokens,"a material type");
            parameters material_params=with_defaults(read_parameters(tokens),"material");
            state.material=make_material(material_type,std::move(material_params),{});
        }
        else if(name == "namedmaterial") use_named_material(tokens);
        else if(name == "arealightsource") area_light(tokens, directive);
        else if(name == "lightsource") light_source(tokens, directive);
        else if(name == "shape") shape(tokens, directive);
        else if(name == "objectbegin") object_begin(tokens, directive);
        else if(name == "objectend") object_end(directive);
        else if(name == "objectinstance") object_instance(tokens, directive);
        else if(name == "mediuminterface" || name == "makenamedmedium") fail(directive.source, "Participating media are not supported.");
        else if(name == "sampler" || name == "integrator" || name == "accelerator" || name == "film" || name == "pixelfilter")
        {
            require_name(tokens, "a renderer configuration type");
            read_parameters(tokens);
            ignored_directives[directive.text]++;
        }
        else if(name == "option") { read_parameters(tokens); ignored_directives[directive.text]++; }
        else fail(directive.source, "Unknown or unsupported PBRT directive '" + directive.text + "'.");
    }

    void world_begin(const token& directive)
    {
        if(saw_world) fail(directive.source, "WorldBegin may appear only once.");
        saw_world = true;
        in_world = true;
        coordinate_systems["camera"] = state.ctm;
        state = graphics_state{};
        coordinate_systems["world"] = mat4(1);
    }

    void attribute_begin(const token& directive)
    {
        if(!in_world) fail(directive.source, "AttributeBegin is only valid after WorldBegin.");
        attribute_stack.emplace_back(state, directive.source);
    }

    void attribute_end(const token& directive)
    {
        if(attribute_stack.empty()) fail(directive.source, "AttributeEnd has no matching AttributeBegin.");
        state = attribute_stack.back().first;
        attribute_stack.pop_back();
    }

    void attribute(file_tokens& tokens, const token& directive)
    {
        token target = require_name(tokens, "an Attribute target");
        std::string key = lower(target.text);
        static const std::unordered_set<std::string> supported{"shape","material","light","texture"};
        if(supported.find(key) == supported.end()) fail(target.source, "Unsupported Attribute target '" + target.text + "'.");
        parameters values = read_parameters(tokens);
        if(values.empty()) fail(directive.source, "Attribute must provide at least one parameter.");
        auto& defaults = state.defaults[key];
        // Later attributes override earlier values.
        values.merge_defaults(defaults);
        defaults = std::move(values);
    }

    void look_at(file_tokens& tokens, const token& directive)
    {
        auto v = read_number_list(tokens, 9, "LookAt");
        vec3 position(v[0],v[1],v[2]), target(v[3],v[4],v[5]), up(v[6],v[7],v[8]);
        vec3 direction = normalize(target-position);
        vec3 left = normalize(cross(normalize(up), direction));
        auto finite = [](vec3 v){ return std::isfinite(v.x) && std::isfinite(v.y) && std::isfinite(v.z); };
        if(!finite(direction) || !finite(left)) fail(directive.source, "Degenerate LookAt vectors.");
        vec3 new_up = cross(direction, left);
        mat4 camera_to_world(1);
        camera_to_world[0] = vec4(left,0);
        camera_to_world[1] = vec4(new_up,0);
        camera_to_world[2] = vec4(direction,0);
        camera_to_world[3] = vec4(position,1);
        state.ctm *= inverse(camera_to_world);
    }

    void parse_camera(file_tokens& tokens, const token& directive)
    {
        token type = require_name(tokens, "a camera type");
        parameters params = read_parameters(tokens);
        if(lower(type.text) != "perspective") fail(type.source, "Only perspective cameras are supported.");
        output.camera.present = true;
        output.camera.fov_degrees = float(scalar(params, "fov", 90));
        output.camera.camera_from_world = state.ctm;
        output.camera.source = directive.source;
        if(params.find("lensradius") || params.find("focaldistance")) fail(directive.source, "Explicit PBRT depth of field is not supported.");
        if(params.find("screenwindow")) fail(directive.source, "PBRT screenwindow is not supported; aspect ratio is controlled by Tauray's display.");
        if(params.find("shutteropen") || params.find("shutterclose")) fail(directive.source, "Animated camera shutter intervals are not supported.");
        params.check_unused("perspective camera", {"frameaspectratio"});
    }

    fs::path asset_path(const std::string& path) const
    {
        fs::path result(path);
        return (result.is_absolute() ? result : root_directory / result).lexically_normal();
    }

    void parse_texture(file_tokens& tokens, const token& directive)
    {
        token name = require_name(tokens, "a texture name");
        token output_type = require_name(tokens, "a texture output type");
        token implementation = require_name(tokens, "a texture implementation");
        parameters params = with_defaults(read_parameters(tokens), "texture");
        if(texture_names.find(name.text) != texture_names.end()) fail(name.source, "Texture '" + name.text + "' is already defined.");

        imported_texture texture;
        texture.name = name.text;
        texture.source = directive.source;
        std::string impl = lower(implementation.text), out = lower(output_type.text);
        if(impl == "constant")
        {
            if(out == "float")
            {
                texture.type = imported_texture::kind::CONSTANT_FLOAT;
                texture.float_value = float(scalar(params, "value", 1));
            }
            else if(out == "spectrum" || out == "color")
            {
                texture.type = imported_texture::kind::CONSTANT_RGB;
                texture.rgb_value = rgb(params, "value", vec3(1));
            }
            else fail(output_type.source, "Constant texture output must be float or spectrum.");
        }
        else if(impl == "imagemap")
        {
            if(out != "spectrum" && out != "color") fail(output_type.source, "The first importer version supports only spectrum imagemap textures.");
            texture.type = imported_texture::kind::IMAGEMAP;
            texture.filename = asset_path(string_value(params, "filename")).string();
            if(texture.filename.empty()) fail(directive.source, "imagemap requires a filename.");
            std::string mapping = lower(string_value(params, "mapping", "uv"));
            if(mapping != "uv") fail(directive.source, "Only default UV imagemap mapping is supported.");
            if(scalar(params,"uscale",1)!=1 || scalar(params,"vscale",1)!=1 || scalar(params,"udelta",0)!=0 || scalar(params,"vdelta",0)!=0)
                fail(directive.source, "Non-default imagemap UV scale/offset is not supported.");
            std::string wrap = lower(string_value(params, "wrap", "repeat"));
            if(wrap == "repeat") texture.wrapping = imported_texture::wrap::REPEAT;
            else if(wrap == "clamp") texture.wrapping = imported_texture::wrap::CLAMP;
            else if(wrap == "black") texture.wrapping = imported_texture::wrap::BLACK;
            else fail(directive.source, "imagemap wrap must be repeat, clamp, or black.");
            std::string filter = lower(string_value(params, "filter", "bilinear"));
            if(filter == "point") texture.filtering = imported_texture::filter::POINT;
            else if(filter == "bilinear") texture.filtering = imported_texture::filter::BILINEAR;
            else if(filter == "trilinear") texture.filtering = imported_texture::filter::TRILINEAR;
            else fail(directive.source, "EWA and unknown imagemap filters are not supported.");
            std::string encoding = lower(string_value(params, "encoding", "srgb"));
            if(encoding != "srgb") fail(directive.source, "Reflectance imagemaps must use sRGB encoding in the first importer version.");
            texture.srgb = true;
        }
        else fail(implementation.source, "Procedural texture '" + implementation.text + "' is not supported.");
        params.check_unused("texture '" + name.text + "'");
        texture_names[name.text] = uint32_t(output.textures.size());
        output.textures.push_back(std::move(texture));
    }

    uint32_t texture_reference(const parameters& params, const std::string& name) const
    {
        const parameter* p = params.find(name);
        if(!p || p->type != "texture") return NO_INDEX;
        if(p->strings.size() != 1) fail(p->source, "Texture reference '" + name + "' must name exactly one texture.");
        auto it = texture_names.find(p->strings[0]);
        if(it == texture_names.end()) fail(p->source, "Unknown texture '" + p->strings[0] + "'. Textures must be defined before use.");
        return it->second;
    }

    vec3 material_color(parameters& params, const std::string& name, vec3 fallback, uint32_t& texture)
    {
        texture = texture_reference(params, name);
        if(texture != NO_INDEX)
        {
            const imported_texture& t = output.textures[texture];
            if(t.type == imported_texture::kind::CONSTANT_RGB) { texture = NO_INDEX; return t.rgb_value; }
            if(t.type == imported_texture::kind::CONSTANT_FLOAT) { texture = NO_INDEX; return vec3(t.float_value); }
            return vec3(1);
        }
        return rgb(params, name, fallback);
    }

    uint32_t make_material(const token& type_token, parameters params, std::string material_name)
    {
        imported_material material;
        material.name = material_name.empty() ? "PBRT material " + std::to_string(output.materials.size()) : std::move(material_name);
        material.source = type_token.source;
        std::string type = lower(type_token.text);
        if(type == "diffuse")
        {
            material.type = imported_material::kind::DIFFUSE;
            material.albedo = material_color(params, "reflectance", vec3(0.5f), material.albedo_texture);
            material.metallic = 0;
            material.roughness = 1;
        }
        else if(type == "conductor")
        {
            material.type = imported_material::kind::CONDUCTOR;
            material.metallic = 1;
            material.transmittance = 0;
            uint32_t reflectance_texture = NO_INDEX;
            const parameter* reflectance = params.find("reflectance");
            if(reflectance)
            {
                // Marking above is intentional; material_color will perform validation.
                material.albedo = material_color(params, "reflectance", vec3(1), reflectance_texture);
                material.albedo_texture = reflectance_texture;
            }
            else
            {
                const parameter* eta_param = params.find("eta");
                const parameter* k_param = params.find("k");
                if(eta_param || k_param)
                {
                    if(!eta_param || !k_param) fail(type_token.source, "conductor eta and k must be provided together.");
                    if(eta_param->type != "rgb" || k_param->type != "rgb" || eta_param->numbers.size()!=3 || k_param->numbers.size()!=3)
                        fail(type_token.source, "Only RGB conductor eta/k values are supported.");
                    vec3 eta(eta_param->numbers[0],eta_param->numbers[1],eta_param->numbers[2]);
                    vec3 k(k_param->numbers[0],k_param->numbers[1],k_param->numbers[2]);
                    material.albedo = ((eta-vec3(1))*(eta-vec3(1))+k*k)/((eta+vec3(1))*(eta+vec3(1))+k*k);
                }
                else material.albedo = vec3(0.955f, 0.638f, 0.538f);
            }
            material.roughness = parse_roughness(params, type_token);
            output.warnings.push_back("PBRT conductor materials are approximated by Tauray's metallic workflow.");
        }
        else if(type == "dielectric")
        {
            material.type = imported_material::kind::DIELECTRIC;
            material.albedo = vec3(1);
            material.metallic = 0;
            material.transmittance = 1;
            const parameter* eta = params.find("eta");
            if(eta)
            {
                if(eta->type != "float" || eta->numbers.size() != 1) fail(eta->source, "Only scalar dielectric eta is supported.");
                material.ior = float(eta->numbers[0]);
            }
            material.roughness = parse_roughness(params, type_token);
            output.warnings.push_back("PBRT dielectric materials are approximated by Tauray's transmissive material model.");
        }
        else fail(type_token.source, "Unsupported material type '" + type_token.text + "'.");

        std::string normalmap = string_value(params, "normalmap", {});
        if(!normalmap.empty())
        {
            imported_texture texture;
            texture.name = material.name + " normalmap";
            texture.type = imported_texture::kind::IMAGEMAP;
            texture.filename = asset_path(normalmap).string();
            texture.srgb = false;
            texture.source = type_token.source;
            material.normal_texture = uint32_t(output.textures.size());
            output.textures.push_back(std::move(texture));
        }
        if(params.find("displacement")) fail(type_token.source, "Material displacement is not supported.");
        params.check_unused("material type '" + type_token.text + "'", {"remaproughness"});
        output.materials.push_back(std::move(material));
        return uint32_t(output.materials.size()-1);
    }

    float parse_roughness(parameters& params, const token& source)
    {
        if(texture_reference(params, "roughness") != NO_INDEX || texture_reference(params, "uroughness") != NO_INDEX || texture_reference(params, "vroughness") != NO_INDEX)
            fail(source.source, "Texture-valued roughness is not supported.");
        float roughness = float(scalar(params, "roughness", 0));
        const parameter* up = params.find("uroughness");
        const parameter* vp = params.find("vroughness");
        if(up || vp)
        {
            if(!up || !vp || up->type!="float" || vp->type!="float" || up->numbers.size()!=1 || vp->numbers.size()!=1)
                fail(source.source, "u/v roughness must both be scalar floats.");
            if(std::abs(up->numbers[0]-vp->numbers[0]) > 1e-6) fail(source.source, "Anisotropic roughness is not supported.");
            roughness = float(up->numbers[0]);
        }
        bool remap = boolean(params, "remaproughness", true);
        float alpha = remap ? roughness_to_alpha(roughness) : roughness;
        return std::sqrt(std::max(alpha, 0.0f));
    }

    void make_named_material(file_tokens& tokens, const token& directive)
    {
        token name = require_name(tokens, "a named material name");
        parameters params = with_defaults(read_parameters(tokens), "material");
        const parameter* type = params.find("type");
        if(!type || type->type != "string" || type->strings.size()!=1) fail(directive.source, "MakeNamedMaterial requires one string type parameter.");
        token type_token{token_kind::STRING, type->strings[0], 0, type->source};
        if(material_names.find(name.text) != material_names.end()) fail(name.source, "Material '" + name.text + "' is already defined.");
        uint32_t index = make_material(type_token, std::move(params), name.text);
        material_names[name.text] = index;
    }

    void use_named_material(file_tokens& tokens)
    {
        token name = require_name(tokens, "a named material name");
        auto it = material_names.find(name.text);
        if(it == material_names.end()) fail(name.source, "Unknown named material '" + name.text + "'.");
        state.material = it->second;
    }

    void area_light(file_tokens& tokens, const token& directive)
    {
        token type = require_name(tokens, "an area light type");
        parameters params = with_defaults(read_parameters(tokens), "light");
        std::string kind = lower(type.text);
        if(kind.empty() || kind == "none") { state.area = {}; return; }
        if(kind != "diffuse") fail(type.source, "Only diffuse area lights are supported.");
        if(params.find("power") || params.find("filename")) fail(directive.source, "Area light power and emission textures are not supported.");
        vec3 L = rgb(params,"l",vec3(1));
        vec3 scale = color_scale(params,"scale");
        bool two_sided = boolean(params,"twosided",false);
        state.area = {L*scale, true};
        if(!two_sided) output.warnings.push_back("PBRT one-sided diffuse area lights are approximated as two-sided Tauray emissive triangles.");
        params.check_unused("diffuse area light");
    }

    void light_source(file_tokens& tokens, const token& directive)
    {
        token type = require_name(tokens, "a light type");
        parameters params = with_defaults(read_parameters(tokens), "light");
        std::string kind = lower(type.text);
        if(kind == "point" || kind == "spot")
        {
            imported_point_light light;
            light.type = kind == "point" ? imported_point_light::kind::POINT : imported_point_light::kind::SPOT;
            vec3 I = rgb(params,"i",vec3(1));
            light.intensity = I * color_scale(params,"scale");
            light.from = vec3(state.ctm * vec4(vector3(params,"from",vec3(0)),1));
            if(kind == "spot")
            {
                light.to = vec3(state.ctm * vec4(vector3(params,"to",vec3(0,0,1)),1));
                light.cone_angle = float(scalar(params,"coneangle",30));
                light.cone_delta = float(scalar(params,"conedeltaangle",5));
                output.warnings.push_back("PBRT spot falloff is approximated by Tauray's spotlight exponent.");
            }
            light.source = directive.source;
            output.point_lights.push_back(light);
        }
        else if(kind == "distant")
        {
            imported_directional_light light;
            light.radiance = rgb(params,"l",vec3(1))*color_scale(params,"scale");
            vec3 from = vec3(state.ctm*vec4(vector3(params,"from",vec3(0)),1));
            vec3 to = vec3(state.ctm*vec4(vector3(params,"to",vec3(0,0,1)),1));
            if(length2(to-from) < 1e-12f) fail(directive.source, "Distant light from/to points are degenerate.");
            light.direction = normalize(to-from);
            light.source = directive.source;
            output.directional_lights.push_back(light);
        }
        else if(kind == "infinite") parse_infinite(params, directive);
        else fail(type.source, "Unsupported light type '" + type.text + "'.");
        params.check_unused("light type '" + type.text + "'");
    }

    void parse_infinite(parameters& params, const token& directive)
    {
        if(output.environment.present) fail(directive.source, "Multiple infinite lights are not supported.");
        if(params.find("portal") || params.find("illuminance")) fail(directive.source, "Infinite light portal/illuminance parameters are not supported.");
        output.environment.present = true;
        bool has_radiance=params.find("l")!=nullptr;
        output.environment.filename = string_value(params,"filename",{});
        if(!output.environment.filename.empty()) output.environment.filename = asset_path(output.environment.filename).string();
        if(!output.environment.filename.empty() && has_radiance)
            fail(directive.source,"PBRT infinite light filename and L are mutually exclusive.");
        if(!output.environment.filename.empty() &&
            !ends_with_ci(output.environment.filename,".exr") &&
            !ends_with_ci(output.environment.filename,".hdr"))
            fail(directive.source,"Infinite light images must use a linear EXR or HDR encoding.");
        output.environment.radiance = rgb(params,"l",vec3(1))*color_scale(params,"scale");
        output.environment.environment_to_world = state.ctm;
        output.environment.source = directive.source;
    }

    void object_begin(file_tokens& tokens, const token& directive)
    {
        if(current_object) fail(directive.source, "Nested object definitions are not supported.");
        token name = require_name(tokens, "an object name");
        if(object_names.find(name.text) != object_names.end()) fail(name.source, "Object '" + name.text + "' is already defined.");
        imported_object object;
        object.name = name.text;
        object.source = directive.source;
        object_names[name.text] = uint32_t(output.objects.size());
        current_object = uint32_t(output.objects.size());
        output.objects.push_back(std::move(object));
        object_saved_state = state;
        object_attribute_depth=attribute_stack.size();
    }

    void object_end(const token& directive)
    {
        if(!current_object) fail(directive.source, "ObjectEnd has no matching ObjectBegin.");
        if(attribute_stack.size()!=object_attribute_depth)
            fail(directive.source,"Attribute blocks must be balanced within an object definition.");
        current_object.reset();
        state = object_saved_state;
    }

    void object_instance(file_tokens& tokens, const token& directive)
    {
        if(current_object) fail(directive.source, "ObjectInstance inside an object definition is not supported.");
        token name = require_name(tokens, "an object instance name");
        auto it = object_names.find(name.text);
        if(it == object_names.end()) fail(name.source, "Unknown object '" + name.text + "'.");
        imported_instance instance;
        instance.name = name.text;
        instance.object = it->second;
        instance.transform = state.ctm;
        instance.source = directive.source;
        validate_instance_transform(instance);
        output.instances.push_back(std::move(instance));
    }

    void validate_instance_transform(const imported_instance& instance)
    {
        vec3 scale, translation, skew;
        vec4 perspective;
        quat orientation;
        if(!glm::decompose(instance.transform, scale, orientation, translation, skew, perspective))
            fail(instance.source, "Object instance transform cannot be decomposed into TRS.");
        if(length(skew) > 1e-5f || distance(perspective,vec4(0,0,0,1)) > 1e-5f)
            fail(instance.source, "Object instance transform contains shear or projective components; only lossless TRS is supported.");
        mat4 rebuilt = glm::translate(translation)*mat4_cast(orientation)*glm::scale(scale);
        float error = 0;
        for(int c=0;c<4;++c) for(int r=0;r<4;++r) error=std::max(error,std::abs(rebuilt[c][r]-instance.transform[c][r]));
        if(error > 1e-4f) fail(instance.source, "Object instance transform cannot be losslessly represented as TRS.");
    }

    void shape(file_tokens& tokens, const token& directive)
    {
        if(!in_world) fail(directive.source, "Shape is only valid after WorldBegin.");
        token type = require_name(tokens, "a shape type");
        parameters params = with_defaults(read_parameters(tokens), "shape");
        std::string kind = lower(type.text);
        imported_mesh mesh;
        mesh.name = "PBRT " + kind + " " + std::to_string(output.meshes.size());
        mesh.material = state.material;
        mesh.local_transform = state.ctm;
        mesh.reverse_orientation = state.reverse_orientation;
        mesh.source = directive.source;
        mesh.emissive = state.area.active;
        mesh.emission = state.area.emission;
        if(params.find("alpha"))
        {
            const parameter* alpha = params.find("alpha");
            bool opaque = alpha && alpha->type=="float" && alpha->numbers.size()==1 && std::abs(alpha->numbers[0]-1.0)<1e-6;
            if(!opaque) fail(directive.source, "Shape alpha/cutout is not supported.");
        }
        if(params.find("displacement")) fail(directive.source, "Shape displacement is not supported.");

        if(kind == "trianglemesh") parse_triangle_mesh(mesh, params);
        else if(kind == "plymesh") parse_ply_mesh(mesh, params);
        else fail(type.source, "Unsupported shape type '" + type.text + "'. Only trianglemesh and plymesh are supported.");
        params.check_unused("shape type '" + type.text + "'");
        uint32_t index = uint32_t(output.meshes.size());
        output.meshes.push_back(std::move(mesh));
        if(current_object) output.objects[*current_object].meshes.push_back(index);
        else output.world_meshes.push_back(index);
    }

    void parse_triangle_mesh(imported_mesh& mesh, parameters& params)
    {
        std::vector<double> positions = numeric_array(params,"p",{"point3"});
        if(positions.empty() || positions.size()%3) fail(mesh.source, "trianglemesh requires a point3 P array.");
        size_t vertex_count = positions.size()/3;
        mesh.vertices.resize(vertex_count);
        for(size_t i=0;i<vertex_count;++i) mesh.vertices[i].position=pvec3(positions[i*3],positions[i*3+1],positions[i*3+2]);

        std::vector<double> indices = numeric_array(params,"indices",{"integer"});
        if(indices.empty())
        {
            if(vertex_count != 3) fail(mesh.source, "trianglemesh indices may be omitted only for exactly three vertices.");
            indices={0,1,2};
        }
        if(indices.size()%3) fail(mesh.source, "trianglemesh indices must describe triangles.");
        mesh.indices.reserve(indices.size());
        for(double value: indices)
        {
            if(value < 0 || value >= double(vertex_count) || std::floor(value)!=value) fail(mesh.source, "trianglemesh index is out of range or non-integral.");
            mesh.indices.push_back(uint32_t(value));
        }

        std::vector<double> normals = numeric_array(params,"n",{"normal3"});
        if(!normals.empty())
        {
            if(normals.size()!=vertex_count*3) fail(mesh.source,"trianglemesh N count must match P.");
            mesh.has_normals=true;
            for(size_t i=0;i<vertex_count;++i)
            {
                mesh.vertices[i].normal=pvec3(normals[i*3],normals[i*3+1],normals[i*3+2]);
                if(length2(vec3(mesh.vertices[i].normal))<1e-20f) fail(mesh.source,"trianglemesh normals must be non-zero.");
            }
        }
        std::vector<double> tangents = numeric_array(params,"s",{"vector3"});
        if(!tangents.empty())
        {
            if(tangents.size()!=vertex_count*3) fail(mesh.source,"trianglemesh S count must match P.");
            mesh.has_tangents=true;
            for(size_t i=0;i<vertex_count;++i)
            {
                mesh.vertices[i].tangent=pvec4(tangents[i*3],tangents[i*3+1],tangents[i*3+2],1);
                if(length2(vec3(mesh.vertices[i].tangent))<1e-20f) fail(mesh.source,"trianglemesh tangents must be non-zero.");
            }
        }
        std::vector<double> uv = numeric_array(params,"uv",{"point2","float"});
        if(!uv.empty())
        {
            if(uv.size()!=vertex_count*2) fail(mesh.source,"trianglemesh uv count must match P.");
            mesh.has_uv=true;
            bool flip_v = output.materials[mesh.material].albedo_texture != NO_INDEX ||
                output.materials[mesh.material].normal_texture != NO_INDEX;
            for(size_t i=0;i<vertex_count;++i) mesh.vertices[i].uv=pvec2(uv[i*2], flip_v ? 1.0-uv[i*2+1] : uv[i*2+1]);
        }
        validate_triangles(mesh);
    }

    static double ply_scalar(const uint8_t* data, tinyply::Type type, size_t index)
    {
        switch(type)
        {
        case tinyply::Type::INT8: return reinterpret_cast<const int8_t*>(data)[index];
        case tinyply::Type::UINT8: return reinterpret_cast<const uint8_t*>(data)[index];
        case tinyply::Type::INT16: return reinterpret_cast<const int16_t*>(data)[index];
        case tinyply::Type::UINT16: return reinterpret_cast<const uint16_t*>(data)[index];
        case tinyply::Type::INT32: return reinterpret_cast<const int32_t*>(data)[index];
        case tinyply::Type::UINT32: return reinterpret_cast<const uint32_t*>(data)[index];
        case tinyply::Type::FLOAT32: return reinterpret_cast<const float*>(data)[index];
        case tinyply::Type::FLOAT64: return reinterpret_cast<const double*>(data)[index];
        default: throw std::runtime_error("Invalid PLY scalar type.");
        }
    }

    void parse_ply_mesh(imported_mesh& mesh, parameters& params)
    {
        std::string filename = string_value(params,"filename",{});
        if(filename.empty()) fail(mesh.source,"plymesh requires a filename.");
        fs::path path=asset_path(filename);
        std::string contents;
        try { contents=read_file(path); }
        catch(const std::exception& e) { fail(mesh.source,e.what()); }
        std::istringstream stream(contents,std::ios::binary);
        tinyply::PlyFile file;
        try
        {
            if(!file.parse_header(stream)) fail(mesh.source,"Invalid PLY header in '"+path.string()+"'.");
            auto positions=file.request_properties_from_element("vertex",{"x","y","z"});
            std::shared_ptr<tinyply::PlyData> normals,uv;
            try { normals=file.request_properties_from_element("vertex",{"nx","ny","nz"}); } catch(...) {}
            try { uv=file.request_properties_from_element("vertex",{"u","v"}); }
            catch(...) { try { uv=file.request_properties_from_element("vertex",{"s","t"}); } catch(...) {} }
            // Do not give tinyply a fixed list hint: reading with a hint can
            // overrun its destination buffer when a file contains quads. The
            // strict importer first reads the actual list size, then accepts 3.
            auto faces=file.request_properties_from_element("face",{"vertex_indices"});
            file.read(stream);
            mesh.vertices.resize(positions->count);
            for(size_t i=0;i<positions->count;++i)
                mesh.vertices[i].position=pvec3(ply_scalar(positions->buffer.get_const(),positions->t,i*3),ply_scalar(positions->buffer.get_const(),positions->t,i*3+1),ply_scalar(positions->buffer.get_const(),positions->t,i*3+2));
            if(normals)
            {
                mesh.has_normals=true;
                for(size_t i=0;i<normals->count;++i)
                    mesh.vertices[i].normal=pvec3(ply_scalar(normals->buffer.get_const(),normals->t,i*3),ply_scalar(normals->buffer.get_const(),normals->t,i*3+1),ply_scalar(normals->buffer.get_const(),normals->t,i*3+2));
            }
            if(uv)
            {
                mesh.has_uv=true;
                bool flip_v=output.materials[mesh.material].albedo_texture!=NO_INDEX ||
                    output.materials[mesh.material].normal_texture!=NO_INDEX;
                for(size_t i=0;i<uv->count;++i)
                {
                    float v=float(ply_scalar(uv->buffer.get_const(),uv->t,i*2+1));
                    mesh.vertices[i].uv=pvec2(ply_scalar(uv->buffer.get_const(),uv->t,i*2),flip_v?1-v:v);
                }
            }
            size_t face_scalar_count=faces->buffer.size_bytes()/size_t(tinyply::PropertyTable[faces->t].stride);
            if(face_scalar_count!=faces->count*3) fail(mesh.source,"Only triangular PLY faces are supported.");
            mesh.indices.resize(face_scalar_count);
            for(size_t i=0;i<mesh.indices.size();++i)
            {
                double value=ply_scalar(faces->buffer.get_const(),faces->t,i);
                if(value<0 || value>=double(mesh.vertices.size()) || std::floor(value)!=value) fail(mesh.source,"PLY face index is invalid.");
                mesh.indices[i]=uint32_t(value);
            }
        }
        catch(const std::exception& e) { fail(mesh.source,"Failed to read PLY '"+path.string()+"': "+e.what()); }
        validate_triangles(mesh);
    }

    void validate_triangles(const imported_mesh& mesh)
    {
        for(size_t i=0;i<mesh.indices.size();i+=3)
        {
            vec3 a=mesh.vertices[mesh.indices[i]].position;
            vec3 b=mesh.vertices[mesh.indices[i+1]].position;
            vec3 c=mesh.vertices[mesh.indices[i+2]].position;
            if(length2(cross(b-a,c-a)) < 1e-20f) fail(mesh.source,"Degenerate triangle data is not accepted.");
        }
    }

    fs::path root_file, root_directory;
    imported_scene output;
    graphics_state state, object_saved_state;
    std::vector<std::pair<graphics_state, imported_source_location>> attribute_stack;
    std::unordered_map<std::string,mat4> coordinate_systems;
    std::unordered_map<std::string,uint32_t> texture_names,material_names,object_names;
    std::unordered_set<std::string> active_files;
    std::unordered_map<std::string,size_t> ignored_directives;
    std::optional<uint32_t> current_object;
    size_t object_attribute_depth=0;
    bool saw_world=false,in_world=false;
};

} // namespace

imported_scene parse(const std::string& path)
{
    return parser(path).run();
}

} // namespace tr::pbrt

namespace tr
{
namespace
{

vk::SamplerAddressMode sampler_address(imported_texture::wrap wrap)
{
    if(wrap == imported_texture::wrap::REPEAT) return vk::SamplerAddressMode::eRepeat;
    if(wrap == imported_texture::wrap::CLAMP) return vk::SamplerAddressMode::eClampToEdge;
    return vk::SamplerAddressMode::eClampToBorder;
}

material convert_material(
    const imported_material& source,
    const std::vector<texture*>& textures,
    const std::vector<sampler*>& samplers
){
    material result;
    result.name = source.name;
    result.albedo_factor = vec4(source.albedo, 1);
    result.metallic_factor = source.metallic;
    result.roughness_factor = source.roughness;
    result.ior = source.ior;
    result.transmittance = source.transmittance;
    result.double_sided = true;
    if(source.albedo_texture != imported_material::no_texture)
        result.albedo_tex = {textures[source.albedo_texture], samplers[source.albedo_texture]};
    if(source.normal_texture != imported_material::no_texture)
        result.normal_tex = {textures[source.normal_texture], samplers[source.normal_texture]};
    return result;
}

std::unique_ptr<mesh> convert_mesh(
    device_mask dev,
    const imported_mesh& source
){
    std::vector<mesh::vertex> vertices(source.vertices.size());
    mat3 normal_matrix = transpose(inverse(mat3(source.local_transform)));
    for(size_t i=0;i<source.vertices.size();++i)
    {
        const imported_vertex& input=source.vertices[i];
        mesh::vertex& output=vertices[i];
        output.pos=pvec3(source.local_transform*vec4(input.position,1));
        vec3 normal=normal_matrix*vec3(input.normal);
        output.normal=pvec3(length2(normal)>0?normalize(normal):vec3(0));
        output.uv=input.uv;
        vec3 tangent=mat3(source.local_transform)*vec3(input.tangent);
        output.tangent=pvec4(length2(tangent)>0?normalize(tangent):vec3(0),input.tangent.w);
    }
    std::vector<uint32_t> indices=source.indices;
    bool swaps_handedness=determinant(mat3(source.local_transform))<0;
    if(source.reverse_orientation != swaps_handedness)
    {
        for(size_t i=0;i<indices.size();i+=3) std::swap(indices[i+1],indices[i+2]);
        for(auto& vertex:vertices)
        {
            vertex.normal=-vertex.normal;
            vertex.tangent.w=-vertex.tangent.w;
        }
    }
    auto result=std::make_unique<mesh>(dev,std::move(vertices),std::move(indices));
    if(!source.has_normals) result->calculate_normals();
    if(!source.has_tangents) result->calculate_tangents();
    result->refresh_buffers();
    return result;
}

void add_model_entity(scene& s, const std::string& name, model&& value, const mat4& transform=mat4(1))
{
    transformable node;
    node.set_transform(transform);
    node.set_static(true);
    s.add(std::move(node),std::move(value),name_component{name});
}

void validate_environment_transform(const imported_environment& environment)
{
    if(length(vec3(environment.environment_to_world[3]))>1e-5f)
        pbrt::fail(environment.source,"Infinite light transform must be a pure rotation without translation.");
    mat3 rotation(environment.environment_to_world);
    for(int i=0;i<3;++i)
    {
        if(std::abs(length(rotation[i])-1.0f)>1e-4f)
            pbrt::fail(environment.source,"Infinite light transform must be a rigid orthogonal rotation.");
        for(int j=i+1;j<3;++j)
            if(std::abs(dot(rotation[i],rotation[j]))>1e-4f)
                pbrt::fail(environment.source,"Infinite light transform must be a rigid orthogonal rotation.");
    }
    if(std::abs(std::abs(determinant(rotation))-1.0f)>1e-4f)
        pbrt::fail(environment.source,"Infinite light transform may not contain scale or shear.");
}

} // namespace

scene_assets load_pbrt(device_mask dev, scene& s, const std::string& path)
{
    TR_LOG("Started loading PBRT v4 scene from ",path);
    imported_scene imported=pbrt::parse(path);
    scene_assets assets;

    std::vector<texture*> texture_ptrs(imported.textures.size(),nullptr);
    std::vector<sampler*> sampler_ptrs(imported.textures.size(),nullptr);
    for(size_t i=0;i<imported.textures.size();++i)
    {
        const imported_texture& source=imported.textures[i];
        if(source.type!=imported_texture::kind::IMAGEMAP) continue;
        if(!fs::exists(source.filename))
            pbrt::fail(source.source,"Texture file does not exist: '"+source.filename+"'.");
        auto tex=std::make_unique<texture>(dev,source.filename);
        texture_ptrs[i]=tex.get();
        assets.textures.push_back(std::move(tex));

        vk::Filter filter=source.filtering==imported_texture::filter::POINT?
            vk::Filter::eNearest:vk::Filter::eLinear;
        bool mipmaps=source.filtering==imported_texture::filter::TRILINEAR;
        vk::SamplerMipmapMode mip=mipmaps?vk::SamplerMipmapMode::eLinear:vk::SamplerMipmapMode::eNearest;
        vk::SamplerAddressMode address=sampler_address(source.wrapping);
        auto sample=std::make_unique<sampler>(dev,filter,filter,address,address,mip,1,true,mipmaps);
        sampler_ptrs[i]=sample.get();
        assets.samplers.push_back(std::move(sample));
    }

    std::vector<material> materials;
    materials.reserve(imported.materials.size());
    for(const imported_material& source:imported.materials)
        materials.push_back(convert_material(source,texture_ptrs,sampler_ptrs));

    std::vector<mesh*> mesh_ptrs(imported.meshes.size(),nullptr);
    size_t skipped_empty_mesh_count=0;
    for(size_t i=0;i<imported.meshes.size();++i)
    {
        const imported_mesh& source=imported.meshes[i];
        if(source.vertices.empty() || source.indices.size()<3)
        {
            skipped_empty_mesh_count++;
            continue;
        }
        auto value=convert_mesh(dev,source);
        mesh_ptrs[i]=value.get();
        assets.meshes.push_back(std::move(value));
    }
    if(skipped_empty_mesh_count!=0)
        TR_WARN("Skipped ",skipped_empty_mesh_count,
            " PBRT mesh(es) with no triangles.");

    for(uint32_t mesh_index:imported.world_meshes)
    {
        if(mesh_ptrs[mesh_index]==nullptr) continue;
        const imported_mesh& source=imported.meshes[mesh_index];
        material mat=materials[source.material];
        if(source.emissive) mat.emission_factor=source.emission;
        add_model_entity(s,source.name,model(mat,mesh_ptrs[mesh_index]));
    }

    for(const imported_instance& instance:imported.instances)
    {
        model value;
        for(uint32_t mesh_index:imported.objects[instance.object].meshes)
        {
            if(mesh_ptrs[mesh_index]==nullptr) continue;
            const imported_mesh& source=imported.meshes[mesh_index];
            material mat=materials[source.material];
            if(source.emissive) mat.emission_factor=source.emission;
            value.add_vertex_group(mat,mesh_ptrs[mesh_index]);
        }
        if(value.group_count()!=0)
            add_model_entity(s,instance.name,std::move(value),instance.transform);
    }

    for(size_t i=0;i<imported.point_lights.size();++i)
    {
        const imported_point_light& source=imported.point_lights[i];
        transformable transform;
        transform.set_position(source.from);
        if(source.type==imported_point_light::kind::POINT)
            s.add(std::move(transform),point_light(source.intensity,0),name_component{"PBRT point light "+std::to_string(i)});
        else
        {
            if(length2(source.to-source.from)<1e-12f) pbrt::fail(source.source,"Spot light from/to points are degenerate.");
            transform.set_direction(normalize(source.to-source.from));
            spotlight light(source.intensity,source.cone_angle+source.cone_delta,1,0);
            light.set_inner_angle(source.cone_angle);
            s.add(std::move(transform),std::move(light),name_component{"PBRT spot light "+std::to_string(i)});
        }
    }
    for(size_t i=0;i<imported.directional_lights.size();++i)
    {
        const imported_directional_light& source=imported.directional_lights[i];
        transformable transform;
        transform.set_direction(source.direction);
        s.add(std::move(transform),directional_light(source.radiance,0),name_component{"PBRT distant light "+std::to_string(i)});
    }

    if(imported.environment.present)
    {
        validate_environment_transform(imported.environment);
        entity id=s.add(name_component{"PBRT infinite light"});
        environment_map* env=nullptr;
        if(imported.environment.filename.empty())
            s.emplace<environment_map>(id,dev,imported.environment.radiance,environment_map::EQUAL_AREA);
        else
        {
            if(!fs::exists(imported.environment.filename)) pbrt::fail(imported.environment.source,"Environment map does not exist: '"+imported.environment.filename+"'.");
            s.emplace<environment_map>(id,dev,imported.environment.filename,environment_map::EQUAL_AREA,imported.environment.radiance);
        }
        env=s.get<environment_map>(id);
        if(!imported.environment.filename.empty() && env->texture::get_size().x!=env->texture::get_size().y)
            pbrt::fail(imported.environment.source,"PBRT equal-area infinite light images must be square.");
        mat4 rotation=imported.environment.environment_to_world;
        rotation[3]=vec4(0,0,0,1);
        env->set_transform(rotation);
    }

    if(imported.camera.present)
    {
        mat4 camera_to_world=inverse(imported.camera.camera_from_world);
        vec3 position=vec3(camera_to_world[3]);
        vec3 forward=normalize(vec3(camera_to_world[2]));
        vec3 up=normalize(vec3(camera_to_world[1]));
        transformable transform;
        transform.set_position(position);
        transform.lookat(position+forward,up);
        camera cam;
        cam.perspective(imported.camera.fov_degrees,1.0f,0.01f,INFINITY);
        s.add(std::move(transform),std::move(cam),name_component{"PBRT camera"});
    }

    std::unordered_map<std::string,size_t> warning_counts;
    for(const std::string& warning:imported.warnings) warning_counts[warning]++;
    for(const auto& [warning,count]:warning_counts)
        TR_WARN(warning,count>1?" (":"",count>1?std::to_string(count):"",count>1?" occurrences)":"");
    size_t triangle_count=0;
    for(const imported_mesh& value:imported.meshes) triangle_count+=value.indices.size()/3;
    TR_LOG("Finished loading PBRT scene: ",
        imported.meshes.size()-skipped_empty_mesh_count," non-empty meshes, ",
        skipped_empty_mesh_count," empty mesh(es) skipped, ",
        imported.objects.size()," object prototype(s), ",imported.instances.size(),
        " instances, ",triangle_count," unique triangles, ",
        imported.point_lights.size()+imported.directional_lights.size(),
        " finite lights, environment=",imported.environment.present?"yes":"no",".");
    return assets;
}

} // namespace tr
