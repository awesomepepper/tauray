#include "options.hh"
#include "misc.hh"
#include <cstring>
#include <cstdlib>
#include <iostream>
#include <algorithm>

namespace
{
using namespace tr;

std::string dashify_string(std::string str)
{
    std::replace(str.begin(), str.end(), '_', '-');
    return str;
}
#define DASHIFY(name) dashify_string(#name)

std::string vec_to_string(vec3 v)
{
    return "("+std::to_string(v.x)+", "+std::to_string(v.y)+", "+
        std::to_string(v.z)+")";
}

bool prefix(const char*& arg, const std::string& prefix)
{
    size_t len = strlen(prefix.c_str());
    if(strncmp(arg, prefix.c_str(), len) == 0)
    {
        arg += len;
        return true;
    }
    return false;
}

bool struct_prefix(const char*& arg, const std::string& name)
{
    size_t len = name.size();
    if(strncmp(arg, name.c_str(), len) != 0 ||
       (arg[len] != '.' && arg[len] != '\0'))
        return false;
    arg += len;
    return true;
}

bool cmp(const char*& arg, const std::string& prefix)
{
    return arg == prefix;
}

bool parse_identifier(const char*& arg, std::string& name)
{
    // Skip whitespace
    arg += strspn(arg, " \t\r\n");
    size_t len = strcspn(arg, " \t\r\n=");
    if(len == 0)
        return false;
    name = std::string(arg, len);
    arg += len;
    arg += strspn(arg, " \t\r\n=");
    return true;
}

void parse_param(const std::string& name, const char*& arg, std::string& param)
{
    // Skip leading whitespace
    arg += strspn(arg, " \t\r\n");
    // If quote
    if(*arg == '"' || *arg == '\'')
    {
        char sep = *arg;
        arg++;
        const char* end = strchr(arg, sep);
        if(end == nullptr)
            throw option_parse_error(name + " has quoted parameter with missing unquote!");
        param = std::string(arg, end-arg);
        arg = end+1;
        arg += strspn(arg, " \t\r\n");
    }
    else
    { // Read until newline, strip back
        const char* end = strchr(arg, '\n');
        if(end == nullptr) end = arg+strlen(arg);

        param = std::string(arg, end-arg);
        arg = end;
        arg += strspn(arg, " \t\r\n");

        size_t strip_len = param.find_last_not_of(" \t\r\n");
        if(strip_len != std::string::npos)
            param.erase(strip_len+1);
    }
}

int parse_int(const std::string& name, const char*& arg, int min, int max, char end = '\0')
{
    char* endptr = nullptr;
    int result = strtol(arg, &endptr, 10);
    if(*endptr != end && *endptr != '\0')
        throw option_parse_error(name + " expects integer, got: " + std::string(arg));
    if(result < min || result > max)
        throw option_parse_error(
            name + " expects integer in range [" + std::to_string(min) + ", " +
            std::to_string(max) + "], got: " + std::to_string(result)
        );
    arg = endptr;
    return result;
}

double parse_float(const std::string& name, const char*& arg, float min, float max, char end = '\0')
{
    char* endptr = nullptr;
    double result = strtod(arg, &endptr);
    if(*endptr != end && *endptr != '\0')
        throw option_parse_error(name + " expects number, got: " + std::string(arg));
    if((result < min || result > max) && !isnan(min))
        throw option_parse_error(
            name + " expects number in range [" + std::to_string(min) + ", " +
            std::to_string(max) + "], got: " + std::to_string(result)
        );
    arg = endptr;
    return result;
}

bool parse_toggle(const std::string& name, const char*& arg, char end = '\0')
{
     bool res = false;
     if(prefix(arg, "on") || prefix(arg, "true") || prefix(arg, "1"))
         res = true;
     else if(prefix(arg, "off") || prefix(arg, "false") || prefix(arg, "0"))
         res = false;

     if(*arg != end && *arg != '\0')
         throw option_parse_error(name + " expects on or off, got: " + std::string(arg));
     return res;
}

template<typename T>
void enum_str(
    const std::string& name,
    T& to,
    const char*& arg,
    const std::vector<std::pair<std::string, T>>& allowed
){
    for(const auto& pair: allowed)
    {
        if(arg == pair.first)
        {
            arg += pair.first.size();
            to = pair.second;
            return;
        }
    }
    std::string error_msg = name + " expects one of {";
    for(size_t i = 0; i < allowed.size(); ++i)
    {
        error_msg += allowed[i].first;
        if(i != allowed.size()-1)
            error_msg += ", ";
    }
    throw option_parse_error(error_msg + "}, got " + arg);
}

template<typename T>
std::string gather_enum_str(
    const std::vector<std::pair<std::string, T>>& allowed
){
    std::string type_tag = "";
    for(const auto& pair: allowed)
        type_tag += pair.first + "|";
    type_tag.resize(type_tag.size()-1);
    return type_tag;
}

template<typename T>
std::string find_default_enum_string(
    const T& def,
    const std::vector<std::pair<std::string, T>>& allowed
){
    std::string tag = "";
    for(const auto& pair: allowed)
        if(pair.second == def)
            return pair.first;
    return "";
}

std::string build_option_string(
    const std::string& name,
    const std::string& type_tag,
    char shorthand,
    const std::string& description,
    const std::string& default_str,
    bool argument = true
){
    std::string tag;
    if(type_tag != "")
    {
        if(argument) tag = "=<"+type_tag+">";
        else tag = " <"+type_tag+">";
    }

    std::string option_name = (argument ? "--" : "") + dashify_string(name) + tag;
    if(shorthand)
    {
        std::string short_option = "-" + std::string(1, shorthand);
        if(default_str != "") short_option += tag;
        option_name = short_option + ", " + option_name;
    }
    std::string full_description = description;
    if(default_str != "")
        full_description += " The default is " + default_str + ".";
    return "  " + option_name + "\n    " + full_description + "\n";
}

}

namespace tr
{

// You can thank MSVC for these macros. They can't compile an
// else-if chain longer than 127 entries, which breaks our auto-generated
// options parsing.
#define IF(condition) if((passed = (condition)))
#define ELSEIF(condition) if(!passed && (passed = (condition)))

void parse_command_line_options(char** argv, options& opt)
{
    const char* program_name = *argv++;
    bool skip_flags = false;

    while(*argv)
    {
        const char* arg = *argv++;
        if(!skip_flags && prefix(arg, "-"))
        {
            if(prefix(arg, "-"))
            {
                bool passed = false;
                IF(*arg == 0) skip_flags = true;
                ELSEIF(cmp(arg, "help"))
                {
                    print_help(program_name);
                    throw option_parse_error("");
                }
                ELSEIF(prefix(arg, "config="))
                    parse_config_options(
                        load_text_file(arg).c_str(),
                        fs::path(arg).parent_path(),
                        opt
                    );
                ELSEIF(prefix(arg, "preset="))
                {
                    parse_config_options(
                        load_text_file(get_resource_path(std::string("data/presets/")+arg+".cfg")).c_str(),
                        "data/presets",
                        opt
                    );
                }
                ELSEIF(prefix(arg, "oidn.device="))
                    enum_str("oidn.device", opt.oidn.device, arg, {
                        {"auto", options::oidn_device_type::AUTO},
                        {"cpu", options::oidn_device_type::CPU},
                        {"cuda", options::oidn_device_type::CUDA}
                    });
                ELSEIF(prefix(arg, "oidn.quality="))
                    enum_str("oidn.quality", opt.oidn.quality, arg, {
                        {"fast", options::oidn_quality::FAST},
                        {"balanced", options::oidn_quality::BALANCED},
                        {"high", options::oidn_quality::HIGH}
                    });
                ELSEIF(prefix(arg, "oidn.weights="))
                    opt.oidn.weights = arg;
                ELSEIF(prefix(arg, "stereo-oidn.capture-directory="))
                    opt.stereo_oidn.capture_directory = arg;
                ELSEIF(prefix(arg, "stereo-oidn.capture-frames="))
                    opt.stereo_oidn.capture_frames = arg;
                ELSEIF(cmp(arg, "stereo-oidn.capture-center"))
                    opt.stereo_oidn.capture_center = true;
                ELSEIF(prefix(arg, "stereo-oidn.capture-center="))
                    opt.stereo_oidn.capture_center = parse_toggle(
                        "stereo-oidn.capture-center", arg
                    );
                ELSEIF(prefix(arg, "stereo-camera-replay="))
                    opt.stereo_camera_replay = arg;
                ELSEIF(prefix(arg, "stereo-camera-replay-frame="))
                    opt.stereo_camera_replay_frame = parse_int(
                        "stereo-camera-replay-frame", arg, -1, INT_MAX
                    );
                ELSEIF(cmp(arg, "stereo-camera-replay-center"))
                    opt.stereo_camera_replay_center = true;
                ELSEIF(prefix(arg, "stereo-camera-replay-center="))
                    opt.stereo_camera_replay_center = parse_toggle(
                        "stereo-camera-replay-center", arg
                    );
                ELSEIF(prefix(arg, "mrwskp-model="))
                    opt.mrwskp_model = arg;
                ELSEIF(cmp(arg, "mrwskp-temporal"))
                    opt.mrwskp.temporal = true;
                ELSEIF(prefix(arg, "mrwskp-temporal="))
                    opt.mrwskp.temporal = parse_toggle(
                        "mrwskp-temporal", arg
                    );
                ELSEIF(prefix(arg, "mrwskp.albedo-epsilon="))
                    opt.mrwskp.albedo_epsilon = parse_float(
                        "mrwskp.albedo-epsilon", arg, 0.000001f, 1.0f
                    );
                ELSEIF(prefix(arg, "mrwskp.effective-albedo-threshold="))
                    opt.mrwskp.effective_albedo_threshold = parse_float(
                        "mrwskp.effective-albedo-threshold",
                        arg,
                        0.000001f,
                        1.0f
                    );
#define TR_BOOL_OPT(name, description, default) \
                ELSEIF(cmp(arg, DASHIFY(name))) opt.name = true; \
                ELSEIF(prefix(arg, DASHIFY(name)+"=")) \
                    opt.name = parse_toggle(DASHIFY(name), arg);
#define TR_BOOL_SOPT(name, shorthand, description) \
                TR_BOOL_OPT(name, description, false)
#define TR_INT_OPT(name, description, default, min, max) \
                ELSEIF(prefix(arg, DASHIFY(name)+"=")) \
                    opt.name = parse_int(DASHIFY(name), arg, min, max);
#define TR_INT_SOPT(name, shorthand, description, default, min, max) \
                TR_INT_OPT(name, description, default, min, max)
#define TR_FLOAT_OPT(name, description, default, min, max) \
                ELSEIF(prefix(arg, DASHIFY(name)+"=")) \
                    opt.name = parse_float(DASHIFY(name), arg, min, max);
#define TR_STRING_OPT(name, description, default) \
                ELSEIF(prefix(arg, DASHIFY(name)+"=")) \
                    opt.name = arg;
#define TR_FLAG_STRING_OPT(name, description, default) \
                ELSEIF(cmp(arg, DASHIFY(name))) \
                    opt.name##_flag = true; \
                ELSEIF(prefix(arg, DASHIFY(name)+"=")) \
                {\
                    opt.name##_flag = true; \
                    opt.name = arg; \
                }
#define TR_VEC3_OPT(name, description, default, min, max) \
                ELSEIF(prefix(arg, DASHIFY(name)+"=")) \
                {\
                    opt.name.x = parse_float(DASHIFY(name)+".x", arg, min.x, max.x, ','); \
                    if(*arg == ',') arg++; \
                    opt.name.y = parse_float(DASHIFY(name)+".y", arg, min.y, max.y, ','); \
                    if(*arg == ',') arg++; \
                    opt.name.z = parse_float(DASHIFY(name)+".z", arg, min.z, max.z); \
                }
#define TR_ENUM_OPT(name, type, description, default, ...) \
                ELSEIF(prefix(arg, DASHIFY(name)+"=")) \
                    enum_str(DASHIFY(name), opt.name, arg, { __VA_ARGS__ });
#define TR_SETINT_OPT(name, description) \
                ELSEIF(prefix(arg, DASHIFY(name)+"=")) \
                {\
                    while(true) \
                    {\
                        opt.name.insert(parse_int(DASHIFY(name), arg, INT_MIN, INT_MAX, ','));\
                        if(*arg != ',') break;\
                        arg++; \
                    }\
                }
#define TR_VECFLOAT_OPT(name, description) \
                ELSEIF(prefix(arg, DASHIFY(name)+"=")) \
                {\
                    while(true) \
                    {\
                        opt.name.push_back(parse_float(DASHIFY(name), arg, -FLT_MAX, FLT_MAX, ','));\
                        if(*arg != ',') break;\
                        arg++; \
                    }\
                }
#define TR_STRUCT_OPT_INT(member, default, min, max) \
        if(check_name ? (prefix(arg, DASHIFY(member)+"=")) : (*arg != '\0')) { \
            s.member = parse_int(name_prefix+DASHIFY(member), arg, min, max, ','); \
            if(*arg == ',') arg++; \
        }
#define TR_STRUCT_OPT_FLOAT(member, default, min, max) \
        if(check_name ? (prefix(arg, DASHIFY(member)+"=")) : (*arg != '\0')) { \
            s.member = parse_float(name_prefix+DASHIFY(member), arg, min, max, ','); \
            if(*arg == ',') arg++; \
        }
#define TR_STRUCT_OPT_BOOL(member, default) \
        if(check_name ? (prefix(arg, DASHIFY(member)+"=")) : (*arg != '\0')) { \
            s.member = parse_toggle(name_prefix+DASHIFY(member), arg, ','); \
            if(*arg == ',') arg++; \
        }
#define TR_STRUCT_OPT_STRING(member, default) \
        if(check_name ? (prefix(arg, DASHIFY(member)+"=")) : (*arg != '\0')) { \
            const char* end = check_name ? arg+strlen(arg) : strchr(arg, ','); \
            if(end == nullptr) end = arg+strlen(arg); \
            s.member.assign(arg, end-arg); \
            arg = end; \
            if(*arg == ',') arg++; \
        }
#define TR_STRUCT_OPT_ENUM(member, type, default, ...) \
        if(check_name ? (prefix(arg, DASHIFY(member)+"=")) : (*arg != '\0')) { \
            enum_str(DASHIFY(member), s.member, arg, { __VA_ARGS__ }); \
            if(*arg == ',') arg++; \
        }
#define TR_STRUCT_OPT(name, description, ...)\
        ELSEIF(prefix(arg, DASHIFY(name)+".") || prefix(arg, DASHIFY(name)+"=")) \
        {\
            std::string name_prefix = DASHIFY(name)+"."; \
            auto& s = opt.name; \
            bool check_name = arg[-1] == '.'; \
            __VA_ARGS__ \
            if(check_name && *arg != '\0') \
                throw option_parse_error( \
                    "Unknown struct command member: " + std::string(arg) \
                ); \
            else if(*arg != '\0') \
                throw option_parse_error( \
                    "Unexpected extra value in struct: " +  \
                    std::string(arg) \
                ); \
        }
                TR_OPTIONS
#undef TR_BOOL_OPT
#undef TR_BOOL_SOPT
#undef TR_INT_OPT
#undef TR_INT_SOPT
#undef TR_FLOAT_OPT
#undef TR_STRING_OPT
#undef TR_FLAG_STRING_OPT
#undef TR_VEC3_OPT
#undef TR_ENUM_OPT
#undef TR_SETINT_OPT
#undef TR_VECFLOAT_OPT
#undef TR_STRUCT_OPT_INT
#undef TR_STRUCT_OPT_FLOAT
#undef TR_STRUCT_OPT_BOOL
#undef TR_STRUCT_OPT_STRING
#undef TR_STRUCT_OPT_ENUM
#undef TR_STRUCT_OPT
#define TR_BOOL_OPT(...)
#define TR_BOOL_SOPT(...)
#define TR_INT_OPT(...)
#define TR_INT_SOPT(...)
#define TR_FLOAT_OPT(...)
#define TR_STRING_OPT(...)
#define TR_FLAG_STRING_OPT(...)
#define TR_VEC3_OPT(...)
#define TR_ENUM_OPT(...)
#define TR_SETINT_OPT(...)
#define TR_VECFLOAT_OPT(...)
#define TR_STRUCT_OPT(...)
                if(!passed) throw option_parse_error(
                    "Unknown long flag " + std::string(arg));
            }
#undef TR_INT_SOPT
#define TR_INT_SOPT(name, shorthand, description, default, min, max) \
            else if(prefix(arg, std::string(1, shorthand)+"=")) \
                opt.name = parse_int(DASHIFY(name), arg, min, max);
            TR_OPTIONS
#undef TR_INT_SOPT
#define TR_INT_SOPT(...)
            else for(;*arg != 0; ++arg) switch(*arg)
            {
#undef TR_BOOL_SOPT
#define TR_BOOL_SOPT(name, shorthand, description) \
            case shorthand: \
                opt. name = true; \
                break;
                TR_OPTIONS
#undef TR_BOOL_SOPT
#define TR_BOOL_SOPT(...)
            default:
                throw option_parse_error(std::string("Unknown flag ") + *arg);
            }
        }
        else
        {
            opt.scene_paths.push_back(arg);
        }
    }

    // The frame client has no required options and is mostly a separate program
    // anyway, so let's just skip the pointless option validation.
    if(opt.display == options::display_type::FRAME_CLIENT)
        return;

    if(opt.scene_paths.size() == 0)
        throw option_parse_error("No scene specified!");

    // Sanitize options
    // Headless implies replay, since there can be no interactivity
    if(opt.headless.size()) opt.replay = true;
    else opt.skip_render = false;

    // Headless is not compatible with XR, since we can't open OpenXR.
    if(opt.headless.size())
        opt.display = options::display_type::HEADLESS;

    // XR is not compatible with a lot of camera options, as it overrides those.
    if(opt.display == options::display_type::OPENXR)
    {
        opt.camera_grid.w = 1;
        opt.camera_grid.h = 1;
        opt.gamma = 1.0; // Gamma correction is done by the XR runtime as needed.
        opt.hdr = true;
        opt.force_projection.reset();
    }
    else if(opt.display == options::display_type::LOOKING_GLASS)
    {
        opt.camera_grid.h = 1;
        opt.camera_grid.w = 1;
        opt.force_projection.reset();
    }

    if(std::get_if<feature_stage::feature>(&opt.renderer))
    {
        // Tonemapping is unwanted when rendering feature buffers
        opt.tonemap = tonemap_stage::LINEAR;
    }

#undef TR_BOOL_OPT
#undef TR_BOOL_SOPT
#undef TR_INT_OPT
#undef TR_INT_SOPT
#undef TR_FLOAT_OPT
#undef TR_STRING_OPT
#undef TR_FLAG_STRING_OPT
#undef TR_VEC3_OPT
#undef TR_ENUM_OPT
#undef TR_SETINT_OPT
#undef TR_VECFLOAT_OPT
#undef TR_STRUCT_OPT
}

bool parse_config_options(const char* config_str, fs::path relative_path, options& opt)
{
    bool got_any = false;
    while(*config_str != 0)
    {
        std::string identifier;
        if(!parse_identifier(config_str, identifier))
            continue;

        if(identifier[0] == '#')
        {
            const char* end = strchr(config_str, '\n');
            if(end == nullptr) end = config_str+strlen(config_str);
            config_str = end;
            continue;
        }

        std::string param;

        parse_param(identifier, config_str, param);

        const char* id = identifier.c_str();
        const char* arg = param.c_str();

        // Keep these checks outside the already very long generated else-if
        // chain: MSVC represents each else-if as another nested statement and
        // the pre-existing parser is at its nesting limit.
        if(identifier == "oidn.device")
        {
            enum_str("oidn.device", opt.oidn.device, arg, {
                {"auto", options::oidn_device_type::AUTO},
                {"cpu", options::oidn_device_type::CPU},
                {"cuda", options::oidn_device_type::CUDA}
            });
            got_any = true;
            continue;
        }
        if(identifier == "oidn.quality")
        {
            enum_str("oidn.quality", opt.oidn.quality, arg, {
                {"fast", options::oidn_quality::FAST},
                {"balanced", options::oidn_quality::BALANCED},
                {"high", options::oidn_quality::HIGH}
            });
            got_any = true;
            continue;
        }
        if(identifier == "oidn.weights")
        {
            fs::path weights_path(arg);
            if(weights_path.is_relative() && !relative_path.empty())
                weights_path = relative_path / weights_path;
            opt.oidn.weights = weights_path.lexically_normal().string();
            got_any = true;
            continue;
        }
        if(identifier == "stereo-oidn.capture-directory")
        {
            opt.stereo_oidn.capture_directory = arg;
            got_any = true;
            continue;
        }
        if(identifier == "stereo-oidn.capture-frames")
        {
            opt.stereo_oidn.capture_frames = arg;
            got_any = true;
            continue;
        }
        if(identifier == "stereo-oidn.capture-center")
        {
            opt.stereo_oidn.capture_center = parse_toggle(
                "stereo-oidn.capture-center", arg
            );
            got_any = true;
            continue;
        }
        if(identifier == "stereo-camera-replay")
        {
            opt.stereo_camera_replay = arg;
            got_any = true;
            continue;
        }
        if(identifier == "stereo-camera-replay-frame")
        {
            opt.stereo_camera_replay_frame = parse_int(
                "stereo-camera-replay-frame", arg, -1, INT_MAX
            );
            got_any = true;
            continue;
        }
        if(identifier == "stereo-camera-replay-center")
        {
            opt.stereo_camera_replay_center = parse_toggle(
                "stereo-camera-replay-center", arg
            );
            got_any = true;
            continue;
        }
        if(identifier == "mrwskp-model")
        {
            opt.mrwskp_model = arg;
            got_any = true;
            continue;
        }
        if(identifier == "mrwskp-temporal")
        {
            opt.mrwskp.temporal = parse_toggle(
                "mrwskp-temporal", arg
            );
            got_any = true;
            continue;
        }
        if(identifier == "mrwskp.albedo-epsilon")
        {
            opt.mrwskp.albedo_epsilon = parse_float(
                "mrwskp.albedo-epsilon", arg, 0.000001f, 1.0f
            );
            got_any = true;
            continue;
        }
        if(identifier == "mrwskp.effective-albedo-threshold")
        {
            opt.mrwskp.effective_albedo_threshold = parse_float(
                "mrwskp.effective-albedo-threshold",
                arg,
                0.000001f,
                1.0f
            );
            got_any = true;
            continue;
        }

        if(identifier == "help")
        {
            print_command_help(param);
            continue;
        }
        else if(identifier == "quit")
        {
            opt.running = false;
            continue;
        }
        else if(identifier == "config")
        {
            fs::path param_path(param);
            if(param_path.is_relative())
                param_path = relative_path / param_path;
            parse_config_options(
                load_text_file(param_path.string()).c_str(),
                param_path.parent_path(),
                opt
            );
        }
        else if(identifier == "preset")
        {
            parse_config_options(
                load_text_file(get_resource_path("data/presets/"+param+".cfg")).c_str(),
                "data/presets/",
                opt
            );
        }
        else if(identifier == "dump")
        {
            print_options(opt, param == "full");
            continue;
        }
#define TR_BOOL_OPT(name, description, default) \
        else if(identifier == DASHIFY(name)) \
            opt.name = parse_toggle(DASHIFY(name), arg);
#define TR_BOOL_SOPT(name, shorthand, description) \
        TR_BOOL_OPT(name, description, false)
#define TR_INT_OPT(name, description, default, min, max) \
        else if(identifier == DASHIFY(name)) \
            opt.name = parse_int(DASHIFY(name), arg, min, max);
#define TR_INT_SOPT(name, shorthand, description, default, min, max) \
        TR_INT_OPT(name, description, default, min, max)
#define TR_FLOAT_OPT(name, description, default, min, max) \
        else if(identifier == DASHIFY(name)) \
            opt.name = parse_float(DASHIFY(name), arg, min, max);
#define TR_STRING_OPT(name, description, default) \
        else if(identifier == DASHIFY(name)) \
            opt.name = arg;
#define TR_FLAG_STRING_OPT(name, description, default) \
        else if(identifier == DASHIFY(name)) \
        {\
            opt.name##_flag = true; \
            opt.name = arg; \
        }
#define TR_VEC3_OPT(name, description, default, min, max) \
        else if(identifier == DASHIFY(name)) \
        {\
            opt.name.x = parse_float(DASHIFY(name)+".x", arg, min.x, max.x, ','); \
            if(*arg == ',') arg++; \
            opt.name.y = parse_float(DASHIFY(name)+".y", arg, min.y, max.y, ','); \
            if(*arg == ',') arg++; \
            opt.name.z = parse_float(DASHIFY(name)+".z", arg, min.z, max.z); \
        }
#define TR_ENUM_OPT(name, type, description, default, ...) \
        else if(identifier == DASHIFY(name)) \
            enum_str(DASHIFY(name), opt.name, arg, { __VA_ARGS__ });
#define TR_SETINT_OPT(name, description) \
        else if(identifier == DASHIFY(name)) \
        {\
            while(true) \
            {\
                opt.name.insert(parse_int(DASHIFY(name), arg, INT_MIN, INT_MAX, ','));\
                if(*arg != ',') break;\
                arg++; \
            }\
        }
#define TR_VECFLOAT_OPT(name, description) \
        else if(identifier == DASHIFY(name)) \
        {\
            while(true) \
            {\
                opt.name.push_back(parse_float(DASHIFY(name), arg, -FLT_MAX, FLT_MAX, ','));\
                if(*arg != ',') break;\
                arg++; \
            }\
        }
#define TR_STRUCT_OPT_INT(member, default, min, max) \
        if(check_name ? (id == DASHIFY(member)) : (*arg != '\0')) { \
            s.member = parse_int(name_prefix+DASHIFY(member), arg, min, max, ','); \
            if(*arg == ',') arg++; \
        }
#define TR_STRUCT_OPT_FLOAT(member, default, min, max) \
        if(check_name ? (id == DASHIFY(member)) : (*arg != '\0')) { \
            s.member = parse_float(name_prefix+DASHIFY(member), arg, min, max, ','); \
            if(*arg == ',') arg++; \
        }
#define TR_STRUCT_OPT_BOOL(member, default) \
        if(check_name ? (id == DASHIFY(member)) : (*arg != '\0')) { \
            s.member = parse_toggle(name_prefix+DASHIFY(member), arg, ','); \
            if(*arg == ',') arg++; \
        }
#define TR_STRUCT_OPT_STRING(member, default) \
        if(check_name ? (id == DASHIFY(member)) : (*arg != '\0')) { \
            const char* end = check_name ? arg+strlen(arg) : strchr(arg, ','); \
            if(end == nullptr) end = arg+strlen(arg); \
            s.member.assign(arg, end-arg); \
            arg = end; \
            if(*arg == ',') arg++; \
        }
#define TR_STRUCT_OPT_ENUM(member, type, default, ...) \
        if(check_name ? (id == DASHIFY(member)) : (*arg != '\0')) { \
            enum_str(DASHIFY(member), s.member, arg, { __VA_ARGS__ }); \
            if(*arg == ',') arg++; \
        }
#define TR_STRUCT_OPT(name, description, ...)\
        else if(struct_prefix(id, DASHIFY(name))) \
        {\
            std::string name_prefix = DASHIFY(name)+"."; \
            auto& s = opt.name; \
            bool check_name = false; \
            if(*id == '.') \
            { \
                check_name = true; \
                id++; \
            } \
            __VA_ARGS__ \
            if(check_name && *arg != '\0') \
                throw option_parse_error( \
                    "Unknown struct command member: " + std::string(id) \
                ); \
            else if(*arg != '\0') \
                throw option_parse_error( \
                    "Unexpected extra value in struct: " +  \
                    std::string(arg) \
                ); \
        }
        TR_OPTIONS
#undef TR_BOOL_OPT
#undef TR_BOOL_SOPT
#undef TR_INT_OPT
#undef TR_INT_SOPT
#undef TR_FLOAT_OPT
#undef TR_STRING_OPT
#undef TR_FLAG_STRING_OPT
#undef TR_VEC3_OPT
#undef TR_ENUM_OPT
#undef TR_SETINT_OPT
#undef TR_VECFLOAT_OPT
#undef TR_STRUCT_OPT_INT
#undef TR_STRUCT_OPT_FLOAT
#undef TR_STRUCT_OPT_BOOL
#undef TR_STRUCT_OPT_STRING
#undef TR_STRUCT_OPT_ENUM
#undef TR_STRUCT_OPT
        else throw option_parse_error("Unknown option " + identifier);
        got_any = true;
    }
    return got_any;
}

bool parse_command(const char* config_str, options& opt)
{
    try
    {
        return parse_config_options(config_str, "", opt);
    }
    catch(const option_parse_error& err)
    {
        std::cerr << err.what() << std::endl;
        return false;
    }
}

void print_command_help(const std::string& command)
{
    if(command == "stereo-camera-replay")
    {
        std::cout << build_option_string(
            "stereo-camera-replay", "string", '\0',
            "Replay a synchronized tracked stereo rig with full per-frame "
            "projection/view matrices.", "", false
        );
        return;
    }
    if(command == "stereo-camera-replay-frame")
    {
        std::cout << build_option_string(
            "stereo-camera-replay-frame", "integer", '\0',
            "Select one zero-based replay frame; -1 plays the sequence.",
            "-1", false
        );
        return;
    }
    if(command == "stereo-camera-replay-center")
    {
        std::cout << build_option_string(
            "stereo-camera-replay-center", "on|off", '\0',
            "Render the replay's explicit center camera for offline AOVs.",
            "off", false
        );
        return;
    }
    if(command == "stereo-oidn.capture-directory")
    {
        std::cout << build_option_string(
            "stereo-oidn.capture-directory", "string", '\0',
            "Write synchronous two-eye pre-denoiser training captures to "
            "this directory.", "", false
        );
        return;
    }
    if(command == "stereo-oidn.capture-frames")
    {
        std::cout << build_option_string(
            "stereo-oidn.capture-frames", "uint,uint,...", '\0',
            "Capture only these displayed frame indices. Empty captures all "
            "displayed frames.", "", false
        );
        return;
    }
    if(command == "stereo-oidn.capture-center")
    {
        std::cout << build_option_string(
            "stereo-oidn.capture-center", "on|off", '\0',
            "Reserve and record centered-camera capture-job semantics without "
            "creating a third runtime camera.", "off", false
        );
        return;
    }
    if(command == "mrwskp-model")
    {
        std::cout << build_option_string(
            "mrwskp-model", "string", '\0',
            "Path to a 64-spp Tungsten .mrwskp model exported with "
            "tools/export_mrwskp.py.",
            "data/mrwskp/kitchen-restir-1spp-overfit.mrwskp", false
        );
        return;
    }
    if(command == "mrwskp-temporal")
    {
        std::cout << build_option_string(
            "mrwskp-temporal", "on|off", '\0',
            "Temporally accumulate ReSTIR C = Beauty / Aeff before the "
            "multi-resolution network. Uses the WSKP temporal thresholds.",
            "off", false
        );
        return;
    }
    if(command == "mrwskp.albedo-epsilon")
    {
        std::cout << build_option_string(
            "mrwskp.albedo-epsilon", "number", '\0',
            "Albedo offset used to demodulate and reconstruct the Tungsten "
            "irradiance signal.", "0.01", false
        );
        return;
    }
    if(command == "mrwskp.effective-albedo-threshold")
    {
        std::cout << build_option_string(
            "mrwskp.effective-albedo-threshold", "number", '\0',
            "Threshold used to replace unusable raw G-buffer albedo with "
            "the effective albedo Aeff=1.", "0.001", false
        );
        return;
    }
    if(command == "oidn.device")
    {
        std::cout << build_option_string(
            "oidn.device", "auto|cpu|cuda", '\0',
            "Select the OIDN execution device. auto prefers same-GPU "
            "CUDA/Vulkan interop and falls back to CPU staging.", "auto", false
        );
        return;
    }
    if(command == "oidn.quality")
    {
        std::cout << build_option_string(
            "oidn.quality", "fast|balanced|high", '\0',
            "Select the OIDN RT filter quality mode.", "balanced", false
        );
        return;
    }
    if(command == "oidn.weights")
    {
        std::cout << build_option_string(
            "oidn.weights", "path.tza", '\0',
            "Load a strict 32-tensor balanced U-Net checkpoint through the "
            "native OIDN CUDA/CPU filter.", "", false
        );
        return;
    }
#define opt(name, ...) \
    if(command == dashify_string(name)) \
    { \
        std::cout << build_option_string(name, __VA_ARGS__, false); \
        return; \
    }
#define TR_BOOL_OPT(name, description, default) \
    opt(#name, "on|off", '\0', description, default ? "on" : "off");
#define TR_BOOL_SOPT(name, shorthand, description) \
    opt(#name, "on|off", shorthand, description, "");
#define TR_INT_OPT(name, description, default, min, max) \
    opt(#name, "integer", '\0', description, std::to_string(default));
#define TR_INT_SOPT(name, shorthand, description, default, min, max) \
    opt(#name, "integer", shorthand, description, std::to_string(default));
#define TR_FLOAT_OPT(name, description, default, min, max)\
    opt(#name, "number", '\0', description, std::to_string(default));
#define TR_STRING_OPT(name, description, default) \
    opt(#name, "string", '\0', description, default);
#define TR_FLAG_STRING_OPT(name, description, default) \
    opt(#name, "string", '\0', description, default);
#define TR_VEC3_OPT(name, description, default, min, max) \
    opt(#name, "x,y,z", '\0', description, vec_to_string(default));
#define TR_ENUM_OPT(name, type, description, default, ...) \
    opt(#name, \
        gather_enum_str(std::vector<std::pair<std::string, type>>{__VA_ARGS__}), \
        '\0', description, find_default_enum_string<type>(default, {__VA_ARGS__}));
#define TR_SETINT_OPT(name, description) \
    opt(#name, "int,int,...", '\0', description, "");
#define TR_VECFLOAT_OPT(name, description) \
    opt(#name, "float,float,...", '\0', description, "");
#define TR_STRUCT_OPT_INT(name, default, min, max) \
    type_tag += DASHIFY(name) + ","; \
    default_str += DASHIFY(name) + " = " + std::to_string(default) + ", ";
#define TR_STRUCT_OPT_FLOAT(name, default, min, max) \
    type_tag += DASHIFY(name) + ","; \
    default_str += DASHIFY(name) + " = " + std::to_string(default) + ", ";
#define TR_STRUCT_OPT_BOOL(name, default) \
    type_tag += DASHIFY(name) + ","; \
    default_str += DASHIFY(name) + " = " + (default ? "true" : "false") + ", ";
#define TR_STRUCT_OPT_STRING(name, default) \
    type_tag += DASHIFY(name) + ","; \
    default_str += DASHIFY(name) + " = \"" + std::string(default) + "\", ";
#define TR_STRUCT_OPT_ENUM(name, type, default, ...) \
    type_tag += DASHIFY(name) + ","; \
    default_str += DASHIFY(name) + " = " + find_default_enum_string<type>(default, {__VA_ARGS__}) + ", ";
#define TR_STRUCT_OPT(name, description, ...) \
    {\
        std::string type_tag = ""; \
        std::string default_str = ""; \
        __VA_ARGS__ \
        type_tag.resize(type_tag.size()-1);\
        default_str.resize(default_str.size()-2);\
        opt(#name, type_tag, '\0', description, default_str); \
    }
    TR_OPTIONS
#undef TR_BOOL_OPT
#undef TR_BOOL_SOPT
#undef TR_INT_OPT
#undef TR_INT_SOPT
#undef TR_FLOAT_OPT
#undef TR_STRING_OPT
#undef TR_FLAG_STRING_OPT
#undef TR_VEC3_OPT
#undef TR_ENUM_OPT
#undef TR_SETINT_OPT
#undef TR_VECFLOAT_OPT
#undef TR_STRUCT_OPT_INT
#undef TR_STRUCT_OPT_FLOAT
#undef TR_STRUCT_OPT_BOOL
#undef TR_STRUCT_OPT_STRING
#undef TR_STRUCT_OPT_ENUM
#undef TR_STRUCT_OPT
#undef opt
    std::cout << "Unknown command: " << command << std::endl;
}

void print_help(const char* program_name)
{
    std::cout << "Usage: " << program_name << " [options] scene" << R"(
'scene' must be a glTF 2.0 file, with a .glb extension.
The initial position of the camera will be set to the first camera
object described in the file.

Options:
  --help
    Show this information.
  --config=<string>
    Load the given config file.
  --preset=<reference|quality|accumulation|denoised|ddish-gi|stereo-restir|stereo-restir-v2|stereo-restir-v2.1>
    Load the given preset file (config file that is shipped with Tauray).
)";
    std::map<std::string, std::string> short_option_strings;
    std::map<std::string, std::string> long_option_strings;
#define lopt(name, ...) \
    long_option_strings[name] = build_option_string(name, __VA_ARGS__);
#define sopt(name, ...) \
    short_option_strings[name] = build_option_string(name, __VA_ARGS__);
#define TR_BOOL_OPT(name, description, default) \
    lopt(#name, "on|off", '\0', description, default ? "on" : "off");
#define TR_BOOL_SOPT(name, shorthand, description) \
    sopt(#name, "on|off", shorthand, description, "");
#define TR_INT_OPT(name, description, default, min, max) \
    lopt(#name, "integer", '\0', description, std::to_string(default));
#define TR_INT_SOPT(name, shorthand, description, default, min, max) \
    sopt(#name, "integer", shorthand, description, std::to_string(default));
#define TR_FLOAT_OPT(name, description, default, min, max)\
    lopt(#name, "number", '\0', description, std::to_string(default));
#define TR_STRING_OPT(name, description, default) \
    lopt(#name, "string", '\0', description, default);
#define TR_FLAG_STRING_OPT(name, description, default) \
    lopt(#name, "string", '\0', description, default);
#define TR_VEC3_OPT(name, description, default, min, max) \
    lopt(#name, "x,y,z", '\0', description, vec_to_string(default));
#define TR_ENUM_OPT(name, type, description, default, ...) \
    lopt(#name, \
        gather_enum_str(std::vector<std::pair<std::string, type>>{__VA_ARGS__}), \
        '\0', description, find_default_enum_string<type>(default, {__VA_ARGS__}));
#define TR_SETINT_OPT(name, description) \
    lopt(#name, "int,int,...", '\0', description, "");
#define TR_VECFLOAT_OPT(name, description) \
    lopt(#name, "float,float,...", '\0', description, "");
#define TR_STRUCT_OPT_INT(name, default, min, max) \
    type_tag += DASHIFY(name) + ","; \
    default_str += DASHIFY(name) + " = " + std::to_string(default) + ", ";
#define TR_STRUCT_OPT_FLOAT(name, default, min, max) \
    type_tag += DASHIFY(name) + ","; \
    default_str += DASHIFY(name) + " = " + std::to_string(default) + ", ";
#define TR_STRUCT_OPT_BOOL(name, default) \
    type_tag += DASHIFY(name) + ","; \
    default_str += DASHIFY(name) + " = " + (default ? "true" : "false") + ", ";
#define TR_STRUCT_OPT_STRING(name, default) \
    type_tag += DASHIFY(name) + ","; \
    default_str += DASHIFY(name) + " = \"" + std::string(default) + "\", ";
#define TR_STRUCT_OPT_ENUM(name, type, default, ...) \
    type_tag += DASHIFY(name) + ","; \
    default_str += DASHIFY(name) + " = " + find_default_enum_string<type>(default, {__VA_ARGS__}) + ", ";
#define TR_STRUCT_OPT(name, description, ...) \
    {\
        std::string type_tag = ""; \
        std::string default_str = ""; \
        __VA_ARGS__ \
        type_tag.resize(type_tag.size()-1);\
        default_str.resize(default_str.size()-2);\
        lopt(#name, type_tag, '\0', description, default_str); \
    }
    TR_OPTIONS
    lopt(
        "oidn.device", "auto|cpu|cuda", '\0',
        "Select the OIDN execution device. auto prefers same-GPU "
        "CUDA/Vulkan interop and falls back to CPU staging.", "auto"
    );
    lopt(
        "oidn.quality", "fast|balanced|high", '\0',
        "Select the OIDN RT filter quality mode.", "balanced"
    );
    lopt(
        "oidn.weights", "path.tza", '\0',
        "Load a strict 32-tensor balanced U-Net checkpoint through the "
        "native OIDN CUDA/CPU filter.", ""
    );
    lopt(
        "stereo-oidn.capture-directory", "string", '\0',
        "Write synchronous two-eye pre-denoiser training captures to this "
        "directory.", ""
    );
    lopt(
        "stereo-oidn.capture-frames", "uint,uint,...", '\0',
        "Capture only these displayed frame indices. Empty captures all "
        "displayed frames.", ""
    );
    lopt(
        "stereo-oidn.capture-center", "on|off", '\0',
        "Reserve and record centered-camera capture-job semantics without "
        "creating a third runtime camera.", "off"
    );
    lopt(
        "stereo-camera-replay", "string", '\0',
        "Replay a synchronized tracked stereo rig with full per-frame "
        "projection/view matrices.", ""
    );
    lopt(
        "stereo-camera-replay-frame", "integer", '\0',
        "Select one zero-based replay frame; -1 plays the sequence.", "-1"
    );
    lopt(
        "stereo-camera-replay-center", "on|off", '\0',
        "Render the replay's explicit center camera for offline AOVs.", "off"
    );
    lopt(
        "mrwskp-model", "string", '\0',
        "Path to a 64-spp Tungsten .mrwskp model exported with "
        "tools/export_mrwskp.py.",
        "data/mrwskp/kitchen-restir-1spp-overfit.mrwskp"
    );
    lopt(
        "mrwskp-temporal", "on|off", '\0',
        "Temporally accumulate ReSTIR C = Beauty / Aeff before the "
        "multi-resolution network. Uses the WSKP temporal thresholds.",
        "off"
    );
    lopt(
        "mrwskp.albedo-epsilon", "number", '\0',
        "Albedo offset used to demodulate and reconstruct the Tungsten "
        "irradiance signal.", "0.01"
    );
    lopt(
        "mrwskp.effective-albedo-threshold", "number", '\0',
        "Threshold used to replace unusable raw G-buffer albedo with "
        "the effective albedo Aeff=1.", "0.001"
    );
#undef TR_BOOL_OPT
#undef TR_BOOL_SOPT
#undef TR_INT_OPT
#undef TR_INT_SOPT
#undef TR_FLOAT_OPT
#undef TR_STRING_OPT
#undef TR_FLAG_STRING_OPT
#undef TR_VEC3_OPT
#undef TR_ENUM_OPT
#undef TR_SETINT_OPT
#undef TR_VECFLOAT_OPT
#undef TR_STRUCT_OPT_INT
#undef TR_STRUCT_OPT_FLOAT
#undef TR_STRUCT_OPT_BOOL
#undef TR_STRUCT_OPT_STRING
#undef TR_STRUCT_OPT_ENUM
#undef TR_STRUCT_OPT
#undef lopt
#undef sopt
    for(const auto& pair: short_option_strings)
        std::cout << pair.second;
    for(const auto& pair: long_option_strings)
        std::cout << pair.second;
}

void print_options(options& opt, bool full)
{
#define dump(name, value) \
    std::cout << (name) << " " << (value) << std::endl;
#define TR_BOOL_OPT(name, description, default) \
    if(full || opt.name != default) dump(DASHIFY(name), (opt.name ? "on" : "off"))
#define TR_BOOL_SOPT(name, shorthand, description) \
    if(full || opt.name != false) dump(DASHIFY(name), (opt.name ? "on" : "off"))
#define TR_INT_OPT(name, description, default, min, max) \
    if(full || opt.name != default) dump(DASHIFY(name), std::to_string(opt.name))
#define TR_INT_SOPT(name, shorthand, description, default, min, max) \
    if(full || opt.name != default) dump(DASHIFY(name), std::to_string(opt.name))
#define TR_FLOAT_OPT(name, description, default, min, max) \
    if(full || (opt.name != default && (!isnan(double(default)) || !isnan(opt.name)))) dump(DASHIFY(name), std::to_string(opt.name))
#define TR_STRING_OPT(name, description, default) \
    if(full || opt.name != default) dump(DASHIFY(name), "\""+opt.name+"\"")
#define TR_FLAG_STRING_OPT(name, ...) \
    if(opt.name##_flag) dump(DASHIFY(name), "\""+opt.name+"\"")
#define TR_VEC3_OPT(name, description, default, min, max) \
    if(full || opt.name != default) \
        std::cout << DASHIFY(name) << " " << opt.name.x << "," << opt.name.y << "," << opt.name.z << std::endl;
#define TR_ENUM_OPT(name, type, description, default, ...) \
    if(full || !(opt.name == default)) \
    { \
        std::vector<std::pair<std::string, type>> options{__VA_ARGS__}; \
        std::cout << DASHIFY(name) << " "; \
        for(const auto& pair: options) \
        { \
            if(pair.second == opt.name) \
            { \
                std::cout << pair.first; \
                break; \
            } \
        } \
        std::cout << std::endl; \
    }
#define TR_SETINT_OPT(name, ...) \
    if(full || opt.name.size() != 0) \
    { \
        std::cout << DASHIFY(name) << " "; \
        bool first = true; \
        for(int n: opt.name) \
        { \
            if(!first) std::cout << ","; \
            std::cout << n; \
            first = false;\
        } \
        std::cout << std::endl; \
    }
#define TR_VECFLOAT_OPT(name, ...) \
    if(full || opt.name.size() != 0) \
    { \
        std::cout << DASHIFY(name) << " "; \
        bool first = true; \
        for(int n: opt.name) \
        { \
            if(!first) std::cout << ","; \
            std::cout << n; \
            first = false;\
        } \
        std::cout << std::endl; \
    }
#define TR_STRUCT_OPT_INT(name, default, ...) \
    if(full || value.name != default) \
        std::cout << name_start+DASHIFY(name) << " " << value.name << std::endl;
#define TR_STRUCT_OPT_FLOAT(name, default, ...) \
    if(full || value.name != default) \
        std::cout << name_start+DASHIFY(name) << " " << value.name << std::endl;
#define TR_STRUCT_OPT_BOOL(name, default) \
    if(full || value.name != default) \
        std::cout << name_start+DASHIFY(name) << " " << value.name << std::endl;
#define TR_STRUCT_OPT_STRING(name, default) \
    if(full || value.name != default) \
        std::cout << name_start+DASHIFY(name) << " \"" << value.name << "\"" << std::endl;
#define TR_STRUCT_OPT_ENUM(name, type, default, ...) \
    if(full || value.name != default) \
    { \
        std::vector<std::pair<std::string, type>> options{__VA_ARGS__}; \
        std::cout << name_start+DASHIFY(name) << " "; \
        for(const auto& pair: options) \
        { \
            if(pair.second == value.name) \
            { \
                std::cout << pair.first; \
                break; \
            } \
        } \
        std::cout << std::endl; \
    }
#define TR_STRUCT_OPT(name, description, ...) \
    {\
        auto& value = opt.name; \
        std::string name_start = DASHIFY(name) + "."; \
        __VA_ARGS__ \
    }
    TR_OPTIONS
    if(full || opt.oidn.device != options::oidn_device_type::AUTO)
    {
        const char* value = opt.oidn.device == options::oidn_device_type::CPU ?
            "cpu" : opt.oidn.device == options::oidn_device_type::CUDA ?
            "cuda" : "auto";
        dump("oidn.device", value);
    }
    if(full || opt.oidn.quality != options::oidn_quality::BALANCED)
    {
        const char* value = opt.oidn.quality == options::oidn_quality::FAST ?
            "fast" : opt.oidn.quality == options::oidn_quality::HIGH ?
            "high" : "balanced";
        dump("oidn.quality", value);
    }
    if(full || !opt.oidn.weights.empty())
        dump("oidn.weights", "\"" + opt.oidn.weights + "\"");
    if(full || !opt.stereo_oidn.capture_directory.empty())
    {
        dump(
            "stereo-oidn.capture-directory",
            "\"" + opt.stereo_oidn.capture_directory + "\""
        );
    }
    if(full || !opt.stereo_oidn.capture_frames.empty())
    {
        dump(
            "stereo-oidn.capture-frames",
            "\"" + opt.stereo_oidn.capture_frames + "\""
        );
    }
    if(full || opt.stereo_oidn.capture_center)
    {
        dump(
            "stereo-oidn.capture-center",
            opt.stereo_oidn.capture_center ? "on" : "off"
        );
    }
    if(full || !opt.stereo_camera_replay.empty())
        dump("stereo-camera-replay", "\"" + opt.stereo_camera_replay + "\"");
    if(full || opt.stereo_camera_replay_frame != -1)
        dump(
            "stereo-camera-replay-frame",
            std::to_string(opt.stereo_camera_replay_frame)
        );
    if(full || opt.stereo_camera_replay_center)
        dump(
            "stereo-camera-replay-center",
            opt.stereo_camera_replay_center ? "on" : "off"
        );
    if(full || opt.mrwskp_model !=
       "data/mrwskp/kitchen-restir-1spp-overfit.mrwskp")
    {
        dump("mrwskp-model", "\"" + opt.mrwskp_model + "\"");
    }
    if(full || opt.mrwskp.temporal)
        dump("mrwskp-temporal", opt.mrwskp.temporal ? "on" : "off");
    if(full || opt.mrwskp.albedo_epsilon != 0.01f)
    {
        dump(
            "mrwskp.albedo-epsilon",
            std::to_string(opt.mrwskp.albedo_epsilon)
        );
    }
    if(full || opt.mrwskp.effective_albedo_threshold != 0.001f)
    {
        dump(
            "mrwskp.effective-albedo-threshold",
            std::to_string(opt.mrwskp.effective_albedo_threshold)
        );
    }
#undef TR_BOOL_OPT
#undef TR_BOOL_SOPT
#undef TR_INT_OPT
#undef TR_INT_SOPT
#undef TR_FLOAT_OPT
#undef TR_STRING_OPT
#undef TR_FLAG_STRING_OPT
#undef TR_VEC3_OPT
#undef TR_ENUM_OPT
#undef TR_SETINT_OPT
#undef TR_VECFLOAT_OPT
#undef TR_STRUCT_OPT_INT
#undef TR_STRUCT_OPT_FLOAT
#undef TR_STRUCT_OPT_BOOL
#undef TR_STRUCT_OPT_STRING
#undef TR_STRUCT_OPT_ENUM
#undef TR_STRUCT_OPT
#undef dump
}

void validate_oidn_options(const options& opt)
{
    if(opt.denoiser != options::denoiser_type::OIDN) return;

#ifndef TAURAY_ENABLE_OIDN
    throw std::runtime_error(
        "This tauray build was configured without OIDN support."
    );
#else
    const auto* renderer_type =
        std::get_if<options::basic_pipeline_type>(&opt.renderer);
    if(!renderer_type ||
       (*renderer_type != options::RESTIR &&
        *renderer_type != options::RESTIR_HYBRID))
    {
        throw std::runtime_error(
            "OIDN is supported only by the ReSTIR and ReSTIR hybrid "
            "renderers."
        );
    }

    if(opt.restir.demodulated_output ==
       options::restir_demodulated_output_mode::ON)
    {
        throw std::runtime_error(
            "OIDN requires full linear HDR beauty; use "
            "--restir.demodulated-output=off (or auto)."
        );
    }

    if(!opt.oidn.weights.empty())
    {
        const fs::path weights_path(opt.oidn.weights);
        if(weights_path.extension() != ".tza")
            throw std::runtime_error(
                "OIDN custom weights must use the .tza suffix."
            );
        if(!fs::is_regular_file(weights_path))
            throw std::runtime_error(
                "OIDN custom weights file does not exist: " +
                weights_path.string()
            );
    }
#endif
}

void validate_mrwskp_options(const options& opt)
{
    if(opt.denoiser != options::denoiser_type::MRWSKP) return;

    const auto* renderer_type =
        std::get_if<options::basic_pipeline_type>(&opt.renderer);
    if(!renderer_type ||
       (*renderer_type != options::RESTIR &&
        *renderer_type != options::RESTIR_HYBRID))
    {
        throw std::runtime_error(
            "MR-WSKP is supported only by the ReSTIR and ReSTIR hybrid "
            "renderers."
        );
    }
    if(opt.restir.demodulated_output ==
       options::restir_demodulated_output_mode::ON)
    {
        throw std::runtime_error(
            "MR-WSKP requires full linear HDR beauty; use "
            "--restir.demodulated-output=off (or auto)."
        );
    }
}

}
