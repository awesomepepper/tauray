#include "pbrt.hh"
#include "environment_map.hh"
#include <zlib.h>
#include <algorithm>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>

namespace fs=std::filesystem;

void write_text(const fs::path& path,const std::string& text)
{
    std::ofstream file(path,std::ios::binary);
    file<<text;
}

void check(bool condition,const char* message)
{
    if(condition) return;
    std::cerr<<"Check failed: "<<message<<'\n';
    std::abort();
}

void expect_error(const fs::path& path,const std::string& needle)
{
    try { (void)tr::pbrt::parse(path.string()); }
    catch(const std::exception& e)
    {
        if(std::string(e.what()).find(needle)!=std::string::npos) return;
        std::cerr<<"Unexpected diagnostic: "<<e.what()<<'\n';
        std::abort();
    }
    std::cerr<<"Expected parsing to fail for "<<path<<'\n';
    std::abort();
}

int main()
{
    tr::imported_scene basic=tr::pbrt::parse("test/pbrt/basic.pbrt");
    check(basic.meshes.size()==1,"basic mesh count");
    check(basic.meshes[0].vertices.size()==3,"basic vertex count");
    check(basic.meshes[0].indices.size()==3,"basic index count");
    check(basic.environment.present,"constant environment");
    check(basic.camera.present,"perspective camera");
    check(tr::distance(tr::vec3(basic.meshes[0].local_transform[3]),tr::vec3(0))<1e-6f,"WorldBegin resets CTM");

    tr::imported_scene features=tr::pbrt::parse("test/pbrt/features.pbrt");
    check(features.meshes.size()==3,"feature mesh count");
    check(features.objects.size()==1 && features.instances.size()==2,"shared object instances");
    check(features.objects[0].meshes.size()==1,"object prototype mesh");
    check(std::abs(features.instances[0].transform[3].x+0.7f)<1e-6f &&
        std::abs(features.instances[1].transform[3].x-0.7f)<1e-6f,"instance CTM composition");
    check(features.point_lights.size()==2 && features.directional_lights.size()==1,"finite light counts");
    check(features.textures.size()==1,"imagemap count");
    check(features.environment.present && !features.environment.filename.empty(),"image infinite light");
    check(std::abs(features.meshes[0].vertices[0].uv.y-1.0f)<1e-6f,"PBRT imagemap V flip");
    auto metal=std::find_if(features.materials.begin(),features.materials.end(),[](const auto& m){return m.name=="metal";});
    check(metal!=features.materials.end(),"conductor material");
    tr::vec3 eta(0.2f,0.9f,1.1f),k(3.9f,2.5f,2.1f);
    tr::vec3 expected=((eta-tr::vec3(1))*(eta-tr::vec3(1))+k*k)/((eta+tr::vec3(1))*(eta+tr::vec3(1))+k*k);
    check(tr::distance(metal->albedo,expected)<1e-6f,"conductor Fresnel F0 conversion");
    check(std::abs(metal->roughness-std::sqrt(std::sqrt(0.2f)))<1e-6f,"PBRT v4 roughness remapping");
    expect_error("test/pbrt/ganesha-unsupported.pbrt","Unsupported material type 'coateddiffuse'");

    tr::imported_scene delta_mirror=
        tr::pbrt::parse("test/pbrt/restir_delta_mirror.pbrt");
    check(delta_mirror.meshes.size()==1 &&
        delta_mirror.meshes[0].indices.size()==6,
        "delta mirror mesh");
    check(delta_mirror.camera.present && delta_mirror.environment.present,
        "delta mirror camera and environment");
    const tr::imported_material& mirror_material=
        delta_mirror.materials[delta_mirror.meshes[0].material];
    check(mirror_material.type==tr::imported_material::kind::CONDUCTOR &&
        mirror_material.metallic==1.0f &&
        mirror_material.transmittance==0.0f &&
        mirror_material.roughness==0.0f,
        "delta mirror material");

    tr::imported_scene delta_transmission=
        tr::pbrt::parse("test/pbrt/restir_delta_transmission.pbrt");
    check(delta_transmission.meshes.size()==1 &&
        delta_transmission.meshes[0].indices.size()==6,
        "delta transmission mesh");
    check(delta_transmission.camera.present &&
        delta_transmission.environment.present,
        "delta transmission camera and environment");
    const tr::imported_material& transmission_material=
        delta_transmission.materials[delta_transmission.meshes[0].material];
    check(transmission_material.type==
            tr::imported_material::kind::DIELECTRIC &&
        transmission_material.ior==1.0f &&
        transmission_material.transmittance==1.0f &&
        transmission_material.roughness==0.0f,
        "delta transmission material");

    for(int y=0;y<=16;++y) for(int x=0;x<=16;++x)
    {
        tr::vec2 uv((x+0.37f)/17.0f,(y+0.61f)/17.0f);
        tr::vec3 direction=tr::equal_area_square_to_sphere(uv);
        tr::vec2 roundtrip=tr::equal_area_sphere_to_square(direction);
        check(tr::distance(uv,roundtrip)<2e-5f,"equal-area round trip");
        check(std::abs(tr::length(direction)-1.0f)<2e-5f,"equal-area unit direction");
    }

    fs::path temp=fs::temp_directory_path()/"tauray-pbrt-tests";
    fs::create_directories(temp);
    fs::path gzip_path=temp/"scene.pbrt.gz";
    gzFile gzip=gzopen(gzip_path.string().c_str(),"wb");
    check(gzip!=nullptr,"open gzip scene");
    std::string gzip_scene="WorldBegin\nShape \"trianglemesh\" \"point3 P\" [0 0 0 1 0 0 0 1 0] \"integer indices\" [0 1 2]\n";
    check(gzwrite(gzip,gzip_scene.data(),unsigned(gzip_scene.size()))==int(gzip_scene.size()),"write gzip scene");
    gzclose(gzip);
    check(tr::pbrt::parse(gzip_path.string()).meshes.size()==1,"parse .pbrt.gz");

    fs::path ply_gzip=temp/"triangle.ply.gz";
    gzip=gzopen(ply_gzip.string().c_str(),"wb");
    check(gzip!=nullptr,"open gzip PLY");
    std::string ply="ply\nformat ascii 1.0\nelement vertex 3\nproperty float x\nproperty float y\nproperty float z\nelement face 1\nproperty list uchar int vertex_indices\nend_header\n0 0 0\n1 0 0\n0 1 0\n3 0 1 2\n";
    check(gzwrite(gzip,ply.data(),unsigned(ply.size()))==int(ply.size()),"write gzip PLY");
    gzclose(gzip);
    write_text(temp/"ply.pbrt","WorldBegin\nShape \"plymesh\" \"string filename\" \"triangle.ply.gz\"\n");
    check(tr::pbrt::parse((temp/"ply.pbrt").string()).meshes[0].indices.size()==3,"parse .ply.gz");

    write_text(temp/"quad.ply","ply\nformat ascii 1.0\nelement vertex 4\nproperty float x\nproperty float y\nproperty float z\nelement face 1\nproperty list uchar int vertex_indices\nend_header\n0 0 0\n1 0 0\n1 1 0\n0 1 0\n4 0 1 2 3\n");
    write_text(temp/"quad.pbrt","WorldBegin\nShape \"plymesh\" \"string filename\" \"quad.ply\"\n");
    expect_error(temp/"quad.pbrt","Only triangular PLY faces");

    write_text(temp/"a.pbrt","Include \"b.pbrt\"\nWorldBegin\n");
    write_text(temp/"b.pbrt","Include \"a.pbrt\"\n");
    expect_error(temp/"a.pbrt","Include cycle");

    write_text(temp/"unsupported.pbrt","WorldBegin\nMaterial \"coateddiffuse\"\n");
    expect_error(temp/"unsupported.pbrt","Unsupported material type 'coateddiffuse'");

    write_text(temp/"unbalanced.pbrt","WorldBegin\nAttributeBegin\n");
    expect_error(temp/"unbalanced.pbrt","Unclosed AttributeBegin");

    write_text(temp/"projective.pbrt","WorldBegin\nTransform [1 0 0 0 0 1 0 0 0 0 1 0 1 0 0 1]\n");
    expect_error(temp/"projective.pbrt","Non-affine");

    write_text(temp/"defaults.pbrt","WorldBegin\nAttribute \"material\" \"rgb reflectance\" [0.1 0.2 0.3]\nMaterial \"diffuse\"\nShape \"trianglemesh\" \"point3 P\" [0 0 0 1 0 0 0 1 0] \"integer indices\" [0 1 2]\n");
    tr::imported_scene defaults=tr::pbrt::parse((temp/"defaults.pbrt").string());
    check(tr::distance(defaults.materials[defaults.meshes[0].material].albedo,tr::vec3(0.1f,0.2f,0.3f))<1e-6f,"Attribute material defaults");

    fs::remove_all(temp);
    return 0;
}
