#include "material.hh"
#include <cstdlib>
#include <iostream>

static void check(bool value, const char* message)
{
    if(!value) { std::cerr << message << '\n'; std::abort(); }
}

int main()
{
    tr::material mat;
    check(!mat.alpha_mask && mat.alpha_cutoff == 0.5f, "legacy defaults");
    check(!mat.potentially_transparent(), "legacy opaque classification");
    mat.alpha_mask = true;
    for(float cutoff: {0.0f, 0.5f, 1.0f, 1.5f})
    {
        mat.alpha_cutoff = cutoff;
        check(mat.potentially_transparent(), "MASK must not bypass alpha testing");
    }
    mat.alpha_mask = false;
    check(!mat.potentially_transparent(), "non-MASK ignores cutoff");
    mat.albedo_factor.a = 0.6f;
    check(mat.potentially_transparent(), "legacy continuous coverage");
    mat.albedo_factor.a = 1.0f;
    mat.transmittance = 1.0f;
    check(mat.potentially_transparent(), "transmission remains independent");
    std::cout << "Material MASK classification passed\n";
}
